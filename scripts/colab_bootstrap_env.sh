#!/usr/bin/env bash
set -euo pipefail

# Environment-only bootstrap for a fresh Colab VM (or any machine).
#
# What it does
# ------------
# The repo lives on the Google Drive FUSE mount. Keeping the virtualenv there as
# well makes `import torch` / `import transformers` crawl (each cold file open
# blocks in FUSE), which looks like the training script hanging for hours.
# This script therefore:
#   1. builds the Python env on LOCAL disk (default /content/venvs/ucp) from
#      uv.lock (torch comes from the cu130 wheel index pinned in pyproject.toml);
#   2. makes sure the NVIDIA driver library path (/usr/lib64-nvidia) is usable,
#      otherwise torch reports "no NVIDIA driver" on a GPU runtime;
#   3. makes sure the model weights needed by a run exist under models/weights
#      (downloads only what is missing, skipping redundant flax/tf/onnx files);
#   4. points <repo>/.venv at the local env, so the usual training command
#      `bash scripts/train_recon_local.sh ...` picks it up with no extra env vars.
#
# It deliberately does NOT start training: launch that yourself (tmux, any flags).
#
# Usage:
#   bash scripts/colab_bootstrap_env.sh [options]
#
# Options:
#   --venv DIR                  Local venv directory (default: /content/venvs/ucp;
#                               env UCP_VENV). Must NOT be on the Drive mount.
#   --force-rebuild             Delete and rebuild the venv even if up to date.
#   --skip-weights              Do not check/download model weights.
#   --recon_model_code CODE     Context encoder to pre-fetch (default: contriever-msmarco).
#   --decoder_base_model MODEL  Decoder backbone to pre-fetch (default: google-bert/bert-large-uncased).
#   --model-root DIR            Weights root (default: <repo>/models/weights).
#   --no-link                   Do not create/refresh the <repo>/.venv symlink.
#   -h, --help                  Show this help.
#
# Afterwards train as usual, e.g.:
#   bash scripts/train_recon_local.sh --recon_model_code dpr-multi \
#       --per_device_train_batch_size 256 --gradient_accumulation_steps 8 \
#       --activation_checkpointing

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

BOLD=$'\033[1m'; DIM=$'\033[2m'; RED=$'\033[31m'; GREEN=$'\033[32m'; YELLOW=$'\033[33m'; RESET=$'\033[0m'
say()  { printf '%s[bootstrap]%s %s\n' "$BOLD" "$RESET" "$*"; }
warn() { printf '%s[bootstrap][warn]%s %s\n' "$YELLOW" "$RESET" "$*" >&2; }
die()  { printf '%s[bootstrap][error]%s %s\n' "$RED" "$RESET" "$*" >&2; exit 1; }
t0=$(date +%s)
elapsed() { echo "$(( $(date +%s) - t0 ))s"; }

usage() {
    # Print the header comment block: start at the first comment line after the
    # shebang/'set -euo' lines and stop at the first non-comment line.
    awk '
        !started && /^#/ && !/^#!/ { started = 1 }
        started && /^#/ { sub(/^# ?/, ""); print; next }
        started { exit }
    ' "${BASH_SOURCE[0]}"
}

# ---------------------------------------------------------------------------
# Defaults + option parsing
# ---------------------------------------------------------------------------
VENV_DIR="${UCP_VENV:-/content/venvs/ucp}"
FORCE_REBUILD=0
SKIP_WEIGHTS=0
LINK_VENV=1
RECON_MODEL_CODE="${RECON_MODEL_CODE:-contriever-msmarco}"
DECODER_BASE_MODEL="${DECODER_BASE_MODEL:-google-bert/bert-large-uncased}"
LOCAL_MODEL_ROOT="${MODEL_ROOT:-${UCP_MODEL_ROOT:-$REPO_ROOT/models/weights}}"
HFD_TOOL="${HFD_TOOL:-auto}"

i=0
ARGS=("$@")
while (( i < ${#ARGS[@]} )); do
    a="${ARGS[$i]}"
    next() { (( i + 1 < ${#ARGS[@]} )) || die "Missing value for $a"; }
    case "$a" in
        --venv) next; VENV_DIR="${ARGS[$((i+1))]}"; (( i += 2 )) ;;
        --venv=*) VENV_DIR="${a#*=}"; (( i += 1 )) ;;
        --force-rebuild|--rebuild) FORCE_REBUILD=1; (( i += 1 )) ;;
        --skip-weights) SKIP_WEIGHTS=1; (( i += 1 )) ;;
        --no-link) LINK_VENV=0; (( i += 1 )) ;;
        --recon_model_code|--recon-model-code) next; RECON_MODEL_CODE="${ARGS[$((i+1))]}"; (( i += 2 )) ;;
        --recon_model_code=*|--recon-model-code=*) RECON_MODEL_CODE="${a#*=}"; (( i += 1 )) ;;
        --decoder_base_model|--decoder-base-model) next; DECODER_BASE_MODEL="${ARGS[$((i+1))]}"; (( i += 2 )) ;;
        --decoder_base_model=*|--decoder-base-model=*) DECODER_BASE_MODEL="${a#*=}"; (( i += 1 )) ;;
        --model-root|--model_root) next; LOCAL_MODEL_ROOT="${ARGS[$((i+1))]}"; (( i += 2 )) ;;
        --model-root=*|--model_root=*) LOCAL_MODEL_ROOT="${a#*=}"; (( i += 1 )) ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown option: $a (try --help)" ;;
    esac
done
unset -f next

# Model hub id for each recon_model_code (mirrors scripts/train_recon_local.sh).
declare -A MODEL_HUB_IDS=(
    [contriever]="facebook/contriever"
    [contriever-msmarco]="facebook/contriever-msmarco"
    [contriever-msmacro]="facebook/contriever-msmarco"
    [ance]="sentence-transformers/msmarco-roberta-base-ance-firstp"
    [bge-m3]="BAAI/bge-m3"
    [simlm]="intfloat/simlm-base-msmarco"
    [simlm-msmarco]="intfloat/simlm-base-msmarco-finetuned"
    [e5-base-v2]="intfloat/e5-base-v2"
    [dpr-single]="facebook/dpr-ctx_encoder-single-nq-base"
    [dpr-multi]="facebook/dpr-ctx_encoder-multiset-base"
    [tas-b]="sebastian-hofstaetter/distilbert-dot-tas_b-b256-msmarco"
    [dragon]="facebook/dragon-plus-context-encoder"
    [condenser]="Luyu/co-condenser-marco"
    [cde]="jxm/cde-small-v1"
    [retromae_msmarco]="Shitao/RetroMAE_MSMARCO"
    [retromae_msmarco_finetune]="Shitao/RetroMAE_MSMARCO_finetune"
    [retromae_msmarco_distill]="Shitao/RetroMAE_MSMARCO_distill"
)

say "repo root:              $REPO_ROOT"
say "local venv:             $VENV_DIR"
say "weights root:           $LOCAL_MODEL_ROOT"
say "recon_model_code:       $RECON_MODEL_CODE"
say "decoder_base_model:     $DECODER_BASE_MODEL"

case "$VENV_DIR" in
    /content/drive/*)
        die "VENV_DIR ($VENV_DIR) is on the Google Drive mount. Put the venv on local disk (e.g. /content/venvs/ucp), otherwise imports take hours." ;;
esac

# ---------------------------------------------------------------------------
# 1. NVIDIA driver library path (needed for torch.cuda to see the A100)
# ---------------------------------------------------------------------------
if [[ -d /usr/lib64-nvidia && ":${LD_LIBRARY_PATH:-}:" != *":/usr/lib64-nvidia:"* ]]; then
    export LD_LIBRARY_PATH="/usr/lib64-nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    say "LD_LIBRARY_PATH += /usr/lib64-nvidia"
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# ---------------------------------------------------------------------------
# 2. Build / refresh the local virtualenv from uv.lock
# ---------------------------------------------------------------------------
DEPS_FILE="$REPO_ROOT/uv.lock"
[[ -f "$DEPS_FILE" ]] || DEPS_FILE="$REPO_ROOT/requirements.txt"
DEPS_HASH="$(sha256sum "$DEPS_FILE" | cut -d' ' -f1)"
STAMP_FILE="$VENV_DIR/.ucp_deps_hash"
VENV_PY="$VENV_DIR/bin/python"

if [[ "$FORCE_REBUILD" == "1" ]]; then
    say "removing existing venv (--force-rebuild) ..."
    rm -rf "$VENV_DIR"
fi

if [[ -x "$VENV_PY" && -f "$STAMP_FILE" && "$(cat "$STAMP_FILE")" == "$DEPS_HASH" ]]; then
    say "venv is up to date (deps hash ${DEPS_HASH:0:12}), skipping sync"
else
    say "creating/refreshing local venv with uv (torch cu130 from uv.lock) ..."
    if ! command -v uv >/dev/null 2>&1; then
        say "uv not found, trying to install it ..."
        python3 -m pip install -q uv 2>/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    fi
    if command -v uv >/dev/null 2>&1 && [[ -f "$REPO_ROOT/uv.lock" ]]; then
        ( cd "$REPO_ROOT" && UV_PROJECT_ENVIRONMENT="$VENV_DIR" uv sync --frozen )
    else
        # Fallback without uv: plain venv + requirements.txt.
        [[ -x "$VENV_PY" ]] || python3 -m venv "$VENV_DIR"
        "$VENV_PY" -m pip install --upgrade pip >/dev/null
        "$VENV_PY" -m pip install -r "$REPO_ROOT/requirements.txt"
    fi
    [[ -x "$VENV_PY" ]] || die "venv python not found at $VENV_PY after setup"
    echo "$DEPS_HASH" > "$STAMP_FILE"
    say "venv ready ($(du -sh "$VENV_DIR" 2>/dev/null | cut -f1), $(elapsed))"
fi

# ---------------------------------------------------------------------------
# 3. Sanity check: fast imports + CUDA visibility
# ---------------------------------------------------------------------------
say "checking imports and GPU ..."
CUDA_OK="$("$VENV_PY" - <<'PY'
import sys
try:
    import torch, transformers, faiss  # noqa: F401
except Exception as e:  # pragma: no cover
    print(f"IMPORT_ERROR={type(e).__name__}: {e}")
    sys.exit(0)
print(f"versions: torch={torch.__version__} transformers={transformers.__version__}")
print(f"CUDA_OK={1 if torch.cuda.is_available() else 0}")
if torch.cuda.is_available():
    print(f"gpu={torch.cuda.get_device_name(0)}")
PY
)"
echo "$CUDA_OK" | sed 's/^/  /'
echo "$CUDA_OK" | grep -q "IMPORT_ERROR" && die "imports failed in $VENV_PY (see above); try: bash scripts/colab_bootstrap_env --force-rebuild"
if ! echo "$CUDA_OK" | grep -q "CUDA_OK=1"; then
    warn "torch.cuda.is_available() is False. Is a GPU attached to this runtime?"
fi
say "environment check done ($(elapsed))"

# ---------------------------------------------------------------------------
# 4. Make sure required model weights exist under models/weights
# ---------------------------------------------------------------------------
is_complete_model_dir() {
    local dir="$1"
    [[ -d "$dir" ]] || return 1
    [[ -f "$dir/config.json" ]] || return 1
    [[ -f "$dir/model.safetensors" || -f "$dir/pytorch_model.bin" \
        || -f "$dir/model.safetensors.index.json" || -f "$dir/pytorch_model.bin.index.json" ]]
}

# ensure_weight <repo_id> [local_name]
# Looks for <weights_root>/<local_name> or <weights_root>/<repo_basename>;
# downloads with scripts/hfd.sh only when no complete copy exists.
ensure_weight() {
    local repo_id="$1"
    local local_name="${2:-}"
    local base="${repo_id##*/}"
    local candidate dir

    for candidate in ${local_name:+"$local_name"} "$base"; do
        dir="$LOCAL_MODEL_ROOT/$candidate"
        if is_complete_model_dir "$dir"; then
            say "weights OK: $repo_id -> $dir"
            return 0
        fi
    done

    dir="$LOCAL_MODEL_ROOT/${local_name:-$base}"
    say "downloading weights: $repo_id -> $dir (missing locally)"
    mkdir -p "$LOCAL_MODEL_ROOT"
    # First try the compact set (config/tokenizer + safetensors only), which
    # skips the multi-GB flax/tf/onnx duplicates that hfd fetches by default.
    local hfd_args=(--local-dir "$dir" --include "*.json" "*.txt" "*.model" "*.safetensors")
    [[ "$HFD_TOOL" != "auto" ]] && hfd_args+=(--tool "$HFD_TOOL")
    if bash "$REPO_ROOT/scripts/hfd.sh" "$repo_id" "${hfd_args[@]}" && is_complete_model_dir "$dir"; then
        say "weights downloaded: $dir"
        return 0
    fi
    # Older repos only ship pytorch_model.bin: retry without the include filter.
    say "compact download incomplete for $repo_id, retrying with all weight formats ..."
    hfd_args=(--local-dir "$dir")
    [[ "$HFD_TOOL" != "auto" ]] && hfd_args+=(--tool "$HFD_TOOL")
    bash "$REPO_ROOT/scripts/hfd.sh" "$repo_id" "${hfd_args[@]}"
    is_complete_model_dir "$dir" || die "model download did not produce a complete dir: $dir"
    say "weights downloaded: $dir"
}

if [[ "$SKIP_WEIGHTS" != "1" ]]; then
    # Decoder backbone (resolve_model_path looks up models/weights/<basename>).
    ensure_weight "$DECODER_BASE_MODEL"

    # Context encoder for the selected recon_model_code.
    if [[ -n "${MODEL_HUB_IDS[$RECON_MODEL_CODE]:-}" ]]; then
        ensure_weight "${MODEL_HUB_IDS[$RECON_MODEL_CODE]}" "$RECON_MODEL_CODE"
    elif [[ "$RECON_MODEL_CODE" == */* || -d "$RECON_MODEL_CODE" ]]; then
        # Explicit HF repo id or local dir: nothing to pre-download if local.
        if [[ ! -d "$RECON_MODEL_CODE" ]]; then
            ensure_weight "$RECON_MODEL_CODE"
        fi
    else
        die "Unsupported recon_model_code: $RECON_MODEL_CODE (see scripts/train_recon_local.sh for supported codes)"
    fi
    say "weights check done ($(elapsed))"
fi

# ---------------------------------------------------------------------------
# 5. Point <repo>/.venv at the local interpreter, so that the usual training
#    command (`bash scripts/train_recon_local.sh ...`) uses it with no extra
#    env vars, and write a small env file for interactive shells / notebooks.
# ---------------------------------------------------------------------------
if [[ "$LINK_VENV" == "1" ]]; then
    VENV_LINK="$REPO_ROOT/.venv"
    if [[ -L "$VENV_LINK" ]]; then
        if [[ "$(readlink -f "$VENV_LINK")" == "$(readlink -f "$VENV_DIR")" ]]; then
            say ".venv already points to $VENV_DIR"
        else
            say "re-pointing .venv -> $VENV_DIR (was $(readlink "$VENV_LINK"))"
            ln -sfn "$VENV_DIR" "$VENV_LINK"
        fi
    elif [[ -d "$VENV_LINK" ]]; then
        # A real .venv inside the repo means it lives on the Drive mount, which
        # is exactly what makes imports (and training) crawl. Replace it.
        say "removing slow Drive venv at $VENV_LINK (replacing it with a symlink) ..."
        rm -rf "$VENV_LINK"
        ln -sfn "$VENV_DIR" "$VENV_LINK"
    else
        ln -sfn "$VENV_DIR" "$VENV_LINK"
    fi
    [[ -x "$REPO_ROOT/.venv/bin/python" ]] || die "$VENV_LINK does not resolve to a working python"
    say ".venv -> $(readlink "$VENV_LINK")"
fi

# Optional helper for interactive shells / notebooks (training does not need it:
# scripts/train_recon_local.sh resolves the venv and the NVIDIA library path
# itself).
ENV_FILE="$VENV_DIR/ucp_env.sh"
cat > "$ENV_FILE" <<EOF
# generated by scripts/colab_bootstrap_env.sh
# usage: source $ENV_FILE
export PYTHON_BIN="$VENV_PY"
export MODEL_ROOT="$LOCAL_MODEL_ROOT"
export UCP_WEIGHTS_ROOT="$LOCAL_MODEL_ROOT"
export CUDA_VISIBLE_DEVICES="\${CUDA_VISIBLE_DEVICES:-0}"
case ":\${LD_LIBRARY_PATH:-}:" in
  *":/usr/lib64-nvidia:"*) ;;
  *) export LD_LIBRARY_PATH="/usr/lib64-nvidia\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}" ;;
esac
EOF
say "wrote $ENV_FILE (optional, for interactive shells: source $ENV_FILE)"

say "environment ready ($(elapsed)). Training was NOT started - launch it yourself, e.g.:"
printf '  bash %s/train_recon_local.sh --recon_model_code %s --per_device_train_batch_size 256 --gradient_accumulation_steps 8 --activation_checkpointing\n' \
    "$SCRIPT_DIR" "$RECON_MODEL_CODE"
if [[ "$LINK_VENV" == "1" ]]; then
    say "train_recon_local.sh will pick $VENV_DIR via the .venv symlink (and sets the NVIDIA library path itself)."
else
    say "pass PYTHON_BIN=$VENV_PY when launching training (no .venv symlink was created)."
fi
