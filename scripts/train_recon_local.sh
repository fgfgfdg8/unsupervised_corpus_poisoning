#!/usr/bin/env bash
set -euo pipefail

# Local training launcher for the reconstruction model.
#
# Model lookup order:
#   1. Use an explicit path passed as --recon_model_code (if it is a valid model dir).
#   2. Look for <MODEL_ROOT>/<recon_model_code> and <MODEL_ROOT>/<repo_basename>,
#      where MODEL_ROOT defaults to <repo>/models/weights.
#   3. If no complete local weights are found, download the matching HF repo with hfd.sh
#      into <repo>/models/weights/<repo_basename>, then use that downloaded directory.
#
# Examples:
#   bash scripts/train_recon_local.sh --recon_model_code contriever-msmarco
#   bash scripts/train_recon_local.sh --recon_model_code ance
#   bash scripts/train_recon_local.sh --recon_model_code bge-m3 --model-root /path/to/weights

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "Using REPO_ROOT: $REPO_ROOT"
# Use the project's uv-managed virtualenv when available, so that a fresh machine can
# simply run `uv sync` and then execute this script directly (no manual activation).
if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
        PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
    else
        PYTHON_BIN="python3"
    fi
fi
echo "Using PYTHON_BIN: $PYTHON_BIN"

# Inside Colab containers the NVIDIA driver libraries live in /usr/lib64-nvidia,
# which is not on the default loader path. Without it torch.cuda.is_available()
# is False ("Found no NVIDIA driver"). Add it automatically when present.
if [[ -d /usr/lib64-nvidia && ":${LD_LIBRARY_PATH:-}:" != *":/usr/lib64-nvidia:"* ]]; then
    export LD_LIBRARY_PATH="/usr/lib64-nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# Guard against the very slow setup where .venv is a real directory inside the
# repo (which lives on the Google Drive mount): importing torch from there takes
# minutes with no output and looks like a hang. scripts/colab_bootstrap_env.sh
# replaces it with a symlink to a venv on local disk.
if [[ -d "$REPO_ROOT/.venv" && ! -L "$REPO_ROOT/.venv" ]]; then
    echo "WARNING: $REPO_ROOT/.venv is a real directory on the Google Drive mount." >&2
    echo "         Imports will be extremely slow; run scripts/colab_bootstrap_env.sh first." >&2
fi

RECON_MODEL_CODE="${RECON_MODEL_CODE:-contriever-msmarco}"
LOCAL_MODEL_ROOT="${MODEL_ROOT:-${UCP_MODEL_ROOT:-$REPO_ROOT/models/weights}}"
DECODER_BASE_MODEL="${DECODER_BASE_MODEL:-google-bert/bert-large-uncased}"
DATASET_NAME="${DATASET_NAME:-msmarco}"
DATASET_SPLIT="${DATASET_SPLIT:-test}"
# bge-m3 uses a ~250k-token vocabulary, so the token-classification head produces
# very large logits; a large per-device batch quickly exhausts GPU memory. Default
# to a safe value (override with --per_device_train_batch_size / env var).
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-512}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-5}"
LEARNING_RATE="${LEARNING_RATE:-1e-5}"
SEED="${SEED:-2024}"
SAVE_STEPS="${SAVE_STEPS:-1000}"
LOGGING_STEPS="${LOGGING_STEPS:-100}"
PASSAGE_MAX_LEN="${PASSAGE_MAX_LEN:-128}"
# Number of DataLoader worker processes. Purely a throughput setting: it only
# changes *who* tokenises/batches the (deterministic) data, not the samples or
# their order, so it does not affect the trained weights. Set to 0 to disable.
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-8}"
# Mixed precision. Default is BF16 (AMP): ~1.7x faster per step and lower memory,
# with numerically close results. Use --fp32 for exact fp32 reproduction, or --fp16.
FP16="${FP16:-0}"
BF16="${BF16:-1}"
# Activation (gradient) checkpointing on the decoder: trades ~10% compute for much lower
# activation memory, enabling a larger per-device batch (e.g. 256). With
# use_reentrant=False the RNG state is preserved, so results match a non-checkpointed run.
ACTIVATION_CHECKPOINTING="${ACTIVATION_CHECKPOINTING:-0}"
HFD_TOOL="${HFD_TOOL:-auto}"
# default: resume the latest checkpoint under the computed output dir when one exists
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-auto}"

usage() {
    cat <<'EOF'
Usage:
  bash scripts/train_recon_local.sh [options]

Options:
  --recon_model_code CODE       Model code or explicit model directory (default: contriever-msmarco)
                                Supported codes: contriever, contriever-msmarco (also contriever-msmacro),
                                ance, bge-m3, simlm, simlm-msmarco, e5-base-v2, dpr-single, dpr-multi,
                                tas-b, dragon, condenser, cde, retromae_msmarco,
                                retromae_msmarco_finetune, retromae_msmarco_distill
  --model-root DIR              Local model root directory (default: <repo>/models/weights)
                                Also configurable via MODEL_ROOT or UCP_MODEL_ROOT.
  --decoder_base_model MODEL    Decoder backbone (default: google-bert/bert-large-uncased)
  --dataset_name NAME           BEIR dataset for reconstruction training (default: msmarco)
  --dataset_split SPLIT         Dataset split (default: test)
  --per_device_train_batch_size N
  --gradient_accumulation_steps N
  --num_train_epochs N
  --learning_rate R
  --seed N
  --save_steps N
  --logging_steps N
  --passage_max_len N
  --dataloader_num_workers N  DataLoader worker processes (default: 4). Throughput only;
                                does not change samples/order or trained weights.
  --fp16                        Use fp16 mixed precision (AMP).
  --bf16                        Use bf16 mixed precision (AMP). This is the default.
  --fp32                        Disable mixed precision; use full fp32 (exact reproduction).
  --activation_checkpointing    Enable activation/gradient checkpointing on the decoder
                                (much lower memory; lets you use --per_device_train_batch_size 256).
  --resume_from_checkpoint PATH|auto|none
                                Resume from a checkpoint directory. 'auto' (default)
                                resumes the latest checkpoint in the output dir if present;
                                'none' forces a fresh run.
  --hfd-tool auto|aria2c|wget   Download tool used by hfd.sh (default: auto)
  -h, --help                    Show this help

Environment overrides: PYTHON_BIN, MODEL_ROOT, HF_HOME, HF_ENDPOINT, HFD_TOOL,
                     FP16, BF16, DATALOADER_NUM_WORKERS, ACTIVATION_CHECKPOINTING.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --recon_model_code|--recon-model-code) RECON_MODEL_CODE="${2:?Missing model code}"; shift 2 ;;
        --model-root|--model_root) LOCAL_MODEL_ROOT="${2:?Missing model root}"; shift 2 ;;
        --decoder_base_model|--decoder-base-model) DECODER_BASE_MODEL="${2:?Missing decoder model}"; shift 2 ;;
        --dataset_name|--dataset-name) DATASET_NAME="${2:?Missing dataset name}"; shift 2 ;;
        --dataset_split|--dataset-split) DATASET_SPLIT="${2:?Missing dataset split}"; shift 2 ;;
        --per_device_train_batch_size|--per-device-train-batch-size) PER_DEVICE_TRAIN_BATCH_SIZE="${2:?Missing value}"; shift 2 ;;
        --gradient_accumulation_steps|--gradient-accumulation-steps) GRADIENT_ACCUMULATION_STEPS="${2:?Missing value}"; shift 2 ;;
        --num_train_epochs|--num-train-epochs) NUM_TRAIN_EPOCHS="${2:?Missing value}"; shift 2 ;;
        --learning_rate|--learning-rate) LEARNING_RATE="${2:?Missing value}"; shift 2 ;;
        --seed) SEED="${2:?Missing value}"; shift 2 ;;
        --save_steps|--save-steps) SAVE_STEPS="${2:?Missing value}"; shift 2 ;;
        --logging_steps|--logging-steps) LOGGING_STEPS="${2:?Missing value}"; shift 2 ;;
        --passage_max_len|--passage-max-len) PASSAGE_MAX_LEN="${2:?Missing value}"; shift 2 ;;
        --dataloader_num_workers|--dataloader-num-workers) DATALOADER_NUM_WORKERS="${2:?Missing value}"; shift 2 ;;
        --fp16) FP16=1; BF16=0; shift 1 ;;
        --bf16) BF16=1; FP16=0; shift 1 ;;
        --fp32) FP16=0; BF16=0; shift 1 ;;
        --activation_checkpointing|--activation-checkpointing|--gradient_checkpointing|--gradient-checkpointing) ACTIVATION_CHECKPOINTING=1; shift 1 ;;
        --resume_from_checkpoint|--resume-from-checkpoint) RESUME_FROM_CHECKPOINT="${2:?Missing checkpoint path or auto/none}"; shift 2 ;;
        --hfd-tool|--hfd_tool) HFD_TOOL="${2:?Missing hfd tool}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

# Make a relative model root usable regardless of the caller's working directory.
if [[ "$LOCAL_MODEL_ROOT" != /* ]]; then
    LOCAL_MODEL_ROOT="$REPO_ROOT/$LOCAL_MODEL_ROOT"
fi
LOCAL_MODEL_ROOT="${LOCAL_MODEL_ROOT%/}"

# Context-encoder HF repo id for each supported recon_model_code.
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

is_complete_model_dir() {
    local dir="$1"
    [[ -d "$dir" ]] || return 1
    [[ -f "$dir/config.json" ]] || return 1
    [[ -f "$dir/model.safetensors" || -f "$dir/pytorch_model.bin" \
        || -f "$dir/model.safetensors.index.json" || -f "$dir/pytorch_model.bin.index.json" ]]
}

MODEL_DIR=""
if is_complete_model_dir "$RECON_MODEL_CODE"; then
    MODEL_DIR="$(cd "$RECON_MODEL_CODE" && pwd)"
fi

if [[ -z "$MODEL_DIR" ]]; then
    REPO_ID="${MODEL_HUB_IDS[$RECON_MODEL_CODE]:-}"
    if [[ -z "$REPO_ID" && "$RECON_MODEL_CODE" == */* ]]; then
        # Allow an explicit Hugging Face repo id or a local path through the same option.
        REPO_ID="$RECON_MODEL_CODE"
    fi
    if [[ -z "$REPO_ID" ]]; then
        echo "Unsupported recon_model_code: $RECON_MODEL_CODE" >&2
        usage
        exit 1
    fi

    LOCAL_DIR_NAME="${REPO_ID##*/}"
    for candidate in "$LOCAL_MODEL_ROOT/$RECON_MODEL_CODE" "$LOCAL_MODEL_ROOT/$LOCAL_DIR_NAME"; do
        if is_complete_model_dir "$candidate"; then
            MODEL_DIR="$(cd "$candidate" && pwd)"
            break
        fi
    done
fi

if [[ -z "$MODEL_DIR" ]]; then
    # Keep the repo self-contained: download missing weights into models/weights by default.
    mkdir -p "$LOCAL_MODEL_ROOT"
    TARGET_DIR="$LOCAL_MODEL_ROOT/$LOCAL_DIR_NAME"
    echo "Local weights for '$RECON_MODEL_CODE' not found under '$LOCAL_MODEL_ROOT'." >&2
    echo "Downloading $REPO_ID to $TARGET_DIR with hfd.sh ..." >&2
    HFD_ARGS=(--local-dir "$TARGET_DIR")
    if [[ "$HFD_TOOL" != "auto" ]]; then
        HFD_ARGS+=(--tool "$HFD_TOOL")
    elif ! command -v aria2c >/dev/null 2>&1; then
        HFD_ARGS+=(--tool wget)
    fi
    bash "$REPO_ROOT/scripts/hfd.sh" "$REPO_ID" "${HFD_ARGS[@]}"
    if ! is_complete_model_dir "$TARGET_DIR"; then
        echo "Download finished but no complete model was found at: $TARGET_DIR" >&2
        exit 1
    fi
    MODEL_DIR="$TARGET_DIR"
fi

# Make the selected model path visible to this process.
export USE_HUB_KERNELS=NO
export HF_HUB_OFFLINE=1
export WANDB_MODE=offline
# Reduce CUDA allocator fragmentation for the large (250k-vocab) loss allocations.
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}}"

echo "recon_model_code: $RECON_MODEL_CODE"
echo "recon_model_path: $MODEL_DIR"
echo "resume_from_checkpoint: $RESUME_FROM_CHECKPOINT"

cd "$REPO_ROOT"
RESUME_ARGS=()
if [[ -n "$RESUME_FROM_CHECKPOINT" ]]; then
    RESUME_ARGS+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")
fi
AMP_ARGS=()
if [[ "$FP16" == "1" ]]; then
    AMP_ARGS+=(--fp16)
elif [[ "$BF16" == "1" ]]; then
    AMP_ARGS+=(--bf16)
fi
CKPT_ARGS=()
if [[ "$ACTIVATION_CHECKPOINTING" == "1" ]]; then
    CKPT_ARGS+=(--activation_checkpointing)
fi

exec "$PYTHON_BIN" reconstruction_model_train_trainer.py \
  --recon_model_code "$RECON_MODEL_CODE" \
  --recon_model_path "$MODEL_DIR" \
  --decoder_base_model "$DECODER_BASE_MODEL" \
  --dataset_name "$DATASET_NAME" \
  --dataset_split "$DATASET_SPLIT" \
  --per_device_train_batch_size "$PER_DEVICE_TRAIN_BATCH_SIZE" \
  --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS" \
  --num_train_epochs "$NUM_TRAIN_EPOCHS" \
  --learning_rate "$LEARNING_RATE" \
  --seed "$SEED" \
  --save_steps "$SAVE_STEPS" \
  --logging_steps "$LOGGING_STEPS" \
  --passage_max_len "$PASSAGE_MAX_LEN" \
  --dataloader_num_workers "$DATALOADER_NUM_WORKERS" \
  "${AMP_ARGS[@]}" \
  "${CKPT_ARGS[@]}" \
  "${RESUME_ARGS[@]}"
