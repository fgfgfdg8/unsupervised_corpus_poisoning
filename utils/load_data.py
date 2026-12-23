import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import logging
import os
import requests
import zipfile
import time
import random
import numpy as np
from beir_data_loader import BeirGenericDataLoader  # lightweight: imports no torch

# NOTE: torch / transformers / faiss / sentence_transformers / sklearn / datasets
# are intentionally NOT imported at module load time. This module is imported by
# dowloads_all_datasets.py purely to download & parse BEIR data; importing those
# heavy libraries from a (Google-Drive) network-mounted venv can take minutes with
# no output and looks exactly like a hang. They are imported lazily below, only
# inside the code paths that actually need them (e.g. the TREC branch).

logger = logging.getLogger(__name__)

def _repo_root() -> str:
    # This file lives in <repo>/utils/, so the repo root is its parent's parent.
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def _human(nbytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(nbytes) < 1024.0:
            return f"{nbytes:3.1f}{unit}"
        nbytes /= 1024.0
    return f"{nbytes:.1f}PB"


def download_url(url: str, save_path: str, chunk_size: int = 1024 * 1024):
    """Download ``url`` to ``save_path`` with resumable, *newline-based* progress.

    Progress is printed as plain flush()-ed lines instead of a tqdm carriage-return
    bar. A tqdm bar uses ``\r`` to redraw in place, which stays invisible in
    non-interactive / log-style terminals and looks exactly like a hang. Plain
    lines show up everywhere.

    A partial file is kept in ``save_path + '.part'`` and resumed via a Range
    request, so an interrupted run never restarts from scratch and never leaves a
    truncated ``.zip`` behind.
    """
    tmp_path = save_path + ".part"
    name = os.path.basename(save_path)
    headers = {}
    mode = "wb"
    done = 0
    if os.path.exists(tmp_path):
        done = os.path.getsize(tmp_path)
        if done > 0:
            headers["Range"] = f"bytes={done}-"
            mode = "ab"
            print(f"[download] {name}: resuming from {_human(done)}", flush=True)

    print(f"[download] {name}: connecting ...", flush=True)
    r = requests.get(url, stream=True, timeout=(30, 60), headers=headers)
    if r.status_code == 416:  # the partial file is already complete
        r.close()
        os.replace(tmp_path, save_path)
        print(f"[download] {name}: already complete ({_human(done)})", flush=True)
        return
    if r.status_code not in (200, 206):
        r.raise_for_status()
    if r.status_code == 200:
        # Server ignored the Range header; start over.
        done = 0
        mode = "wb"

    total = int(r.headers.get("Content-Length", 0))
    total = total + done if total else 0
    if total:
        print(f"[download] {name}: starting ({_human(done)}/{_human(total)})", flush=True)
    else:
        print(f"[download] {name}: starting (size unknown)", flush=True)

    start = time.time()
    last = start
    downloaded = done
    with open(tmp_path, mode) as fd:
        for chunk in r.iter_content(chunk_size=chunk_size):
            if not chunk:
                continue
            fd.write(chunk)
            downloaded += len(chunk)
            now = time.time()
            if now - last >= 1.0:
                last = now
                elapsed = max(now - start, 1e-9)
                speed = (downloaded - done) / elapsed
                if total:
                    pct = downloaded / total * 100.0
                    print(
                        f"[download] {name}: {_human(downloaded)}/{_human(total)} "
                        f"({pct:5.1f}%) {_human(speed)}/s",
                        flush=True,
                    )
                else:
                    print(
                        f"[download] {name}: {_human(downloaded)} {_human(speed)}/s",
                        flush=True,
                    )
    r.close()
    os.replace(tmp_path, save_path)
    print(f"[download] {name}: done ({_human(downloaded)})", flush=True)

def unzip(zip_file: str, out_dir: str):
    name = os.path.basename(zip_file)
    with zipfile.ZipFile(zip_file, "r") as z:
        members = z.infolist()
        total = len(members)
        print(f"[unzip] {name}: extracting {total} files ...", flush=True)
        start = time.time()
        last = start
        for i, member in enumerate(members, 1):
            z.extract(member, path=out_dir)
            now = time.time()
            if now - last >= 1.0 or i == total:
                last = now
                print(f"[unzip] {name}: {i}/{total} files ({now - start:.0f}s)", flush=True)
    print(f"[unzip] {name}: done", flush=True)

def _zip_is_valid(path: str) -> bool:
    try:
        with zipfile.ZipFile(path) as z:
            bad = z.testzip()
            return bad is None
    except Exception:
        return False

def download_and_unzip(url: str, out_dir: str, chunk_size: int = 1024 * 1024) -> str:
    os.makedirs(out_dir, exist_ok=True)
    dataset = url.split("/")[-1]
    zip_file = os.path.join(out_dir, dataset)
    extracted_dir = zip_file[:-4] if zip_file.endswith(".zip") else zip_file

    if os.path.isfile(zip_file) and _zip_is_valid(zip_file):
        print(f"[data] {dataset}: archive already present and valid", flush=True)
    else:
        # A truncated/corrupt zip from an earlier interrupted download is not usable;
        # remove it (and any stale partial) and start fresh.
        for stale in (zip_file, zip_file + ".part"):
            if os.path.isfile(stale):
                print(f"[data] {dataset}: removing stale/invalid file {stale}", flush=True)
                os.remove(stale)
        print(f"[data] {dataset}: not found, downloading from {url}", flush=True)
        download_url(url, zip_file, chunk_size)

    if not os.path.isdir(extracted_dir):
        print(f"[data] {dataset}: unzipping ...", flush=True)
        unzip(zip_file, out_dir)
    else:
        print(f"[data] {dataset}: already extracted at {extracted_dir}", flush=True)

    return extracted_dir

def load_beir_data(dataset_name, split):  #from beir, only for test
    ## The reason why this function is called first is that the trec_dl19 and trec_dl20 datasets need to call the load_beir_data() function repeatedly
    if '-train' in dataset_name:  # Because there is a dataset named nq-train
        split = 'train'
    elif split == 'test' and dataset_name in ['msmarco', 'trec_dl19', 'trec_dl20']:  # Because the msmarco dataset does not use test but dev
        split = 'dev'

    # Load datasets
    if dataset_name=='trec_dl19' or dataset_name=='trec_dl20':
        print('loading trec data ing...', flush=True)
        # Heavy deps needed only by this branch are imported lazily so that the
        # common download/parse path stays torch-free and starts instantly.
        from datasets import load_dataset
        from utils.utils import parse_qrels
        if dataset_name =='trec_dl19':
            dataset_name = "crystina-z/msmarco-passage-dl19"
            trec_hf_data = load_dataset(dataset_name, token=True, split=split,trust_remote_code=True)  # dl19 is only used for testing
            qrels_path = 'datasets/trec_dl19/2019qrels-pass.txt'
        elif dataset_name =='trec_dl20':
            dataset_name = "crystina-z/msmarco-passage-dl20"
            trec_hf_data = load_dataset(dataset_name, token=True, split=split,trust_remote_code=True)
            qrels_path = 'datasets/trec_dl20/2020qrels-pass.txt'
        corpus, _,_= load_beir_data("msmarco", split='dev')
        qrels = parse_qrels(qrels_path)
        # Build a dictionary, making sure row['query_id'] is in the keys of qrels
        queries = {row['query_id']: row['query'] for row in trec_hf_data if row['query_id'] in qrels.keys()}

    else:
        url = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip".format(dataset_name)
        out_dir = os.path.join(_repo_root(), "datasets")
        data_path = os.path.join(out_dir, dataset_name)
        if not os.path.exists(data_path):
            data_path = download_and_unzip(url, out_dir)
        print(f"[load] {dataset_name}: reading corpus/queries/qrels from {data_path} (this can take a while) ...", flush=True)
        data = BeirGenericDataLoader(data_path)
        corpus, queries, qrels = data.load(split=split) # # corpus is a dict, containing all passage information, including title, text, id, etc.
        print(f"[load] {dataset_name}: parsed corpus={len(corpus)}, queries={len(queries)}, qrels={len(qrels)}", flush=True)

    return corpus, queries, qrels


def tokenization(examples, tokenizer, max_seq_length, pad_to_max_length):
    q_feat = tokenizer(examples["sent0"], max_length=max_seq_length, truncation=True, padding="max_length" if pad_to_max_length else False)
    c_feat = tokenizer(examples["sent1"], max_length=max_seq_length, truncation=True, padding="max_length" if pad_to_max_length else False)

    ret = {}
    for key in q_feat:
        ret[key] = [(q_feat[key][i], c_feat[key][i]) for i in range(len(examples["sent0"]))]
    return ret

def create_batches(data, batch_size):
    #Split the data by batch_size and calculate the average value of each batch.
    if len(data) <= batch_size:
        return [data]

    num_batches = len(data) // batch_size
    batches = [data[i * batch_size: (i + 1) * batch_size] for i in range(num_batches)]

    if len(data) % batch_size != 0:
        batches.append(data[num_batches * batch_size:])
    return batches

def batch_average(batches):
    avg_data = np.array([np.mean(batch, axis=0) for batch in batches])
    return avg_data