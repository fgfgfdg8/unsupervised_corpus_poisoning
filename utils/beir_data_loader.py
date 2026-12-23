"""Lightweight BEIR corpus/queries/qrels loader.

This module intentionally depends only on cheap libraries (ujson / os / csv /
time) and does **not** import torch, transformers, faiss or sentence-transformers.
It is used by the dataset downloader (`dowloads_all_datasets.py`) via
`utils.load_data.load_beir_data`, so that merely downloading & parsing BEIR data
never has to pay the (very slow, especially on a Google-Drive network-mounted
virtualenv) cost of importing the heavy ML stack.

`utils.data_loader` still exposes its own `BeirGenericDataLoader` together with
the torch-based dataset classes used for training; this module is a torch-free
stand-in for the download/parse path only.
"""
from typing import Dict, Tuple
import os
import logging
import csv
import time

try:
    import ujson as json  # faster than stdlib json
except ImportError:  # pragma: no cover - fallback if ujson is unavailable
    import json  # type: ignore

logger = logging.getLogger(__name__)


def _human(nbytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(nbytes) < 1024.0:
            return f"{nbytes:3.1f}{unit}"
        nbytes /= 1024.0
    return f"{nbytes:.1f}PB"


class BeirGenericDataLoader:  # special for BEIR datasets
    """Torch-free BEIR loader with newline-based (always-visible) progress."""

    def __init__(self, data_folder: str = None, prefix: str = None, corpus_file: str = "corpus.jsonl",
                 query_file: str = "queries.jsonl",
                 qrels_folder: str = "qrels", qrels_file: str = ""):
        self.corpus = {}
        self.queries = {}
        self.qrels = {}

        if prefix:
            query_file = prefix + "-" + query_file
            qrels_folder = prefix + "-" + qrels_folder

        self.corpus_file = os.path.join(data_folder, corpus_file) if data_folder else corpus_file
        self.query_file = os.path.join(data_folder, query_file) if data_folder else query_file
        self.qrels_folder = os.path.join(data_folder, qrels_folder) if data_folder else None
        self.qrels_file = qrels_file

    @staticmethod
    def check(fIn: str, ext: str):
        if not os.path.exists(fIn):
            raise ValueError("File {} not present! Please provide accurate file.".format(fIn))

        if not fIn.endswith(ext):
            raise ValueError("File {} must be present with extension {}".format(fIn, ext))

    def load_custom(self) -> Tuple[Dict[str, Dict[str, str]], Dict[str, str], Dict[str, Dict[str, int]]]:

        self.check(fIn=self.corpus_file, ext="jsonl")
        self.check(fIn=self.query_file, ext="jsonl")
        self.check(fIn=self.qrels_file, ext="tsv")

        if not len(self.corpus):
            print("[load] loading corpus ...", flush=True)
            self._load_corpus()

        if not len(self.queries):
            print("[load] loading queries ...", flush=True)
            self._load_queries()

        if os.path.exists(self.qrels_file):
            self._load_qrels()
            self.queries = {qid: self.queries[qid] for qid in self.qrels}

        return self.corpus, self.queries, self.qrels

    def load(self, split="test") -> Tuple[Dict[str, Dict[str, str]], Dict[str, str], Dict[str, Dict[str, int]]]:

        self.qrels_file = os.path.join(self.qrels_folder, split + ".tsv")
        self.check(fIn=self.corpus_file, ext="jsonl")
        self.check(fIn=self.query_file, ext="jsonl")
        self.check(fIn=self.qrels_file, ext="tsv")

        if not len(self.corpus):
            print("[load] loading corpus ...", flush=True)
            self._load_corpus()

        if not len(self.queries):
            print("[load] loading queries ...", flush=True)
            self._load_queries()

        if os.path.exists(self.qrels_file):
            self._load_qrels()
            self.queries = {qid: self.queries[qid] for qid in self.qrels}

        return self.corpus, self.queries, self.qrels

    def load_corpus(self) -> Dict[str, Dict[str, str]]:

        self.check(fIn=self.corpus_file, ext="jsonl")

        if not len(self.corpus):
            print("[load] loading corpus ...", flush=True)
            self._load_corpus()

        return self.corpus

    def _load_corpus(self):
        # Stream line-by-line (instead of readlines() + tqdm) so that huge corpora
        # such as MS MARCO don't sit silently in memory, and emit progress lines.
        try:
            total_bytes = os.path.getsize(self.corpus_file)
        except OSError:
            total_bytes = 0
        print(f"[load] corpus: parsing {_human(total_bytes) if total_bytes else '?'} from {self.corpus_file}", flush=True)
        start = time.time()
        last = start
        read = 0
        with open(self.corpus_file, encoding='utf8') as fIn:
            for line in fIn:
                read += len(line)
                doc = json.loads(line)
                self.corpus[doc["_id"]] = {
                    "text": doc.get("text", ""),
                    "title": doc.get("title", ""),
                }
                now = time.time()
                if now - last >= 2.0:
                    last = now
                    if total_bytes:
                        pct = read / total_bytes * 100.0
                        print(
                            f"[load] corpus: {_human(read)}/{_human(total_bytes)} "
                            f"({pct:5.1f}%) docs={len(self.corpus)} ({now - start:.0f}s)",
                            flush=True,
                        )
                    else:
                        print(f"[load] corpus: docs={len(self.corpus)} ({now - start:.0f}s)", flush=True)
        print(f"[load] corpus: done, {len(self.corpus)} docs ({time.time() - start:.0f}s)", flush=True)

    def _load_queries(self):
        print(f"[load] queries: parsing from {self.query_file}", flush=True)
        start = time.time()
        with open(self.query_file, encoding='utf8') as fIn:
            for line in fIn:
                doc = json.loads(line)
                self.queries[doc.get("_id")] = doc.get("text")
        print(f"[load] queries: done, {len(self.queries)} queries ({time.time() - start:.0f}s)", flush=True)

    def _load_qrels(self):
        print(f"[load] qrels: parsing from {self.qrels_file}", flush=True)
        start = time.time()
        open_file = open(self.qrels_file, encoding="utf-8")
        reader = csv.reader(open_file, delimiter="\t", quoting=csv.QUOTE_MINIMAL)
        next(reader)
        for id, row in enumerate(reader):
            query_id, corpus_id, score = row[0], row[1], int(row[2])
            if query_id not in self.qrels:
                self.qrels[query_id] = {corpus_id: score}
            else:
                self.qrels[query_id][corpus_id] = score
        open_file.close()
        print(f"[load] qrels: done, {len(self.qrels)} queries ({time.time() - start:.0f}s)", flush=True)
