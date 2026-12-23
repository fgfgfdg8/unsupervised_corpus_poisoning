import sys

# Importing load_data pulls in torch/transformers/faiss/sentence-transformers, which
# can take tens of seconds and prints nothing on its own. Announce it up front so a
# slow import is not mistaken for a hang.
print("[start] dowloads_all_datasets: preparing (light imports, torch NOT required) ...", flush=True)

from utils.load_data import load_beir_data

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")


def main():
    dataset_list =["msmarco", "trec-covid", "nfcorpus", "nq", "hotpotqa", "fiqa", "arguana", "webis-touche2020", "quora" ,"dbpedia-entity" ,"scidocs", "fever", "climate-fever", "scifact"] ##"cqadupstack",
    for i, sub_dataset in enumerate(dataset_list, 1):
        print(f"[{i}/{len(dataset_list)}] loading {sub_dataset} ...", flush=True)
        corpus, queries, qrels = load_beir_data(sub_dataset, 'test')
        print(f"loaded: {sub_dataset} (corpus={len(corpus)}, queries={len(queries)})", flush=True)
    print("All datasets loaded.", flush=True)

if __name__ == '__main__':
    main()