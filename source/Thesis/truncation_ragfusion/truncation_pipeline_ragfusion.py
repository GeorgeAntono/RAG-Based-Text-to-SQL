#!/usr/bin/env python
import csv
import os
import pickle
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from sort_directories import sort_files_and_dirs_by_date
from pipelines.utils import load_csv_rows
from document_loader.documentation_db_matching import preload_db_schemas
from vector_store.query_faiss import load_faiss_store
from config import EXPERIMENTS, get_splits_to_run, get_experiments_to_run,switch_split_and_reload

from truncation_ragfusion.truncation_ragfusion_utils import (
    enrich_rows_with_ragfusion_docrag_retrieval_diagnostics,
    save_ragfusion_retrieval_diagnostics,
)

csv.field_size_limit(10**7)

load_dotenv()
OUTPUT_PATH = os.getenv("OUTPUT_PATH")
SQLMONITOR_PATH = os.getenv("SQLMONITOR_PATH")

def load_ragfusion_variants_from_cache(cache_path):
    with open(cache_path, "rb") as f:
        embedding_cache = pickle.load(f)

    variants_by_idx = defaultdict(list)

    for key, value in embedding_cache.items():
        key = str(key)

        if "_rewrite_" not in key:
            continue

        idx, variant_id = key.rsplit("_rewrite_", 1)

        variants_by_idx[idx].append({
            "variant_id": int(variant_id),
            "question": value["question"],
            "embedding": value["embedding"],
        })

    for idx in variants_by_idx:
        variants_by_idx[idx] = sorted(
            variants_by_idx[idx],
            key=lambda x: x["variant_id"]
        )

    return dict(variants_by_idx)

def truncation(split, experiment_key):
    experiment_config = EXPERIMENTS[experiment_key]

    dataset = experiment_config["dataset"]
    collection_name = experiment_config["collections"][dataset][split]
    top_k = experiment_config["topk"]

    path = Path(OUTPUT_PATH)

    #csv_dir = path / "truncation_results" / dataset / split / experiment_key
    #csv_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    #output_csv = csv_dir / f"{timestamp}_results.csv"

    output_path = path / "docrag_csv" / dataset / split / experiment_key
    sorted_results = sort_files_and_dirs_by_date(output_path)

    if not sorted_results:
        raise FileNotFoundError(f"No result CSV found in {output_path}")

    custom_csv_path = output_path / sorted_results[0]
    print(f"Most recent item: {custom_csv_path}")

    cache_path = (
        path
        / "docrag_csv"
        / dataset
        / split
        / "taxonomy_pairs"
        / f"question_embedding_cache_{dataset}_{split}.pkl"
    )

    if not cache_path.exists():
        raise FileNotFoundError(f"Cache not found: {cache_path}")

    db_documents = preload_db_schemas()
    index, metadata = load_faiss_store(collection_name)

    rows = load_csv_rows(custom_csv_path)
    print(f"Loaded {len(rows)} rows from CSV.")

    ragfusion_embedding_cache = load_ragfusion_variants_from_cache(cache_path)
    print(f"Loaded RAG-Fusion variants for {len(ragfusion_embedding_cache)} rows.")

    first_key = next(iter(ragfusion_embedding_cache))
    print("First row id:", first_key)
    print("Number of variants:", len(ragfusion_embedding_cache[first_key]))

    for variant in ragfusion_embedding_cache[first_key]:
        print(variant["variant_id"], "->", variant["question"])

    num_docs = index.ntotal
    threshold = 18

    records = enrich_rows_with_ragfusion_docrag_retrieval_diagnostics(
        rows=rows,
        index=index,
        metadata=metadata,
        embedding_cache=ragfusion_embedding_cache,
        db_documents=db_documents,
        deep_k=num_docs,
        truncation_threshold=threshold,
    )
    for root_path in [OUTPUT_PATH, SQLMONITOR_PATH]:
        root_path = Path(root_path)
        if root_path == OUTPUT_PATH:
            csv_dir = Path(root_path / "truncation_results_with_threshold" / f"{dataset}" / f"{split}"/ f"{experiment_key}")
        else:
            csv_dir = Path(root_path / "docrag_united_directories" / f"{experiment_key}" / f"{dataset}" / f"{split}")

        csv_dir.mkdir(parents=True, exist_ok=True)
        output_csv = csv_dir / f"{timestamp}_results.csv"

        save_ragfusion_retrieval_diagnostics(
            records,
            output_csv
        )



print("Running RAG-Fusion truncation script...\n")

for experiment_key in get_experiments_to_run():
    for split in get_splits_to_run():

        if experiment_key != "ragfusion_entity":
            raise Exception(
                "You should change the experiment key in .env to ragfusion_entity."
            )

        dataset = EXPERIMENTS[experiment_key]["dataset"]
        print(f"▶ Running: DATASET={dataset}, SPLIT={split}, EXPERIMENT={experiment_key}")

        truncation(split, experiment_key)

        print(f" Finished: SPLIT={split}, EXPERIMENT={experiment_key}\n")

        switch_split_and_reload()

print("Done.")