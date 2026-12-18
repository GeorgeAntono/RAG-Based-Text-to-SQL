#!/usr/bin/env python
import csv
csv.field_size_limit(10**7)

from truncation_faiss.truncation_utils import (enrich_rows_with_gold_retrieval_error_and_truncation,
                                               save_retrieval_diagnostics)
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
import sys
import os

from sort_directories import sort_files_and_dirs_by_date
from pipelines.utils import load_csv_rows
from question_cache.question_caching import build_or_update_question_embedding_cache


def enable_prints():
    sys.stdout = sys.__stdout__


from embedding_function.get_generic_embedding_function_milvus import get_embedding_function
from vector_store.query_faiss import (
    load_faiss_store,
)
from document_loader.documentation_db_matching import preload_db_schemas
from config import EXPERIMENTS, switch_split_and_reload
from config import get_splits_to_run, get_experiments_to_run

load_dotenv()

OUTPUT_PATH = os.getenv("OUTPUT_PATH")
SQLMONITOR_PATH = os.getenv("SQLMONITOR_PATH")
DATASET = os.getenv("DATASET")

def truncation(split, experiment_key):
    experiment_config = EXPERIMENTS[experiment_key]
    collection_name = experiment_config["collections"][DATASET][split] # used later with get_collection(collection_name)
    dataset = experiment_config["dataset"]
    db_documents = preload_db_schemas()

    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    path = Path(OUTPUT_PATH)

    output_path = Path(path / "outputs_csv" / dataset / split)
    result_files = [
        directory / name
        for directory in (output_path / experiment_key, output_path)
        if directory.is_dir()
        for name in sort_files_and_dirs_by_date(directory)
        if name.endswith("_results.csv") and (directory / name).is_file()
    ]
    custom_csv_path = max(result_files, key=lambda file: file.name, default=None)
    if custom_csv_path is None:
        raise FileNotFoundError(f"No RAG results CSV found under {output_path}")
    print(f"Most recent item: {custom_csv_path}")

    # Preload embedding function
    embedding_fn = get_embedding_function()

    cache_path = output_path / "taxonomy_pairs" / f"question_embedding_cache_{dataset}_{split}.pkl"

    # Preload Milvus collection
    index, metadata = load_faiss_store(collection_name)

    # Load rows from taxonomy/output CSV
    rows = load_csv_rows(custom_csv_path)
    print(f"Loaded {len(rows)} rows from CSV.")

    num_docs = index.ntotal
    threshold = 10
    print("Num_docs: ", num_docs)
    print("Threshold: ", threshold)
    embedding_cache = build_or_update_question_embedding_cache(
        rows=rows,
        embedding_fn=embedding_fn,
        cache_path=cache_path,

    )

    records = enrich_rows_with_gold_retrieval_error_and_truncation(
        rows=rows,
        index=index,
        metadata=metadata,
        embedding_cache=embedding_cache,
        db_documents=db_documents,
        top_k=5,
        deep_k=num_docs,
        truncation_threshold=threshold
    )

    for root_path in [OUTPUT_PATH, SQLMONITOR_PATH]:
        root_path = Path(root_path)
        if root_path == OUTPUT_PATH:
            csv_dir = Path(root_path / "truncation_results_with_threshold" / f"{dataset}" / f"{split}"/ f"{experiment_key}")
        else:
            csv_dir = Path(root_path / "naiverag" / f"{dataset}" / f"{split}")

        csv_dir.mkdir(parents=True, exist_ok=True)
        output_csv = csv_dir / f"{timestamp}_results.csv"

        save_retrieval_diagnostics(
            records,
            output_csv
        )

print("Running truncation script...\n")

for experiment_key in get_experiments_to_run():
    for split in get_splits_to_run():
        if experiment_key not in (
                "naiverag"
        ):
            raise Exception(
                "You should change the experiment key in .env to match Naive RAG experiment."
            )
        DATASET = EXPERIMENTS[experiment_key]["dataset"]
        print(f"▶ Running: DATASET={DATASET}, SPLIT={split}, EXPERIMENT={experiment_key}")

        truncation(split, experiment_key)

        print(f"✔ Finished: SPLIT={split}, EXPERIMENT={experiment_key}\n")

        switch_split_and_reload()

print("Done.")
