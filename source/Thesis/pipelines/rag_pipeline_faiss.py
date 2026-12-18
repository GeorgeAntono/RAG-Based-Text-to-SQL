#!/usr/bin/env python
import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from dotenv import load_dotenv

import config
from config import EXPERIMENTS, get_splits_to_run, get_experiments_to_run, switch_split_and_reload

from sort_directories import sort_files_and_dirs_by_date
from model_call.query_model import call_model
from pipelines.utils import get_last_processed_index
from question_cache.question_caching import (
    build_or_update_question_embedding_cache,
    get_cached_embedding_or_build,
)
from pipelines.rag_utils import build_prompt, evaluate_execution_match

from vector_store.query_faiss import (
    load_faiss_store,
    search_preloaded_faiss_by_embedding,
)
from embedding_function.get_generic_embedding_function_milvus import get_embedding_function

csv.field_size_limit(10**7)

os.environ["HF_HUB_OFFLINE"] = "1"
load_dotenv()

OUTPUT_PATH = os.getenv("OUTPUT_PATH")


def build_schema_strings_from_results(results):
    desc_items = []
    fk_items = []

    seen_descriptions = set()
    seen_fks = set()

    for result in results:
        table_description = result.get("source")
        metadata = result.get("metadata", {})

        if isinstance(metadata, str):
            metadata = json.loads(metadata)

        if table_description and table_description not in seen_descriptions:
            desc_items.append(table_description)
            seen_descriptions.add(table_description)

        fk_list = metadata.get("foreign_keys", [])

        for fk in fk_list:
            fk_key = (
                metadata.get("table"),
                fk.get("from_col"),
                fk.get("to_table"),
                fk.get("to_col"),
            )

            if fk_key not in seen_fks:
                fk_items.append(
                    f"Foreign Key from column '{fk['from_col']}' "
                    f"(Table: {metadata['table']}) -> column '{fk['to_col']}' "
                    f"(Table: {fk['to_table']})"
                )
                seen_fks.add(fk_key)

    desc_str = (
        "Table descriptions based on database schema (retrieved dynamically):\n"
        + "\n".join(desc_items)
    )

    fk_str = (
        "Foreign key constraints (retrieved dynamically):\n"
        + "\n".join(fk_items)
    )

    return desc_str, fk_str


def prepare_results_csv(output_csv, fieldnames):
    with output_csv.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        existing_fields = reader.fieldnames
        rows = list(reader)

    processed_ids = {int(row["idx"]) for row in rows}
    missing_fields = [name for name in fieldnames if name not in existing_fields]
    if not missing_fields:
        return processed_ids, existing_fields

    fieldnames = [*existing_fields, *missing_fields]
    with TemporaryDirectory(dir=output_csv.parent) as temp_dir:
        updated_csv = Path(temp_dir) / output_csv.name
        with updated_csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        updated_csv.replace(output_csv)
    return processed_ids, fieldnames


def run_pipeline(split, db_root_path, experiment_key, delay, top_k=5):
    experiment_config = EXPERIMENTS[experiment_key]

    dataset = experiment_config["dataset"]
    train_data_path = config.DB_TABLES
    collection_name = experiment_config["collections"][dataset][split]

    with open(train_data_path, "r", encoding="utf-8") as f:
        train_data = json.load(f)

    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")

    output_base = Path(OUTPUT_PATH)
    csv_dir = output_base / "outputs_csv" / dataset / split / experiment_key
    csv_dir.mkdir(parents=True, exist_ok=True)

    output_csv = csv_dir / f"{timestamp}_results.csv"

    sorted_results = sort_files_and_dirs_by_date(csv_dir)
    custom_csv_path = None
    flag_new_file = False

    if sorted_results and not flag_new_file:
        custom_csv_path = csv_dir / sorted_results[0]
        print(f"Most recent item: {custom_csv_path}")

    if custom_csv_path and custom_csv_path.exists():
        last_idx = get_last_processed_index(custom_csv_path)
        output_csv = custom_csv_path
    else:
        last_idx = -1

    print(f"Resuming from idx {last_idx + 1}")

    embedding_fn = get_embedding_function()

    cache_dir = output_base / "outputs_csv" / dataset / split / "taxonomy_pairs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"question_embedding_cache_{dataset}_{split}.pkl"

    index, metadata = load_faiss_store(collection_name)

    embedding_cache = build_or_update_question_embedding_cache(
        rows=train_data,
        embedding_fn=embedding_fn,
        cache_path=cache_path,
    )

    print(f"Built or loaded question embedding cache with {len(embedding_cache)} entries.")

    file_exists = output_csv.exists()
    file_not_empty = file_exists and output_csv.stat().st_size > 0
    mode = "a" if file_not_empty else "w"
    fieldnames = [
        "idx",
        "question",
        "db_id",
        "reference_sql",
        "generated_sql",
        "correct",
        "error",
        "prompt",
        "execution_status",
    ]
    processed_ids = set()
    if file_not_empty:
        processed_ids, fieldnames = prepare_results_csv(output_csv, fieldnames)

    with open(output_csv, mode, newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        if not file_not_empty:
            writer.writeheader()

        last_call_time = None

        for example in train_data:
            db_id = example["db_id"]
            idx_counter = int(example["idx"])

            if idx_counter in processed_ids:
                continue

            if db_id == "flight_2":
                continue

            question = example["question"]
            reference_sql = example["query"]

            query_embedding = get_cached_embedding_or_build(
                row=example,
                embedding_cache=embedding_cache,
                embedding_fn=embedding_fn,
                cache_path=cache_path,
            )

            results = search_preloaded_faiss_by_embedding(
                query_embedding=query_embedding,
                top_k=top_k,
                index=index,
                metadata=metadata,
            )

            evidence = ""
            desc_str, fk_str = build_schema_strings_from_results(results)

            prompt = build_prompt(question, evidence, desc_str, fk_str)

            if last_call_time is not None:
                elapsed = time.time() - last_call_time
                if elapsed < delay:
                    time.sleep(delay - elapsed)

            last_call_time = time.time()

            generated_sql = call_model(prompt)
            generated_sql = generated_sql.strip("`sqlite").strip().strip("```").strip()

            db_path = Path(db_root_path) / f"{db_id}/{db_id}.sqlite"

            evaluation = evaluate_execution_match(
                db_path=db_path,
                generated_sql=generated_sql,
                gold_sql=reference_sql,
            )

            writer.writerow({
                "idx": idx_counter,
                "question": question,
                "db_id": db_id,
                "reference_sql": reference_sql,
                "generated_sql": generated_sql,
                "correct": evaluation.correct,
                "error": evaluation.error,
                "prompt": prompt,
                "execution_status": evaluation.status,
            })

            csvfile.flush()

            print(f"IDX: {idx_counter}")
            print(f"DB_ID: {db_id}")
            print(f"Processed question: {question}")
            print(f"Reference SQL: {reference_sql}")
            print(f"Generated SQL: {generated_sql}")
            print(f"Correct: {'Yes' if evaluation.correct else 'No'}")
            print("-" * 50)


if __name__ == "__main__":
    print("Running SQL generation experiments...\n")

    for experiment_key in get_experiments_to_run():
        for split in get_splits_to_run():
            dataset = EXPERIMENTS[experiment_key]["dataset"]
            topk = EXPERIMENTS[experiment_key]["topk"]
            print(f"▶ Running: DATASET={dataset}, SPLIT={split}, EXPERIMENT={experiment_key}")

            db_root_path = config.DB_ROOT_PATH

            run_pipeline(
                split=split,
                db_root_path=db_root_path,
                experiment_key=experiment_key,
                delay=0,
                top_k=topk,
            )

            switch_split_and_reload()

            print(f"✔ Finished: SPLIT={split}, EXPERIMENT={experiment_key}\n")

    print("Done.")
