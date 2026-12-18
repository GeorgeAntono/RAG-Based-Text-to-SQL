#!/usr/bin/env python
import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

import config
from config import EXPERIMENTS, get_splits_to_run, get_experiments_to_run, switch_split_and_reload

from sort_directories import sort_files_and_dirs_by_date
from model_call.query_model import call_model
from pipelines.utils import get_last_processed_index
from pipelines.docrag_utils import build_prompt, extract_schema_info, query_documentation_by_embedding, build_docrag_schema_strings
from pipelines.rag_utils import execution_match
from document_loader.documentation_db_matching import preload_db_schemas

from question_cache.question_caching import (
    build_or_update_question_embedding_cache,
    get_cached_embedding_or_build,
)

from vector_store.query_faiss import (
    load_faiss_store,
)

from embedding_function.get_generic_embedding_function_milvus import get_embedding_function

csv.field_size_limit(10**7)

os.environ["HF_HUB_OFFLINE"] = "1"
load_dotenv()

OUTPUT_PATH = os.getenv("OUTPUT_PATH")


def run_pipeline(split, db_root_path, experiment_key, delay, top_k):
    experiment_config = EXPERIMENTS[experiment_key]

    dataset = experiment_config["dataset"]
    train_data_path = config.DB_TABLES
    collection_name = experiment_config["collections"][dataset][split]

    with open(train_data_path, "r", encoding="utf-8") as f:
        train_data = json.load(f)

    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")

    output_base = Path(OUTPUT_PATH)
    csv_dir = output_base / "docrag_csv" / dataset / split / experiment_key
    csv_dir.mkdir(parents=True, exist_ok=True)

    output_csv = csv_dir / f"{timestamp}_results.csv"

    sorted_results = sort_files_and_dirs_by_date(csv_dir)
    custom_csv_path = None

    if sorted_results:
        custom_csv_path = csv_dir / sorted_results[0]
        print(f"Most recent item: {custom_csv_path}")

    if custom_csv_path and custom_csv_path.exists():
        last_idx = get_last_processed_index(custom_csv_path)
        output_csv = custom_csv_path
    else:
        last_idx = -1

    print(f"Resuming from idx {last_idx + 1}")

    db_documents = preload_db_schemas()

    embedding_fn = get_embedding_function()

    cache_dir = output_base / "docrag_csv" / dataset / split / "taxonomy_pairs"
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

    processed_ids = set()

    if output_csv.exists():
        with open(output_csv, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                processed_ids.add(int(row["idx"]))

    print(f"Output csv: {output_csv}")

    with open(output_csv, mode, newline="", encoding="utf-8") as csvfile:
        fieldnames = [
            "idx",
            "question",
            "db_id",
            "reference_sql",
            "generated_sql",
            "correct",
            "error",
            "top_databases",
            "prompt",
        ]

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

            top_databases = query_documentation_by_embedding(
                query_embedding=query_embedding,
                top_k=top_k,
                index=index,
                metadata=metadata,
            )

            if not top_databases:
                print(f"Skipping query {idx_counter}: no relevant databases found.")
                continue

            print(f"Top {top_k} databases for query {idx_counter}: {top_databases}")

            matched_schemas = extract_schema_info(db_documents, top_databases)

            evidence, desc_str, fk_str = build_docrag_schema_strings(
                db_documents=db_documents,
                matched_schemas=matched_schemas,
            )

            prompt = build_prompt(question, evidence, desc_str, fk_str)

            if last_call_time is not None:
                elapsed = time.time() - last_call_time
                if elapsed < delay:
                    time.sleep(delay - elapsed)

            last_call_time = time.time()

            generated_sql = call_model(prompt)
            generated_sql = generated_sql.strip("`sqlite").strip().strip("```").strip()

            db_path = Path(db_root_path) / f"{db_id}/{db_id}.sqlite"

            em_result, em_error = execution_match(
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
                "correct": int(em_result),
                "error": em_error,
                "top_databases": top_databases,
                "prompt": prompt,
            })

            csvfile.flush()

            print(f"IDX: {idx_counter}")
            print(f"DB_ID: {db_id}")
            print(f"Processed question: {question}")
            print(f"Reference SQL: {reference_sql}")
            print(f"Generated SQL: {generated_sql}")
            print(f"Correct: {'Yes' if em_result else 'No'}")
            print("-" * 50)


if __name__ == "__main__":
    print("Running FAISS DocRAG SQL generation experiments...\n")

    for experiment_key in get_experiments_to_run():
        for split in get_splits_to_run():

            if experiment_key not in (
                "docrag","docaug_desc","docaug_entity","docaug_context_entity"
            ):
                raise Exception(
                    "You should change the experiment key in .env to match DOCRAG experiments."
                )

            dataset = EXPERIMENTS[experiment_key]["dataset"]
            topk = EXPERIMENTS[experiment_key]["topk"]
            print(f"▶ Running: DATASET={dataset}, SPLIT={split}, EXPERIMENT={experiment_key}")

            run_pipeline(
                split=split,
                db_root_path=config.DB_ROOT_PATH,
                experiment_key=experiment_key,
                delay=0,
                top_k=topk,
            )

            switch_split_and_reload()

            print(f"✔ Finished: SPLIT={split}, EXPERIMENT={experiment_key}\n")

    print("Done.")