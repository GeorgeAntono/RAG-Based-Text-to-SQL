import argparse
import csv
import json
import os
from logging import raiseExceptions
from pathlib import Path
from typing import Any, Dict, List

import faiss
import numpy as np
from dotenv import load_dotenv

from sort_directories import sort_files_and_dirs_by_date
from embedding_function.get_generic_embedding_function_milvus import get_embedding_function

load_dotenv()

DOCUMENTATION_STORAGE = os.getenv("DOCUMENTATION_STORAGE")
FAISS_DIR = Path(os.getenv("FAISS_DIR", "faiss_store"))


def get_most_recent_documentation_csv(dataset, split, experiment_key) -> Path:

    output_path = Path(DOCUMENTATION_STORAGE) / "docs_csv" / dataset / split / experiment_key

    sorted_results = sort_files_and_dirs_by_date(output_path)

    if not sorted_results:
        raise FileNotFoundError(f"No documentation files found in: {output_path}")

    most_recent_item = output_path / sorted_results[0]
    print(f"Most recent item: {most_recent_item}")

    return most_recent_item


def load_csv_documentation(csv_file: Path) -> List[Dict[str, Any]]:
    """
    Loads database documentation from CSV.

    Expected CSV format:
    database_name, documentation
    """
    database_docs = []

    with open(csv_file, mode="r", encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        next(reader)

        for row in reader:
            if len(row) < 2:
                continue

            database_name, documentation = row[0], row[1]

            database_docs.append({
                "database_name": database_name,
                "documentation": documentation,
            })

    return database_docs


def add_to_faiss_documentation(
    csv_file: Path,
    faiss_index_path: Path,
    faiss_metadata_path: Path,
) -> None:
    FAISS_DIR.mkdir(parents=True, exist_ok=True)

    embedding_fn = get_embedding_function("thenlper/gte-large")
    print("Got embedding function: thenlper/gte-large")

    documentation_data = load_csv_documentation(csv_file)
    print(f"Loaded {len(documentation_data)} documentation entries.")

    db_names = [item["database_name"] for item in documentation_data]
    doc_texts = [item["documentation"] for item in documentation_data]

    print("Computing embeddings...")
    embeddings = np.array(embedding_fn(doc_texts), dtype=np.float32)

    dim = embeddings.shape[1]

    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    metadata_records = []

    for i, item in enumerate(documentation_data):
        metadata_records.append({
            "faiss_id": i,
            "id": str(i),
            "database_name": item["database_name"],
            "source": item["documentation"],
            "metadata": {
                "db": item["database_name"],
                "database_name": item["database_name"],
            },
        })

    faiss.write_index(index, str(faiss_index_path))

    with open(faiss_metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata_records, f, indent=2, ensure_ascii=False)

    print(f"Saved FAISS index to: {faiss_index_path}")
    print(f"Saved metadata to: {faiss_metadata_path}")


def clear_faiss_store(
    faiss_index_path: Path,
    faiss_metadata_path: Path,
) -> None:
    if faiss_index_path.exists():
        faiss_index_path.unlink()
        print(f"Deleted {faiss_index_path}")

    if faiss_metadata_path.exists():
        faiss_metadata_path.unlink()
        print(f"Deleted {faiss_metadata_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Reset FAISS documentation store.")
    parser.add_argument("--csv_file", help="Path to documentation CSV file.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing FAISS index and metadata files."
    )
    args = parser.parse_args()

    if args.reset:
        import config
        from config import (
            get_splits_to_run,
            get_experiments_to_run,
            EXPERIMENTS,
        )
        for split in get_splits_to_run():
            for experiment_key in get_experiments_to_run():
                dataset = EXPERIMENTS[experiment_key]["dataset"]

                print(f"▶ : DATASET={dataset}, SPLIT={split}, EXPERIMENT={experiment_key}")
                collection_name = EXPERIMENTS[experiment_key]["collections"][dataset][split]
                faiss_index_path = FAISS_DIR / f"{collection_name}.index"
                faiss_metadata_path = FAISS_DIR / f"{collection_name}_metadata.json"

                print("Clearing FAISS documentation store")
                clear_faiss_store(faiss_index_path, faiss_metadata_path)
        return

    import config
    from config import (
        get_splits_to_run,
        get_experiments_to_run,
        EXPERIMENTS,
    )
    for split in get_splits_to_run():
        for experiment_key in get_experiments_to_run():

            if experiment_key not in ("docrag", "docaug_desc", "docaug_entity", "docaug_context_entity"):
                raise Exception("You should change the experiment key in .env to match DOCRAG experiments.")

            dataset = EXPERIMENTS[experiment_key]["dataset"]

            print(f"▶ : DATASET={dataset}, SPLIT={split}, EXPERIMENT={experiment_key}")
            collection_name = EXPERIMENTS[experiment_key]["collections"][dataset][split]
            faiss_index_path = FAISS_DIR / f"{collection_name}.index"
            faiss_metadata_path = FAISS_DIR / f"{collection_name}_metadata.json"

            collection_exists = faiss_index_path.exists() or faiss_metadata_path.exists()

            if collection_exists:
                if not args.overwrite:
                    print(
                        f"⚠️ Skipping {experiment_key}: FAISS index or metadata already exists. "
                        f"Use --overwrite to rebuild it."
                    )
                    continue

                print(f"♻️ Overwriting existing FAISS collection for {experiment_key}")

                faiss_index_path.unlink(missing_ok=True)
                faiss_metadata_path.unlink(missing_ok=True)

            csv_file = Path(args.csv_file) if args.csv_file else get_most_recent_documentation_csv(dataset,split,experiment_key)

            add_to_faiss_documentation(
                csv_file=csv_file,
                faiss_index_path=faiss_index_path,
                faiss_metadata_path=faiss_metadata_path,
            )


if __name__ == "__main__":
    main()