import argparse
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import faiss
import numpy as np
from dotenv import load_dotenv

from embedding_function.get_generic_embedding_function_milvus import get_embedding_function
from document_loader.database_init_spider import Spider_Initalizer

load_dotenv()

COLLECTION_NAME = os.getenv("COLLECTION_NAME", "spider_faiss")
DEV_SPIDER_DB_ROOT_PATH = os.getenv("DEV_SPIDER_DB_ROOT_PATH")
TEST_SPIDER_DB_ROOT_PATH = os.getenv("TEST_SPIDER_DB_ROOT_PATH")
SPLIT = os.getenv("SPLIT")

FAISS_DIR = Path(os.getenv("FAISS_DIR", "faiss_store"))



@dataclass
class Document:
    page_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def load_schema_from_sqlite(sqlite_root: str) -> List[Document]:
    documents = []
    root_path = Path(sqlite_root)

    db_names = [p.name for p in root_path.iterdir() if p.is_dir()]
    print("Found databases:", db_names)

    for db_id in db_names:
        if db_id == "flight_2":
            continue

        initializer = Spider_Initalizer(db_id,root_path)
        schema, pkfk = initializer.do_init()

        print(f"Database '{db_id}' initialized successfully.")

        for table, columns in schema.items():
            description = f"Database: {db_id}\nTable: {table}\nColumns:\n"
            columns_list = []

            for col, attr in columns.items():
                col_type = attr.get("type", "UNKNOWN")
                col_desc = attr.get("description", col)
                columns_list.append(col)
                description += f" - {col}: {col_type} ({col_desc})\n"

            primary_keys = pkfk.get("pk_dict", {}).get(table, [])
            foreign_keys = pkfk.get("fk_dict", {}).get(table, [])

            metadata = {
                "db": db_id,
                "table": table,
                "columns": columns_list,
                "primary_keys": primary_keys,
                "foreign_keys": foreign_keys,
            }

            documents.append(Document(page_content=description, metadata=metadata))

    return documents


def calculate_chunk_ids(chunks: List[Document]) -> List[Document]:
    for doc in chunks:
        db = doc.metadata.get("db", "unknown_db")
        table = doc.metadata.get("table", "unknown_table")
        doc.metadata["id"] = f"{db}:{table}"
    return chunks



def add_to_faiss_sqlite(chunks: List[Document], FAISS_INDEX_PATH, FAISS_METADATA_PATH) -> None:
    FAISS_DIR.mkdir(parents=True, exist_ok=True)

    embedding_fn = get_embedding_function("thenlper/gte-large")
    print("Got embedding function: thenlper/gte-large")

    text_contents = [doc.page_content for doc in chunks]

    print("Computing embeddings...")
    embeddings = np.array(embedding_fn(text_contents), dtype=np.float32)

    dim = embeddings.shape[1]

    # Cosine similarity via normalized vectors + inner product
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    chunks = calculate_chunk_ids(chunks)

    metadata_records = []

    for i, chunk in enumerate(chunks):
        metadata_copy = dict(chunk.metadata)
        chunk_id = metadata_copy.pop("id")

        metadata_records.append({
            "faiss_id": i,
            "id": chunk_id,
            "source": chunk.page_content,
            "metadata": metadata_copy,
        })

    faiss.write_index(index, str(FAISS_INDEX_PATH))

    with open(FAISS_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata_records, f, indent=2, ensure_ascii=False)

    print(f"Saved FAISS index to: {FAISS_INDEX_PATH}")
    print(f"Saved metadata to: {FAISS_METADATA_PATH}")




def clear_faiss_store(FAISS_INDEX_PATH, FAISS_METADATA_PATH) -> None:
    if FAISS_INDEX_PATH.exists():
        FAISS_INDEX_PATH.unlink()
        print(f"Deleted {FAISS_INDEX_PATH}")

    if FAISS_METADATA_PATH.exists():
        FAISS_METADATA_PATH.unlink()
        print(f"Deleted {FAISS_METADATA_PATH}")


def populate_db(source_path: str, FAISS_INDEX_PATH: Path, FAISS_METADATA_PATH: Path) -> None:
    documents = load_schema_from_sqlite(source_path)
    add_to_faiss_sqlite(documents, FAISS_INDEX_PATH, FAISS_METADATA_PATH)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Reset FAISS store.")
    parser.add_argument("--source_path", help="Path to SQLite DB root directory.")
    parser.add_argument("--split", choices=["DEV", "TEST", "dev", "test"])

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
                collection_name = EXPERIMENTS[experiment_key]["collections"][dataset][split]

                FAISS_INDEX_PATH = FAISS_DIR / f"{collection_name}.index"
                FAISS_METADATA_PATH = FAISS_DIR / f"{collection_name}_metadata.json"
                print(f"▶ Clearing FAISS store={dataset}, SPLIT={split}, EXPERIMENT={experiment_key}")
                clear_faiss_store(FAISS_INDEX_PATH, FAISS_METADATA_PATH)

    if not args.reset:
        import config
        from config import (
            get_splits_to_run,
            get_experiments_to_run,
            EXPERIMENTS,
        )
        for split in get_splits_to_run():
            for experiment_key in get_experiments_to_run():

                if experiment_key not in ("naive_rag"):
                    raise Exception("You should change the experiment key in .env to match Naive RAG experiment.")

                dataset = EXPERIMENTS[experiment_key]["dataset"]

                print(f"▶ Populating: DATASET={dataset}, SPLIT={split}, EXPERIMENT={experiment_key}")
                collection_name = EXPERIMENTS[experiment_key]["collections"][dataset][split]
                db_root_path = config.DB_ROOT_PATH
                FAISS_INDEX_PATH = FAISS_DIR / f"{collection_name}.index"
                FAISS_METADATA_PATH = FAISS_DIR / f"{collection_name}_metadata.json"
                populate_db(db_root_path, FAISS_INDEX_PATH, FAISS_METADATA_PATH)

                config.switch_split_and_reload()

                print(f"✔ Finished: SPLIT={split}, EXPERIMENT={experiment_key}\n")

        print("Done.")


if __name__ == "__main__":
    main()