import json
import os
from pathlib import Path
from typing import Any, Dict, List

import faiss
import numpy as np
from dotenv import load_dotenv

from embedding_function.get_generic_embedding_function_milvus import get_embedding_function

load_dotenv()

DEV_SPIDER_DB_ROOT_PATH = os.getenv("DEV_SPIDER_DB_ROOT_PATH")
TEST_SPIDER_DB_ROOT_PATH = os.getenv("TEST_SPIDER_DB_ROOT_PATH")
SPLIT = os.getenv("SPLIT")

FAISS_DIR = Path(os.getenv("FAISS_DIR",))

def load_faiss_store(collection_name: str):
    collection_name = collection_name

    faiss_index_path = FAISS_DIR / f"{collection_name}.index"
    faiss_metadata_path = FAISS_DIR / f"{collection_name}_metadata.json"

    if not faiss_index_path.exists():
        raise FileNotFoundError(f"FAISS index not found: {faiss_index_path}")

    if not faiss_metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {faiss_metadata_path}")

    index = faiss.read_index(str(faiss_index_path))

    with open(faiss_metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return index, metadata

def search_faiss(query: str, top_k: int, collection_name: str ) -> List[Dict[str, Any]]:
    index, metadata = load_faiss_store(collection_name)

    embedding_fn = get_embedding_function("thenlper/gte-large")
    query_embedding = np.array(embedding_fn([query]), dtype=np.float32)

    scores, indices = index.search(query_embedding, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        record = metadata[idx]
        results.append({
            "score": float(score),
            "id": record["id"],
            "source": record["source"],
            "metadata": record["metadata"],
        })

    return results

def search_preloaded_faiss_by_embedding(
    query_embedding,
    top_k: int,
    index=None,
    metadata=None,
) -> List[Dict[str, Any]]:

    if index is None:
        raise Exception("Index must be provided.")
    if metadata is None:
        raise Exception("Metadata must be provided.")

    query_embedding = np.asarray(query_embedding, dtype=np.float32)

    if query_embedding.ndim == 1:
        query_embedding = query_embedding.reshape(1, -1)

    scores, indices = index.search(query_embedding, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        record = metadata[idx]

        results.append({
            "score": float(score),
            "id": record["id"],
            "source": record["source"],
            "metadata": record["metadata"],
        })

    return results