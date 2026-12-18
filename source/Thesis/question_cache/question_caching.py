import os
import pickle
import numpy as np
from pathlib import Path
def load_question_embedding_cache(cache_path):
    if not os.path.exists(cache_path):
        return {}

    with open(cache_path, "rb") as f:
        cache = pickle.load(f)

    return cache


def save_question_embedding_cache(cache, cache_path):
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    with open(cache_path, "wb") as f:
        pickle.dump(cache, f)


def build_or_update_question_embedding_cache(rows, embedding_fn, cache_path):
    """
    Build cache once, and only embed missing questions.
    Uses idx as the cache key.
    """
    cache = load_question_embedding_cache(cache_path)

    missing_ids = []
    missing_questions = []

    for row in rows:
        idx = str(row.get("idx", "")).strip()
        question = str(row.get("question", "")).strip()

        if not idx or not question:
            continue

        if idx not in cache:
            missing_ids.append(idx)
            missing_questions.append(question)

    if missing_questions:
        embeddings = embedding_fn(missing_questions)

        for idx, question, emb in zip(missing_ids, missing_questions, embeddings):
            cache[idx] = {
                "question": question,
                "embedding": np.asarray(emb, dtype=float)
            }

        save_question_embedding_cache(cache, cache_path)

    return cache

def build_question_embedding_cache_once(rows, embedding_fn, cache_path):
    """
    If cache exists, load it.
    Otherwise build it once and save it.
    """
    cache = load_question_embedding_cache(cache_path)
    if cache is not None:
        print(f"Loaded existing embedding cache from: {cache_path}")
        return cache

    print("No embedding cache found. Building it once now...")

    cache = {}
    questions = []
    ids = []

    for row in rows:
        idx = str(row.get("idx", "")).strip()
        question = str(row.get("question", "")).strip()

        if not idx or not question:
            continue

        ids.append(idx)
        questions.append(question)

    embeddings = embedding_fn(questions)

    for idx, question, emb in zip(ids, questions, embeddings):
        cache[idx] = {
            "question": question,
            "embedding": np.asarray(emb, dtype=float)
        }

    save_question_embedding_cache(cache, cache_path)
    print(f"Saved embedding cache to: {cache_path}")

    return cache

def get_cached_embedding_or_build(row, embedding_cache, embedding_fn, cache_path=None):
    row_id = str(row.get("idx", "")).strip()
    question = str(row.get("question", "")).strip()

    if row_id in embedding_cache:
        return embedding_cache[row_id]["embedding"]

    # fallback: build missing one on the fly
    emb = embedding_fn([question])[0]
    embedding_cache[row_id] = {
        "question": question,
        "embedding": emb
    }

    if cache_path is not None:
        save_question_embedding_cache(embedding_cache, cache_path)

    print(f"⚠️ Missing cache entry for idx={row_id}; computed and added on the fly.")
    return emb

def get_cached_embedding_or_build_with_rowid(row_id, question , embedding_cache, embedding_fn, cache_path=None):

    if row_id in embedding_cache:
        return embedding_cache[row_id]["embedding"]

    # fallback: build missing one on the fly
    emb = embedding_fn([question])[0]
    embedding_cache[row_id] = {
        "question": question,
        "embedding": emb
    }

    if cache_path is not None:
        save_question_embedding_cache(embedding_cache, cache_path)

    print(f"⚠️ Missing cache entry for idx={row_id}; computed and added on the fly.")
    return emb

def get_or_build_ragfusion_embedding(
    idx_counter: int,
    variant_id: int,
    variant: str,
    embedding_cache: dict,
    embedding_fn,
    cache_path,
):
    """
    Cache embeddings for RAG-Fusion variants.
    Uses idx + variant_id as cache key, so each rewrite gets its own embedding.
    """
    cache_key = f"{idx_counter}_rewrite_{variant_id}"

    if cache_key not in embedding_cache:
        embedding = embedding_fn([variant])[0]

        embedding_cache[cache_key] = {
            "question": variant,
            "embedding": embedding,
        }

        save_question_embedding_cache(embedding_cache, cache_path)

    return embedding_cache[cache_key]["embedding"]