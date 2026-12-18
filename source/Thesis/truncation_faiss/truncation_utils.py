from sql_extraction.sql_utils import get_gold_table_pairs
import numpy as np
import re
from error_classification.error_classification_faiss import classify_error_type
from vector_store.query_faiss import search_preloaded_faiss_by_embedding
import csv
import json
from pathlib import Path

# ============================================================
# RETRIEVAL DEPTH / SCHEMA COVERAGE DIAGNOSTICS
# ============================================================

def extract_prompt_pairs(prompt):
    if not prompt:
        return set()

    pattern = r"\[(Objective|Instruction|Query|Evidence|Database info|Foreign keys)\]"
    parts = re.split(pattern, str(prompt))

    sections = {}
    for i in range(1, len(parts), 2):
        sections[parts[i]] = parts[i + 1].strip() if i + 1 < len(parts) else ""

    db_info = sections.get("Database info", "")
    matches = re.findall(
        r"Database:\s*([^\r\n]+)\s*[\r\n]+Table:\s*([^\r\n]+)",
        db_info,
        flags=re.IGNORECASE
    )

    return {
        normalize_schema_pair((db, table))
        for db, table in matches
    }

def get_row_id(row):
    idx = str(row.get("idx", "")).strip()
    if idx == "":
        return None
    return idx

def normalize_schema_pair(pair):
    db, table = pair
    return (
        str(db).strip().lower(),
        str(table).strip().lower()
    )


def get_retrieved_pairs_by_rank(results, top_k_deep):
    ranked_pairs = []

    for rank, result in enumerate(results, start=1):
        metadata = result.get("metadata", {})

        if isinstance(metadata, str):
            metadata = json.loads(metadata)

        db_id = metadata.get("db") or metadata.get("db_id") or metadata.get("database_name")
        table = metadata.get("table") or metadata.get("table_name")
        score = result.get("score")

        if not db_id or not table:
            continue

        ranked_pairs.append({
            "rank": rank,
            "db": db_id,
            "table": table,
            "pair": normalize_schema_pair((db_id, table)),
            "score": score,
        })

    ranked_pairs = ranked_pairs[:top_k_deep]

    for new_rank, item in enumerate(ranked_pairs, start=1):
        item["rank"] = new_rank

    return ranked_pairs


def enrich_rows_with_gold_retrieval_error_and_truncation(
    rows,
    index,
    metadata,
    embedding_cache,
    db_documents,
    top_k,
    deep_k,
    truncation_threshold
):
    enriched_lookup = {}
    retrieval_cache = {}

    for row in rows:
        row_id = get_row_id(row)
        if row_id is None:
            continue

        enriched = dict(row)

        db_id = str(row.get("db_id", "")).strip()
        question = str(row.get("question", "")).strip()
        reference_sql = str(row.get("reference_sql", "")).strip()
        generated_sql = str(row.get("generated_sql", "")).strip()
        execution_error = str(row.get("error", "")).strip()
        execution_status = str(row.get("execution_status") or "").strip()

        gold_pairs = set(get_gold_table_pairs(reference_sql, db_id))

        prompt_pairs = extract_prompt_pairs(row.get("prompt", ""))

        prompt_missing_gold = gold_pairs - prompt_pairs
        prompt_gold_overlap = gold_pairs & prompt_pairs

        prompt_schema_covered = bool(gold_pairs) and gold_pairs <= prompt_pairs
        prompt_schema_partial = bool(prompt_gold_overlap) and not prompt_schema_covered
        prompt_schema_missing = bool(gold_pairs) and not prompt_gold_overlap

        enriched["prompt_table_pairs"] = sorted(prompt_pairs)
        enriched["prompt_missing_gold_pairs"] = sorted(prompt_missing_gold)
        enriched["prompt_gold_overlap_pairs"] = sorted(prompt_gold_overlap)
        enriched["prompt_schema_covered"] = prompt_schema_covered
        enriched["prompt_schema_partial"] = prompt_schema_partial
        enriched["prompt_schema_missing"] = prompt_schema_missing

        enriched["gold_table_pairs"] = sorted(gold_pairs)

        if not question:
            results_top5 = []
            results_deep = []
            retrieved_top5 = set()
            retrieved_deep = set()
            ranked_deep = []
        else:
            if row_id not in embedding_cache:
                raise KeyError(f"Missing cached embedding for row idx={row_id}")

            query_embedding = embedding_cache[row_id]["embedding"]

            if question in retrieval_cache:
                results_top5, results_deep, ranked_deep = retrieval_cache[question]
            else:
                results_top5 = search_preloaded_faiss_by_embedding(
                    query_embedding=query_embedding,
                    top_k=top_k,
                    index=index,
                    metadata=metadata,
                )

                results_deep = search_preloaded_faiss_by_embedding(
                    query_embedding=query_embedding,
                    top_k=deep_k,
                    index=index,
                    metadata=metadata,
                )

                ranked_deep = get_retrieved_pairs_by_rank(results_deep, deep_k)

                retrieval_cache[question] = (
                    results_top5,
                    results_deep,
                    ranked_deep
                )

            ranked_top5 = get_retrieved_pairs_by_rank(results_top5, top_k)

            retrieved_top5_ranked = ranked_top5

            retrieved_deep_ranked = [
                item
                for item in ranked_deep
                if item["rank"] <= deep_k
            ]

            retrieved_top5_pairs = {
                item["pair"]
                for item in retrieved_top5_ranked
            }

            retrieved_deep_pairs = {
                item["pair"]
                for item in retrieved_deep_ranked
            }

            enriched["retrieval_pairs"] = [
                item["pair"]
                for item in retrieved_top5_ranked
            ]

            enriched["retrieved_top5"] = retrieved_top5_ranked
            enriched["retrieved_topN"] = retrieved_deep_ranked

            retrieved_threshold_ranked = [
                item
                for item in ranked_deep
                if item["rank"] <= truncation_threshold
            ]

            retrieved_threshold_pairs = {
                item["pair"]
                for item in retrieved_threshold_ranked
            }

            gold_missing_top5 = gold_pairs - retrieved_top5_pairs
            gold_missing_topN = gold_pairs - retrieved_deep_pairs

            gold_found_within_threshold = gold_missing_top5 & retrieved_threshold_pairs
            gold_missing_threshold = gold_pairs - retrieved_threshold_pairs


        gold_ranks = {}
        for pair in gold_pairs:
            rank = None
            for item in ranked_deep:
                if item["pair"] == pair:
                    rank = item["rank"]
                    break
            gold_ranks[pair] = rank

        enriched["gold_ranks"] = {
            str(pair): rank
            for pair, rank in gold_ranks.items()
        }

        if not gold_missing_top5:
            schema_coverage_label = "schema_covered_top5"

        elif gold_found_within_threshold:
            schema_coverage_label = "ranking_truncation_error"

        elif gold_missing_threshold:
            schema_coverage_label = "semantic_grounding_error"

        else:
            schema_coverage_label = "schema_missing_unknown"

        enriched["schema_coverage_label"] = schema_coverage_label

        for k in [5, 10, 20, 50]:
            retrieved_k = {
                item["pair"]
                for item in ranked_deep
                if item["rank"] <= k
            }

            if gold_pairs:
                enriched[f"recall_at_{k}"] = len(gold_pairs & retrieved_k) / len(gold_pairs)
            else:
                enriched[f"recall_at_{k}"] = 0.0

        valid_ranks = [rank for rank in gold_ranks.values() if rank is not None]

        if valid_ranks:
            enriched["mrr"] = 1.0 / min(valid_ranks)
            enriched["mean_gold_rank"] = float(np.mean(valid_ranks))
            enriched["median_gold_rank"] = float(np.median(valid_ranks))
        else:
            enriched["mrr"] = 0.0
            enriched["mean_gold_rank"] = None
            enriched["median_gold_rank"] = None


        error_info = classify_error_type(
            reference_sql=reference_sql,
            generated_sql=generated_sql,
            db_id=db_id,
            results=results_top5,
            db_documents=db_documents,
            execution_error=execution_error,
            execution_status=execution_status,
        )
        enriched["error"] = execution_error
        enriched["execution_status"] = execution_status
        enriched["retrieval_success"] = error_info["retrieval_success"]
        enriched["predicted_db"] = error_info["predicted_db"]
        enriched["error_bucket"] = error_info["error_bucket"]
        enriched["classified_gold_pairs"] = error_info["gold_pairs"]
        enriched["classified_retrieval_pairs"] = error_info["retrieval_pairs"]
        enriched["truncation_threshold"] = truncation_threshold
        enriched["gold_found_within_threshold"] = gold_found_within_threshold
        enriched["gold_missing_threshold"] = gold_missing_threshold
        enriched_lookup[row_id] = enriched

    return enriched_lookup

def make_json_safe(obj):
    if isinstance(obj, dict):
        return {k: make_json_safe(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [make_json_safe(x) for x in obj]
    elif isinstance(obj, tuple):
        return list(obj)
    elif isinstance(obj, set):
        return sorted(list(obj))
    else:
        return obj

def save_retrieval_diagnostics(records, output_path):
    output_path = Path(output_path)

    fieldnames = [
        "idx",
        "db_id",
        "question",
        "reference_sql",
        "generated_sql",
        "error",
        "execution_status",
        "gold_table_pairs",
        "retrieved_top5",
        "retrieved_topN",

        "gold_found_within_threshold",
        "gold_missing_threshold",

        "gold_ranks",
        "schema_coverage_label",

        "recall_at_5",
        "recall_at_10",
        "recall_at_20",
        "recall_at_50",
        "mrr",
        "mean_gold_rank",
        "median_gold_rank",

        "retrieval_success",
        "predicted_db",
        "error_bucket",
        "classified_gold_pairs",
        "classified_retrieval_pairs",
        "prompt"
    ]

    if isinstance(records, dict):
        records_iter = records.values()
    else:
        records_iter = records

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()

        for record in records_iter:
            out = record.copy()

            for key in [
                "gold_table_pairs",
                "retrieved_top5",
                "retrieved_topN",
                "gold_ranks",
                "classified_gold_pairs",
                "classified_retrieval_pairs",
            ]:
                if isinstance(out.get(key), set):
                    out[key] = json.dumps(sorted(out[key]), ensure_ascii=False)
                else:
                    out[key] = json.dumps(out.get(key, []), ensure_ascii=False)

            NUMERIC_FIELDS = [
                "recall_at_5",
                "recall_at_10",
                "recall_at_20",
                "recall_at_50",
                "mean_gold_rank",
                "median_gold_rank",
            ]

            for field in NUMERIC_FIELDS:
                if out.get(field) is not None:
                    out[field] = round(float(out[field]), 2)

            writer.writerow(out)
