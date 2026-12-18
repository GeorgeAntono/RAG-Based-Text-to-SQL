from truncation_faiss.truncation_utils import get_row_id
from error_classification.error_classification_faiss import classify_error_type_docrag
from vector_store.query_faiss import search_preloaded_faiss_by_embedding
import csv
import json
from pathlib import Path


# ============================================================
# DOCUMENTATION RAG / DATABASE-LEVEL RETRIEVAL DIAGNOSTICS
# ============================================================

def normalize_db_id(db_id):
    return str(db_id).strip().lower()


def get_retrieved_databases_by_rank(results, deep_k):
    ranked_dbs = []

    for rank, result in enumerate(results, start=1):
        metadata = result.get("metadata", {})

        if isinstance(metadata, str):
            metadata = json.loads(metadata)

        db_id = (
            result.get("db_id")
            or metadata.get("db")
        )

        score = (
            result.get("score")
            or result.get("similarity")
            or result.get("distance")
        )

        if not db_id:
            continue

        ranked_dbs.append({
            "rank": rank,
            "db_id": db_id,
            "normalized_db_id": normalize_db_id(db_id),
            "score": score,
        })

    ranked_dbs = sorted(
        ranked_dbs,
        key=lambda x: x["score"] if x["score"] is not None else float("-inf"),
        reverse=True,
    )[:deep_k]

    for new_rank, item in enumerate(ranked_dbs, start=1):
        item["rank"] = new_rank

    return ranked_dbs


def enrich_rows_with_docrag_retrieval_diagnostics(
    rows,
    index,
    metadata,
    embedding_cache,
    db_documents,
    top_k,
    deep_k,
    truncation_threshold=None,
):
    """
    Documentation-RAG diagnostics.

    Since DocRAG retrieves whole databases, table-level coverage is not meaningful.
    Instead, this checks whether the gold database was retrieved and at which rank.

    Labels:
    - db_covered_topk:
        Gold DB is within the actual prompt retrieval depth.
    - db_ranking_truncation_error:
        Gold DB is not in top_k but appears within truncation_threshold.
    - db_semantic_grounding_error:
        Gold DB is not found within truncation_threshold.
    - db_missing_unknown:
        Fallback label for unexpected cases.
    """

    if truncation_threshold is None:
        truncation_threshold = deep_k

    enriched_lookup = {}
    retrieval_cache = {}

    for row in rows:
        row_id = get_row_id(row)

        if row_id is None:
            continue

        enriched = dict(row)

        db_id = str(row.get("db_id", "")).strip()
        normalized_gold_db = normalize_db_id(db_id)

        question = str(row.get("question", "")).strip()
        reference_sql = str(row.get("reference_sql", "")).strip()
        generated_sql = str(row.get("generated_sql", "")).strip()
        execution_error = str(row.get("error", "")).strip()

        enriched["gold_db_id"] = db_id

        if not question:
            results_topk = []
            results_deep = []
            ranked_deep = []
        else:
            if row_id not in embedding_cache:
                raise KeyError(f"Missing cached embedding for row idx={row_id}")

            query_embedding = embedding_cache[row_id]["embedding"]

            if question in retrieval_cache:
                results_topk, results_deep, ranked_deep = retrieval_cache[question]
            else:
                results_topk = search_preloaded_faiss_by_embedding(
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

                ranked_deep = get_retrieved_databases_by_rank(
                    results=results_deep,
                    deep_k=deep_k,
                )

                retrieval_cache[question] = (
                    results_topk,
                    results_deep,
                    ranked_deep,
                )

        retrieved_topk_ranked = [
            item for item in ranked_deep
            if item["rank"] <= top_k
        ]

        retrieved_deep_ranked = [
            item for item in ranked_deep
            if item["rank"] <= deep_k
        ]

        retrieved_threshold_ranked = [
            item for item in ranked_deep
            if item["rank"] <= truncation_threshold
        ]

        retrieved_topk_dbs = {
            item["normalized_db_id"]
            for item in retrieved_topk_ranked
        }

        retrieved_deep_dbs = {
            item["normalized_db_id"]
            for item in retrieved_deep_ranked
        }

        retrieved_threshold_dbs = {
            item["normalized_db_id"]
            for item in retrieved_threshold_ranked
        }

        enriched["retrieved_topk"] = retrieved_topk_ranked
        enriched["retrieved_topN"] = retrieved_deep_ranked

        gold_db_rank = None

        for item in ranked_deep:
            if item["normalized_db_id"] == normalized_gold_db:
                gold_db_rank = item["rank"]
                break

        enriched["gold_db_rank"] = gold_db_rank

        gold_in_topk = normalized_gold_db in retrieved_topk_dbs
        gold_in_deep = normalized_gold_db in retrieved_deep_dbs
        gold_in_threshold = normalized_gold_db in retrieved_threshold_dbs

        enriched["gold_db_in_topk"] = gold_in_topk
        enriched["gold_db_in_topN"] = gold_in_deep
        enriched["gold_db_found_within_threshold"] = gold_in_threshold

        if gold_in_topk:
            db_coverage_label = "db_covered_topk"

        elif gold_in_threshold:
            db_coverage_label = "db_ranking_truncation_error"

        elif not gold_in_threshold:
            db_coverage_label = "db_semantic_grounding_error"

        else:
            db_coverage_label = "db_missing_unknown"

        enriched["db_coverage_label"] = db_coverage_label

        for k in [1, 3, 5, 10, 20, 50]:
            retrieved_k = {
                item["normalized_db_id"]
                for item in ranked_deep
                if item["rank"] <= k
            }

            enriched[f"db_recall_at_{k}"] = (
                1.0 if normalized_gold_db in retrieved_k else 0.0
            )

        if gold_db_rank is not None:
            enriched["db_mrr"] = 1.0 / gold_db_rank
            enriched["mean_gold_db_rank"] = float(gold_db_rank)
            enriched["median_gold_db_rank"] = float(gold_db_rank)
        else:
            enriched["db_mrr"] = 0.0
            enriched["mean_gold_db_rank"] = None
            enriched["median_gold_db_rank"] = None

        error_info = classify_error_type_docrag(
            reference_sql=reference_sql,
            generated_sql=generated_sql,
            db_id=db_id,
            results=results_topk,
            db_documents=db_documents,
            execution_error=execution_error,
        )
        enriched["error"] = execution_error
        enriched["retrieval_success"] = error_info["retrieval_success"]
        enriched["predicted_db"] = error_info["predicted_db"]
        enriched["error_bucket"] = error_info["error_bucket"]
        enriched["classified_gold_pairs"] = error_info.get("gold_pairs")
        enriched["classified_retrieval_pairs"] = error_info.get("retrieval_pairs")

        enriched["top_k"] = top_k
        enriched["deep_k"] = deep_k
        enriched["truncation_threshold"] = truncation_threshold

        enriched_lookup[row_id] = enriched

    return enriched_lookup


def save_docrag_retrieval_diagnostics(records, output_path):
    output_path = Path(output_path)

    fieldnames = [
        "idx",
        "db_id",
        "question",
        "reference_sql",
        "generated_sql",
        "error",
        "gold_db_id",
        "retrieved_topk",
        "retrieved_topN",

        "gold_db_rank",
        "gold_db_in_topk",
        "gold_db_in_topN",
        "gold_db_found_within_threshold",

        "db_coverage_label",

        "db_recall_at_1",
        "db_recall_at_3",
        "db_recall_at_5",
        "db_recall_at_10",

        "db_mrr",
        "mean_gold_db_rank",
        "median_gold_db_rank",

        "retrieval_success",
        "predicted_db",
        "error_bucket",
        "classified_gold_pairs",
        "classified_retrieval_pairs",

        "top_k",
        "deep_k",
        "truncation_threshold",

        "prompt",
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
                "retrieved_topk",
                "retrieved_topN",
                "classified_gold_pairs",
                "classified_retrieval_pairs",
            ]:
                if isinstance(out.get(key), set):
                    out[key] = json.dumps(sorted(out[key]), ensure_ascii=False)
                else:
                    out[key] = json.dumps(out.get(key, []), ensure_ascii=False)

            numeric_fields = [
                "db_recall_at_1",
                "db_recall_at_3",
                "db_recall_at_5",
                "db_recall_at_10",
                "mean_gold_db_rank",
                "median_gold_db_rank",
            ]

            for field in numeric_fields:
                if out.get(field) is not None:
                    out[field] = round(float(out[field]), 4)

            writer.writerow(out)
