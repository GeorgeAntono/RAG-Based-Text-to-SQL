from truncation_faiss.truncation_utils import get_row_id
from error_classification.error_classification_faiss import classify_error_type_docrag
from truncation_documentation.truncation_utils import normalize_db_id
from vector_store.query_faiss import search_preloaded_faiss_by_embedding
from pipelines.docrag_utils import rrf_fusion_dict, rrf_fusion
import csv
csv.field_size_limit(10**7)
import json
from pathlib import Path
import ast
import pandas as pd

def parse_top_databases(value):
    if value is None:
        return []

    if isinstance(value, list):
        return [normalize_db_id(x) for x in value]

    value = str(value).strip()

    if not value:
        return []

    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        import ast
        parsed = ast.literal_eval(value)

    return [normalize_db_id(x) for x in parsed]


def ranked_db_ids(ranked_items):
    return [
        normalize_db_id(item.get("db_id") or item.get("normalized_db_id"))
        for item in ranked_items
    ]




def same_order_exact(expected_dbs, retrieved_dbs):
    return expected_dbs == retrieved_dbs[:len(expected_dbs)]

def parse_list_cell(value):
    if isinstance(value, list):
        return value

    if value is None or pd.isna(value):
        return []

    if not isinstance(value, str):
        return []

    value = value.strip()

    if value == "":
        return []

    try:
        return json.loads(value)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(value)
        except Exception:
            return []

def enrich_rows_with_ragfusion_docrag_retrieval_diagnostics(
    rows,
    index,
    metadata,
    embedding_cache,
    db_documents,
    deep_k,
    truncation_threshold=None,
):
    """
    RAG-Fusion DocRAG diagnostics.

    Uses one retrieval depth:
    - retrieve deep_k per query variant
    - apply RRF
    - store full fused ranking as retrieved_topN
    - keep the original prompt databases as retrieved_topk for coverage

    This keeps the output aligned with normal DOCRAG diagnostics.
    """

    if truncation_threshold is None:
        truncation_threshold = deep_k

    enriched_lookup = {}

    for row in rows:
        row_id = get_row_id(row)

        if row_id is None:
            continue

        row_id = str(row_id).strip()

        if row_id not in embedding_cache:
            print(f"Skipping idx={row_id}: no RAG-Fusion variants found.")
            continue

        enriched = dict(row)

        db_id = str(row.get("db_id", "")).strip()
        normalized_gold_db = normalize_db_id(db_id)

        reference_sql = str(row.get("reference_sql", "")).strip()
        generated_sql = str(row.get("generated_sql", "")).strip()
        execution_error = str(row.get("error", "")).strip()
        top_databases = parse_list_cell(row.get("top_databases", []))
        enriched["gold_db_id"] = db_id

        top_k = len(top_databases)

        retrieved_topk_ranked = [
            {
                "rank": rank,
                "db_id": db_name,
                "normalized_db_id": normalize_db_id(db_name),
                "is_gold": normalize_db_id(db_name) == normalized_gold_db,
            }
            for rank, db_name in enumerate(top_databases, start=1)
        ]

        variants = embedding_cache[row_id]

        retrieval_lists = []

        for variant in variants:
            retrieved = search_preloaded_faiss_by_embedding(
                query_embedding=variant["embedding"],
                top_k=deep_k,
                index=index,
                metadata=metadata,
            )
            retrieval_lists.append(retrieved)

        fused_ranking = rrf_fusion_dict(retrieval_lists)

        ranked_topN = [
            {
                "rank": rank,
                "db_id": db_name,
                "normalized_db_id": normalize_db_id(db_name),
                "is_gold": normalize_db_id(db_name) == normalized_gold_db,
            }
            for rank, db_name in enumerate(fused_ranking, start=1)
        ]

        retrieved_topk_ranked = [
            item
            for item in retrieved_topk_ranked
            if item["rank"] <= top_k
        ]

        retrieved_topN_dbs = {
            item["normalized_db_id"]
            for item in ranked_topN
        }

        retrieved_topk_dbs = {
            item["normalized_db_id"]
            for item in retrieved_topk_ranked
        }

        enriched["retrieved_topk"] = retrieved_topk_ranked
        enriched["retrieved_topN"] = ranked_topN

        gold_db_rank = None

        # RRF over the deeper candidate lists can also reorder the prompt hits.
        for item in ranked_topN:
            if item["normalized_db_id"] == normalized_gold_db:
                gold_db_rank = item["rank"]
                break

        enriched["gold_db_rank"] = gold_db_rank

        gold_in_topk = normalized_gold_db in retrieved_topk_dbs
        gold_in_topN = normalized_gold_db in retrieved_topN_dbs

        enriched["gold_db_in_topk"] = gold_in_topk
        enriched["gold_db_in_topN"] = gold_in_topN
        enriched["gold_db_found_within_threshold"] = (
            gold_db_rank is not None
            and gold_db_rank <= truncation_threshold
        )

        if gold_in_topk:
            db_coverage_label = "db_covered_topk"
        else:
            db_coverage_label = "db_semantic_grounding_error"

        enriched["db_coverage_label"] = db_coverage_label

        for k in [1, 3, 5, 10]:
            retrieved_k = {
                item["normalized_db_id"]
                for item in ranked_topN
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

        results_topk = [
            {
                "database_name": db_name,
                "db_id": db_name,
                "metadata": {
                    "database_name": db_name,
                    "db": db_name,
                },
                "score": None,
            }
            for db_name in top_databases
        ]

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


def save_ragfusion_retrieval_diagnostics(records, output_path):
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
                value = out.get(key, [])

                if isinstance(value, str):
                    # Already serialized; do not json.dumps again
                    out[key] = value
                elif isinstance(value, set):
                    out[key] = json.dumps(sorted(value), ensure_ascii=False)
                else:
                    out[key] = json.dumps(value, ensure_ascii=False)

            numeric_fields = [
                "db_recall_at_1",
                "db_recall_at_3",
                "db_recall_at_5",
                "db_recall_at_10",

                "mean_gold_db_rank",
                "median_gold_db_rank",

                "gold_db_rank",
                "deep_gold_db_rank",
            ]

            for field in numeric_fields:
                if out.get(field) is not None:
                    out[field] = round(float(out[field]), 4)

            writer.writerow(out)
