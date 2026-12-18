from error_repair.sql_extraction import disambiguate_db_with_aliases, detect_cross_db_mixing, \
    disambiguate_db_with_aliasesv2
from pipelines.rag_utils import classify_sqlite_error
from sql_extraction.sql_utils import get_gold_table_pairs, get_retrieved_table_pairs, is_retrieval_success
import json
import ast

def classify_error_type(
    reference_sql: str,
    generated_sql: str,
    db_id: str,
    results,
    db_documents: dict,
    execution_error: str,
    execution_status: str = "",
):

    gold_table_pairs = get_gold_table_pairs(reference_sql, db_id)
    retrieved_table_pairs = get_retrieved_table_pairs(results)
    retrieval_success = is_retrieval_success(gold_table_pairs, retrieved_table_pairs)
    # retrieval success false



    evaluation_failed = execution_status in {"database_connection_error", "reference_execution_error"}
    if execution_error == "" or evaluation_failed:
        return {
            "retrieval_success": retrieval_success,
            "predicted_db": None if evaluation_failed else db_id,
            "error_bucket": execution_status if evaluation_failed else "No error",
            "retrieval_pairs": retrieved_table_pairs,
            "gold_pairs": gold_table_pairs,
        }

    cross_db_info = detect_cross_db_mixing(
        generated_sql=generated_sql,
        db_documents=db_documents,
        retrieved_table_pairs=retrieved_table_pairs,
    )

    if cross_db_info["is_cross_db_mixing"]:
        return {
            "retrieval_success": retrieval_success,
            "predicted_db": ",".join(cross_db_info["databases_used"]),
            "error_bucket": "cross_db_mixing_error",
            "retrieval_pairs": retrieved_table_pairs,
            "gold_pairs": gold_table_pairs,
            "cross_db_info": cross_db_info,
        }

    predicted_db = disambiguate_db_with_aliases(generated_sql, db_documents)

    if retrieval_success:
        if predicted_db is not None and predicted_db != db_id:
            return {
                "retrieval_success": True,
                "predicted_db": predicted_db,
                "error_bucket": "retrieval_generation_error",
                "retrieval_pairs": retrieved_table_pairs,
                "gold_pairs": gold_table_pairs,
            }
        else:
            return {
                "retrieval_success": True,
                "predicted_db": predicted_db,
                "error_bucket": classify_non_retrieval_error(execution_error, execution_status),
                "retrieval_pairs": retrieved_table_pairs,
                "gold_pairs":gold_table_pairs,
            }

    return {
        "retrieval_success": False,
        "predicted_db": predicted_db,
        "error_bucket": classify_retrieval_failure(
            gold_table_pairs=gold_table_pairs,
            retrieved_table_pairs=retrieved_table_pairs,
            db_id=db_id
        ),
        "retrieval_pairs": retrieved_table_pairs,
        "gold_pairs":gold_table_pairs,
    }

def classify_retrieval_failure(gold_table_pairs, retrieved_table_pairs, db_id):
    """
    First-pass retrieval failure classifier.
    """
    retrieved_gold_db_tables = {table for db, table in retrieved_table_pairs if db == db_id}
    gold_tables = {table for _, table in gold_table_pairs}

    if not retrieved_gold_db_tables:
        return "retrieval_error"

    if gold_tables & retrieved_gold_db_tables:
        return "retrieval_error"

    return "retrieval_error"

def classify_non_retrieval_error(error_message: str, execution_status: str = "") -> str:
    if execution_status == "result_mismatch":
        return "semantic_error"
    if execution_status:
        return execution_status

    # Older result CSVs carry only the diagnostic text.
    diagnostic = (error_message or "").strip().lower()
    if not diagnostic:
        return "unknown_non_retrieval_error"
    if diagnostic.startswith("result mismatch:"):
        return "semantic_error"
    if diagnostic.startswith("generated sql is not a select query"):
        return "invalid_sql_output"
    return classify_sqlite_error(diagnostic)

def get_retrieved_databases(results):
    retrieved_dbs = set()

    if isinstance(results, str):
        results = ast.literal_eval(results)

    if not isinstance(results, list):
        return retrieved_dbs

    for result in results:
        if isinstance(result, str):
            db = result.strip().lower()
            if db:
                retrieved_dbs.add(db)
            continue

        if not isinstance(result, dict):
            continue

        metadata = result.get("metadata", {})

        if isinstance(metadata, str):
            metadata = json.loads(metadata)

        db = (
            result.get("database_name")
            or result.get("db_name")
            or result.get("db_id")
            or metadata.get("database_name")
            or metadata.get("db_name")
            or metadata.get("db_id")
            or metadata.get("db")
            or metadata.get("Database Name")
        )

        if db:
            retrieved_dbs.add(str(db).strip().lower())

    return retrieved_dbs


def is_docrag_retrieval_success(db_id, results):
    retrieved_dbs = get_retrieved_databases(results)
    return str(db_id).strip().lower() in retrieved_dbs

def classify_error_type_docrag(
    reference_sql: str,
    generated_sql: str,
    db_id: str,
    results,
    db_documents: dict,
    execution_error: str
):
    retrieved_dbs = get_retrieved_databases(results)
    retrieval_success = str(db_id).strip().lower() in retrieved_dbs

    gold_table_pairs = get_gold_table_pairs(reference_sql, db_id)

    if execution_error == "":
        return {
            "retrieval_success": retrieval_success,
            "predicted_db": db_id,
            "error_bucket": "No error",
            "retrieval_pairs": retrieved_dbs,
            "gold_pairs": gold_table_pairs,
        }

    cross_db_info = detect_cross_db_mixing(
        generated_sql=generated_sql,
        db_documents=db_documents,
        retrieved_table_pairs=set(),  # not meaningful for DocRAG
    )



    #predicted_db = disambiguate_db_with_aliases(generated_sql, db_documents)
    predicted_db = disambiguate_db_with_aliasesv2(generated_sql,db_documents, list(retrieved_dbs))

    if not retrieval_success:
        return {
            "retrieval_success": False,
            "predicted_db": predicted_db,
            "error_bucket": "retrieval_error",
            "retrieval_pairs": retrieved_dbs,
            "gold_pairs": gold_table_pairs,
        }
    else:

        if cross_db_info["is_cross_db_mixing"]:
            return {
                "retrieval_success": retrieval_success,
                "predicted_db": ",".join(cross_db_info["databases_used"]),
                "error_bucket": "cross_db_mixing_error",
                "retrieval_pairs": retrieved_dbs,
                "gold_pairs": gold_table_pairs,
                "cross_db_info": cross_db_info,
            }

        if predicted_db is not None and predicted_db != db_id:
            return {
                "retrieval_success": True,
                "predicted_db": predicted_db,
                "error_bucket": "retrieval_generation_error",
                "retrieval_pairs": retrieved_dbs,
                "gold_pairs": gold_table_pairs,
            }

        return {
            "retrieval_success": True,
            "predicted_db": predicted_db,
            "error_bucket": classify_non_retrieval_error(execution_error),
            "retrieval_pairs": retrieved_dbs,
            "gold_pairs": gold_table_pairs,
        }

