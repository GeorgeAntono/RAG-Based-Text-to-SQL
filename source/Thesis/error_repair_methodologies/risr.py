# Retrieval-Informed SQL Repair (RISR)
from pathlib import Path
import csv
from typing import Optional
import time
import ast
from datetime import datetime
import json

from sort_directories import sort_files_and_dirs_by_date


from embedding_function.get_generic_embedding_function_milvus import get_embedding_function

from question_cache.question_caching import (
    build_or_update_question_embedding_cache,
    get_cached_embedding_or_build_with_rowid,
)

from vector_store.query_faiss import (
    load_faiss_store,
)

from document_loader.documentation_db_matching import preload_db_schemas

from error_repair.sql_extraction import disambiguate_db_with_aliases, disambiguate_db_with_aliasesv2, \
    detect_cross_db_mixing
from error_repair_methodologies.error_repair_prompts import scriptsmith_explanation_prompt,scriptsmith_fix_prompt, build_prompt
from error_repair_methodologies.error_repair_utils import extract_sql_from_response, get_existing_output_state

from pipelines.rag_utils import execution_match
from pipelines.docrag_utils import build_docrag_schema_strings, extract_schema_info, query_documentation_by_embedding

from model_call.query_model import call_model

from gold_errors.gold_errors_expanded import gold_err_idx_dev, gold_err_idx_test
from error_repair_methodologies.error_repair_utils import load_filtered_taxonomy

import config
from config import (
    EXPERIMENTS,
    OUTPUT_PATH,
    get_splits_to_run,
    get_experiments_to_run,
    switch_split_and_reload
)

def unique_keep_order(items):
    seen = set()
    out = []

    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)

    return out



def log_attempt(
    trace,
    stage,
    action,
    result=None,
    error="",
    feedback="",
    db=None,
    sql="",
    top_databases=None,
):
    trace.append({
        "stage": stage,
        "action": action,
        "result": result,
        "error": error,
        "feedback": feedback,
        "db": db,
        "sql": sql,
        "top_databases": top_databases,
    })

def clean_up_sql(sql: str) -> str:
    return extract_sql_from_response(sql)

def is_schema_error(error_message: str) -> bool:
    error_message = (error_message or "").lower()
    return "no such table" in error_message or "no such column" in error_message

def is_result_mismatch(error_message: str) -> bool:
    error_message = (error_message or "").lower()
    return "result mismatch" in error_message

def is_fixable_non_schema_error(error_message: str) -> bool:
    error_message = (error_message or "").lower()

    if not error_message:
        return False

    if is_schema_error(error_message):
        return False

    if is_result_mismatch(error_message):
        return False

    return True

def try_single_db_repair(
    question: str,
    current_sql: str,
    reference_sql: str,
    candidate_db: str,
    db_id: str,
    db_documents: dict,
    db_root_path: Path,
    last_call_time: Optional[float] = None,
    delay: int = 0,
):
    matched_schemas = extract_schema_info(
        db_documents=db_documents,
        top_databases=[candidate_db],
    )

    evidence, desc_str, fk_str = build_docrag_schema_strings(
        db_documents=db_documents,
        matched_schemas=matched_schemas,
    )

    repair_prompt = build_prompt(
            query=question,
            evidence=evidence,
            desc_str=desc_str,
            fk_str=fk_str
        )

    if last_call_time is not None:
        elapsed = time.time() - last_call_time
        if elapsed < delay:
            time.sleep(delay - elapsed)

    last_call_time = time.time()

    repaired_sql = call_model(repair_prompt)
    repaired_sql = clean_up_sql(repaired_sql)

    db_path = db_root_path / f"{db_id}/{db_id}.sqlite"

    result, error_message = execution_match(
        db_path=db_path,
        generated_sql=repaired_sql,
        gold_sql=reference_sql,
    )

    return {
        "fixed_sql": repaired_sql,
        "error": error_message,
        "result": result,
        "last_call_time": last_call_time,
        "candidate_db": candidate_db,
    }

def handle_cross_db_mixing(
    question: str,
    current_sql: str,
    reference_sql: str,
    db_id: str,
    db_documents: dict,
    db_root_path: Path,
    cross_db_info: dict,
    attempt_trace: list,
    max_attempts: int = 5,
    last_call_time: Optional[float] = None,
):
    mixed_dbs = list(cross_db_info.get("databases_used", []))

    if len(mixed_dbs) < 2:
        return None, set(), attempt_trace

    banned_dbs = set()
    last_failed_result = None

    for candidate_db in mixed_dbs:
        print(f"Trying cross-db candidate in isolation: {candidate_db}")

        repair_result = try_single_db_repair(
            question=question,
            current_sql=current_sql,
            reference_sql=reference_sql,
            candidate_db=candidate_db,
            db_id=db_id,
            db_documents=db_documents,
            db_root_path=db_root_path,
            last_call_time=last_call_time,
        )

        last_call_time = repair_result["last_call_time"]
        banned_dbs.add(candidate_db)
        last_failed_result = repair_result

        log_attempt(
            attempt_trace,
            stage="cross_db",
            action=f"try_single_db:{candidate_db}",
            result=repair_result["result"],
            error=repair_result["error"],
            db=candidate_db,
            sql=repair_result["fixed_sql"],
            top_databases=[candidate_db],
        )

        if repair_result["result"] == 1:
            return {
                "fixed_sql": repair_result["fixed_sql"],
                "error": "",
                "result": 1,
                "attempts": len(attempt_trace),
                "top_databases": [candidate_db],
                "last_call_time": last_call_time,
                "generic_fix_flag": False,
                "cross_db_fix_flag": True,
                "attempt_trace": attempt_trace,
            }, banned_dbs, attempt_trace

        if is_fixable_non_schema_error(repair_result["error"]):
            return {
                "fixed_sql": repair_result["fixed_sql"],
                "error": repair_result["error"],
                "result": repair_result["result"],
                "attempts": len(attempt_trace),
                "top_databases": [candidate_db],
                "last_call_time": last_call_time,
                "generic_fix_flag": False,
                "cross_db_fix_flag": True,
                "attempt_trace": attempt_trace,
            }, banned_dbs, attempt_trace

        if is_schema_error(repair_result["error"]):
            print(f"{candidate_db} failed with schema error. Trying next cross-db candidate.")
            continue

    if last_failed_result is not None:
        return {
            "fixed_sql": last_failed_result["fixed_sql"],
            "error": last_failed_result["error"],
            "result": last_failed_result["result"],
            "attempts": len(attempt_trace),
            "top_databases": mixed_dbs,
            "last_call_time": last_call_time,
            "generic_fix_flag": False,
            "cross_db_fix_flag": True,
            "attempt_trace": attempt_trace,
        }, banned_dbs, attempt_trace

    return None, banned_dbs, attempt_trace


def handle_sliding_window(
    question: str,
    reference_sql: str,
    generated_sql: str,
    db_documents: dict,
    db_root_path: Path,
    query_embedding,
    index,
    metadata,
    top_k_initial: int,
    predicted_db: str,
    db_id: str,
    attempt_trace: list,
    extra_banned_databases: Optional[set] = None,
    max_attempts: int = 5,
    last_call_time: Optional[float] = None
):
    """
    Handles retrieval errors by performing +x sliding window retrieval shifting
    until the database is correctly found and SQL is executable.
    """
    top_k = top_k_initial
    top_k += int(top_k_initial / 3)
    banned_databases = set()

    if predicted_db is not None:
        banned_databases.add(predicted_db)

    if extra_banned_databases:
        banned_databases.update(extra_banned_databases)

    last_fixed_sql = generated_sql
    attempt = 1
    last_error_message = ""
    delay = 0
    result = 0

    while attempt < max_attempts + 1:
        print(f"\n Attempt {attempt} (Top-K: {top_k})")

        retrieved_dbs = query_documentation_by_embedding(
            query_embedding=query_embedding,
            top_k=top_k,
            index=index,
            metadata=metadata,
        )

        # Remove banned databases
        retrieved_dbs = unique_keep_order([
            db for db in retrieved_dbs
            if db not in banned_databases
        ])

        if not retrieved_dbs:
            print(" No more databases to try.")
            break

        print(f" Retrieved databases after filtering: {retrieved_dbs}")

        #  Build evidence
        matched_schemas = extract_schema_info(db_documents, retrieved_dbs)

        evidence, desc_str, fk_str = build_docrag_schema_strings(
            db_documents=db_documents,
            matched_schemas=matched_schemas,
        )

        #  Attempt repair
        repair_prompt = build_prompt(
            query=question,
            evidence=evidence,
            desc_str=desc_str,
            fk_str=fk_str
        )
        if last_call_time is not None:
            elapsed = time.time() - last_call_time
            if elapsed < delay:
                time.sleep(delay - elapsed)
        last_call_time = time.time()
        fixed_sql = call_model(repair_prompt)
        fixed_sql = extract_sql_from_response(fixed_sql)

        print(f"Fixed SQL: {fixed_sql}")

        predicted_db = disambiguate_db_with_aliasesv2(
            sql=fixed_sql,
            db_documents=db_documents,
            retrieved_dbs=retrieved_dbs,  # current retrieval
            banned_dbs=banned_databases  # current banned
        )



        #Check if predicted database is banned or None
        if predicted_db is None or predicted_db in banned_databases:
            if predicted_db is None:
                print(f" No valid predicted database found (predicted_db=None). Forcing sliding window to continue.")
            else:
                print(f" Predicted DB '{predicted_db}' already banned. Forcing sliding window to continue.")

            # Edge case: if no retrieved databases left either, break immediately
            if not retrieved_dbs:
                print(" No retrieved databases left to try. Ending sliding window early.")
                break

            top_k += int(top_k_initial / 3)
            feedback = ""
            log_attempt(
                attempt_trace,
                stage="sliding_window",
                action=f"attempt_{attempt}_topk_{top_k}_invalid_prediction",
                result=0,
                error="predicted_db_none_or_banned",
                feedback=feedback,
                db=predicted_db,
                sql=fixed_sql,
                top_databases=retrieved_dbs,
            )
            attempt += 1
            continue

        # Otherwise proceed to try executing it
        banned_databases.add(predicted_db)

        db_path = db_root_path / f"{db_id}/{db_id}.sqlite"
        em_result, error_message = execution_match(
            db_path=db_path,
            generated_sql=fixed_sql,
            gold_sql=reference_sql
        )

        last_fixed_sql = fixed_sql
        last_error_message = error_message
        result = em_result
        # Early stop if no "no such table/column" error
        normalized_error = error_message.lower()
        feedback = ""
        log_attempt(
            attempt_trace,
            stage="sliding_window",
            action=f"attempt_{attempt}_topk_{top_k}",
            result=em_result,
            error=error_message,
            feedback=feedback,
            db=predicted_db,
            sql=fixed_sql,
            top_databases=retrieved_dbs,
        )

        if "no such table" not in normalized_error and "no such column" not in normalized_error:
            print(f"Repaired or different error detected: {error_message}")
            break

        print(f"Sliding needed. Error: {error_message}")

        # Slide window — fetch less similar
        top_k += int(top_k_initial / 3)


        attempt += 1

    print(f"Sliding window finished. Attempts: {attempt}.")
    return last_fixed_sql, last_error_message, result, last_call_time, attempt, attempt_trace


def run_risr_pipelinev3(
    idx: str ,
    question: str,
    initial_sql: str,
    reference_sql: str,
    embedding_fn,
    cache_path: str,
    index,
    metadata,
    db_id: str,
    db_documents: dict,
    db_root_path: Path,
    embedding_cache,
    top_databases: list,
    max_attempts: int = 5,
    last_call_time: Optional[float] = None
) -> dict:
    """
    Runs the full RISR repair pipeline on a single example.
    Sliding window handles all 5 tries internally.
    """
    attempt_trace = []

    matched_schemas = extract_schema_info(db_documents, top_databases)

    evidence, desc_str, fk_str = build_docrag_schema_strings(
        db_documents=db_documents,
        matched_schemas=matched_schemas,
    )
    db_path = db_root_path / f"{db_id}/{db_id}.sqlite"

    delay = 0
    generic_fix_flag = False
    initial_sql = clean_up_sql(initial_sql)
    current_sql = initial_sql

    print(f" Initial attempt: Executing SQL...")
    # 1. Try executing initial SQL
    result, error_message = execution_match(db_path, current_sql, reference_sql)
    initial_error_message = error_message
    feedback= ""
    log_attempt(
        attempt_trace,
        stage="initial_execution",
        action="execute_initial_sql",
        result=result,
        error=error_message,
        feedback=feedback,
        db=db_id,
        sql=current_sql,
        top_databases=unique_keep_order(top_databases),
    )

    if result == 1:
        print(" Success: SQL executed correctly!")
        final_top_databases = (
            attempt_trace[-1].get("top_databases", unique_keep_order(top_databases))
            if attempt_trace else unique_keep_order(top_databases)
        )
        return {
            "fixed_sql": current_sql,
            "error": "",
            "result": result,
            "attempts": len(attempt_trace),
            "top_databases": final_top_databases,
            "last_call_time": last_call_time,
            "generic_fix_flag": generic_fix_flag,
            "cross_db_fix_flag": False,
            "attempt_trace": attempt_trace,
        }

    print(f" Execution failed: {error_message}")

    if is_result_mismatch(error_message):
        print("Result mismatch detected, cannot apply repair.")
        final_top_databases = (
            attempt_trace[-1].get("top_databases", unique_keep_order(top_databases))
            if attempt_trace else unique_keep_order(top_databases)
        )
        return {
            "fixed_sql": current_sql,
            "error": error_message,
            "result": result,
            "attempts": len(attempt_trace),
            "top_databases": final_top_databases,
            "last_call_time": last_call_time,
            "generic_fix_flag": generic_fix_flag,
            "cross_db_fix_flag": False,
            "attempt_trace": attempt_trace,
        }

    cross_db_info = detect_cross_db_mixing(
        generated_sql=current_sql,
        db_documents=db_documents,
        retrieved_table_pairs=set(),
    )
    cross_db_banned_dbs = set()
    if cross_db_info["is_cross_db_mixing"]:
        print("Cross-db mixing detected. Trying isolated DB repair first.")

        cross_db_result, cross_db_banned_dbs, attempt_trace = handle_cross_db_mixing(
            question=question,
            current_sql=current_sql,
            reference_sql=reference_sql,
            db_id=db_id,
            db_documents=db_documents,
            db_root_path=db_root_path,
            cross_db_info=cross_db_info,
            attempt_trace=attempt_trace,
            max_attempts=max_attempts,
            last_call_time=last_call_time,
        )

        if cross_db_result is not None and cross_db_result["result"] == 1:
            return cross_db_result

        if cross_db_result is not None:
            current_sql = cross_db_result["fixed_sql"]
            error_message = cross_db_result["error"]
            last_call_time = cross_db_result["last_call_time"]
        else:
            print(f"Cross-db isolated repair failed. Banning DBs: {cross_db_banned_dbs}")


    #2. If NOT table/column missing, stop early
    if not ("no such table" in error_message.lower() or "no such column" in error_message.lower() or "result mismatch" in error_message.lower()) :
        print("Non-recoverable error detected, doing Scriptsmith correction to the original SQL.")
        feedback_prompt = scriptsmith_explanation_prompt(query=question,
            sql=current_sql,
            error=error_message,
            evidence=evidence,
            desc_str=desc_str,
            fk_str=fk_str
        )
        feedback = call_model(feedback_prompt)

        repair_prompt = scriptsmith_fix_prompt(query=question,
            feedback=feedback,
            generated_sql=current_sql,
            evidence=evidence,
            desc_str=desc_str,
            fk_str=fk_str)

        if last_call_time is not None:
            elapsed = time.time() - last_call_time
            if elapsed < delay:
                time.sleep(delay - elapsed)
        last_call_time = time.time()
        current_sql = call_model(repair_prompt)
        current_sql = clean_up_sql(current_sql)
        result, error_message = execution_match(db_path, current_sql, reference_sql)
        top_databases = unique_keep_order(top_databases)
        log_attempt(
            attempt_trace,
            stage="scriptsmith",
            action="initial_non_schema_error_repair",
            result=result,
            error=error_message,
            feedback=feedback,
            db=db_id,
            sql=current_sql,
            top_databases=top_databases,
        )
        if result == 1:
            print(" Success after generic self correction!")
            generic_fix_flag = True
        else:
            print(f" Execution failed: {error_message}")

        final_top_databases = (
            attempt_trace[-1].get("top_databases", unique_keep_order(top_databases))
            if attempt_trace else unique_keep_order(top_databases)
        )
        return {
            "fixed_sql": current_sql,
            "error": error_message,
            "result": result,
            "attempts": len(attempt_trace),
            "top_databases": final_top_databases,
            "last_call_time": last_call_time,
            "generic_fix_flag": generic_fix_flag,
            "cross_db_fix_flag": cross_db_info["is_cross_db_mixing"],
            "attempt_trace": attempt_trace,
        }

    # 3. If recoverable, classify DB
    print(" classifying database...")

    predicted_db = disambiguate_db_with_aliases(current_sql, db_documents)
    print(f" Detected database: {predicted_db}")

    query_embedding = get_cached_embedding_or_build_with_rowid(
        row_id=idx,
        question=question,
        embedding_cache=embedding_cache,
        embedding_fn=embedding_fn,
        cache_path=cache_path,
    )

    current_sql, error_message, result, last_call_time, attempts, attempt_trace = handle_sliding_window(
        question=question,
        reference_sql=reference_sql,
        generated_sql=current_sql,
        db_documents=db_documents,
        db_root_path=db_root_path,
        query_embedding=query_embedding,
        index=index,
        metadata=metadata,
        top_k_initial=len(top_databases),
        predicted_db=predicted_db,
        db_id=db_id,
        attempt_trace=attempt_trace,
        extra_banned_databases=cross_db_banned_dbs,
        max_attempts=max_attempts,
        last_call_time=last_call_time
    )

    if result == 1:
        print(" Success after sliding window!")
        final_top_databases = (
            attempt_trace[-1].get("top_databases", unique_keep_order(top_databases))
            if attempt_trace else unique_keep_order(top_databases)
        )
        return {
            "fixed_sql": current_sql,
            "error": "",
            "result": result,
            "attempts": len(attempt_trace),
            "last_call_time": last_call_time,
            "top_databases": final_top_databases,
            "generic_fix_flag": generic_fix_flag,
            "cross_db_fix_flag": cross_db_info["is_cross_db_mixing"],
            "attempt_trace": attempt_trace,
        }
    elif result == 0 and is_fixable_non_schema_error(error_message):
        print("Non-recoverable error detected, doing scriptsmith correction with predicted db.")
        predicted_db = disambiguate_db_with_aliases(current_sql, db_documents)
        matched_schemas = extract_schema_info(db_documents, top_databases=[predicted_db])
        evidence, desc_str, fk_str = build_docrag_schema_strings(
            db_documents=db_documents,
            matched_schemas=matched_schemas,
        )
        feedback_prompt = scriptsmith_explanation_prompt(query=question,
                                                         sql=current_sql,
                                                         error=error_message,
                                                         evidence=evidence,
                                                         desc_str=desc_str,
                                                         fk_str=fk_str
                                                         )
        feedback = call_model(feedback_prompt)

        repair_prompt = scriptsmith_fix_prompt(query=question,
                                               feedback=feedback,
                                               generated_sql=current_sql,
                                               evidence=evidence,
                                               desc_str=desc_str,
                                               fk_str=fk_str)
        if last_call_time is not None:
            elapsed = time.time() - last_call_time
            if elapsed < delay:
                time.sleep(delay - elapsed)
        last_call_time = time.time()
        current_sql = call_model(repair_prompt)
        current_sql = clean_up_sql(current_sql)
        result, error_message = execution_match(db_path, current_sql, reference_sql)
        attempts += 1
        log_attempt(
            attempt_trace,
            stage="scriptsmith",
            action="execute_last_attempt_fix_sql",
            result=result,
            error=error_message,
            feedback=feedback,
            db=db_id,
            sql=current_sql,
            top_databases=[predicted_db] if predicted_db is not None else []
        )
        if result == 1:
            print(" Success after Scriptsmith correction!")
            generic_fix_flag = True
        else:
            print(f" Execution failed: {error_message}")

    elif is_result_mismatch(error_message):
        print("Result mismatch after sliding, cannot apply further repair.")

    else:
        print("Still failed after sliding. Defaulting to Scriptsmith for Initial SQL.")
        feedback_prompt = scriptsmith_explanation_prompt(query=question,
                                                         sql=initial_sql,
                                                         error=initial_error_message,
                                                         evidence=evidence,
                                                         desc_str=desc_str,
                                                         fk_str=fk_str
                                                         )
        feedback = call_model(feedback_prompt)

        repair_prompt = scriptsmith_fix_prompt(query=question,
                                               feedback=feedback,
                                               generated_sql=initial_sql,
                                               evidence=evidence,
                                               desc_str=desc_str,
                                               fk_str=fk_str)
        if last_call_time is not None:
            elapsed = time.time() - last_call_time
            if elapsed < delay:
                time.sleep(delay - elapsed)
        last_call_time = time.time()
        current_sql = call_model(repair_prompt)
        current_sql = clean_up_sql(current_sql)
        result, error_message = execution_match(db_path, current_sql, reference_sql)
        attempts += 1
        log_attempt(
            attempt_trace,
            stage="scriptsmith",
            action="execute_failed_sliding_correction",
            result=result,
            feedback=feedback,
            error=error_message,
            db=db_id,
            sql=current_sql,
            top_databases=unique_keep_order(top_databases),
        )
        if result == 1:
            print(" Success after scriptsmith!")
            generic_fix_flag = True
        else:
            print(f" Execution failed: {error_message}")

    print(" Max attempts reached or non-recoverable error.")
    final_top_databases = (
        attempt_trace[-1].get("top_databases", unique_keep_order(top_databases))
        if attempt_trace else unique_keep_order(top_databases)
    )
    return {
        "fixed_sql": current_sql,
        "error": error_message,
        "result": result,
        "attempts": len(attempt_trace),
        "top_databases": final_top_databases,
        "last_call_time": last_call_time,
        "generic_fix_flag": generic_fix_flag,
        "cross_db_fix_flag": cross_db_info["is_cross_db_mixing"],
        "attempt_trace": attempt_trace,
    }


def run_pipeline(taxonomy_path, db_root_path, index, metadata, embedding_fn,cache_path, top_k, output_csv, gold_err_idx, retries):
    """
    Executes the full RISR pipeline:
    1. Load error taxonomy.
    2. Preload database schemas.
    3. For each question, run the RISR repair logic.
    4. Save the results.
    """

    taxonomy_data = load_filtered_taxonomy(taxonomy_path, gold_err_idx)

    # Open the CSV file for writing.
    processed_ids, last_idx = get_existing_output_state(output_csv)

    print(f"Resuming from last processed idx: {last_idx}")
    print(f"Already processed rows: {len(processed_ids)}")

    db_documents = preload_db_schemas()
    embedding_cache = build_or_update_question_embedding_cache(
        rows=taxonomy_data,
        embedding_fn=embedding_fn,
        cache_path=cache_path,
    )
    file_exists = output_csv.exists()
    file_not_empty = file_exists and output_csv.stat().st_size > 0
    mode = "a" if file_not_empty else "w"

    with open(output_csv, mode, newline="", encoding="utf-8") as csvfile:
        fieldnames = [
            "idx", "question", "db_id", "reference_sql",
            "initial_generated_sql", "error_before_fix",
            "repaired_generated_sql", "error_after_fix",
            "correct", "initial_top_databases", "top_databases", "attempts", "generic_fix_flag","cross_db_fix_flag","attempt_trace"
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        if not file_not_empty:
            writer.writeheader()
        last_call_time = None
        for example in taxonomy_data:
            idx = str(example["idx"])
            idx_count = int(example["idx"])
            if idx_count in processed_ids:
                print(f"Skipping already processed idx: {idx_count}")
                continue
            question = example["question"]
            reference_sql = example["reference_sql"]
            db_id = example["db_id"]
            generated_sql = example["generated_sql"]
            em_error = example["error"]
            top_databases_raw = example["top_databases"]

            if isinstance(top_databases_raw, str):
                try:
                    top_databases = ast.literal_eval(top_databases_raw)
                    assert isinstance(top_databases, list), "Top databases is not a list after parsing."
                except Exception as e:
                    raise ValueError(f"Failed to parse top_databases: {top_databases_raw}") from e
            else:
                top_databases = list(top_databases_raw)


            print(f"Processing query {idx}...")
            print(f"True Database: {db_id}")
            repair_result = run_risr_pipelinev3(
                idx=idx,
                question=question,
                initial_sql=generated_sql,
                reference_sql=reference_sql,
                embedding_fn=embedding_fn,
                cache_path=cache_path,
                index=index,
                metadata=metadata,
                db_id=db_id,
                db_documents=db_documents,
                db_root_path=Path(db_root_path),
                embedding_cache=embedding_cache,
                max_attempts=retries,
                top_databases=top_databases,
                last_call_time=last_call_time
            )

            writer.writerow({
                "idx": idx,
                "question": question,
                "db_id": db_id,
                "reference_sql": reference_sql,
                "initial_generated_sql": generated_sql,
                "error_before_fix": em_error,
                "repaired_generated_sql": repair_result["fixed_sql"],
                "error_after_fix": repair_result["error"],
                "correct": int(repair_result["result"]),
                "initial_top_databases": json.dumps(unique_keep_order(top_databases), ensure_ascii=False),
                "top_databases": json.dumps(repair_result["top_databases"], ensure_ascii=False),
                "attempts": repair_result["attempts"],
                "generic_fix_flag": repair_result["generic_fix_flag"],
                "cross_db_fix_flag": repair_result["cross_db_fix_flag"],
                "attempt_trace": json.dumps(repair_result["attempt_trace"], ensure_ascii=False)
            })
            if repair_result["last_call_time"] is not None:
                last_call_time = float(repair_result["last_call_time"])
            processed_ids.add(idx_count)

def run_error_repair_for_all(retries: int):
    for experiment_key in get_experiments_to_run():
        for split in get_splits_to_run():

            if experiment_key not in (
                "docrag",
                "docaug_desc",
                "docaug_entity",
                "docaug_context_entity",
                "ragfusion_entity",
            ):
                raise Exception(
                    "You should change the experiment key in .env to match DOCRAG experiments."
                )

            experiment_config = EXPERIMENTS[experiment_key]
            dataset = experiment_config["dataset"]
            top_k = experiment_config["topk"]
            collection_name = experiment_config["collections"][dataset][split]
            db_root_path = config.DB_ROOT_PATH

            if split=="DEV":
                gold_err_idx = gold_err_idx_dev
            elif split=="TEST":
                gold_err_idx = gold_err_idx_test

            input_dir = (
                Path(OUTPUT_PATH)
                / "docrag_csv"
                / dataset
                / split
                / experiment_key
            )

            sorted_results = sort_files_and_dirs_by_date(input_dir)
            if not sorted_results:
                print(f"No input files found for {dataset}/{split}/{experiment_key}")
                continue

            taxonomy_path = input_dir / sorted_results[0]

            output_dir = (
                    Path(OUTPUT_PATH)
                    / "error_repair"
                    / "risr"
                    / dataset
                    / split
                    / experiment_key
            )
            output_dir.mkdir(parents=True, exist_ok=True)

            sorted_repair_files = sort_files_and_dirs_by_date(output_dir)

            flag_new_file = True

            if sorted_repair_files and not flag_new_file:
                output_csv = output_dir / sorted_repair_files[0]
                print(f"Resuming repair file: {output_csv}")
            else:
                timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
                output_csv = output_dir / f"{timestamp}_results.csv"
                print(f"Creating new repair file: {output_csv}")

            print(f" Running RISR: DATASET={dataset}, SPLIT={split}, EXPERIMENT={experiment_key}")
            print(f"Input: {taxonomy_path}")
            print(f"DB root: {db_root_path}")
            print(f"Output: {output_csv}")

            embedding_fn = get_embedding_function()
            cache_dir = Path(OUTPUT_PATH) / "docrag_csv" / dataset / split / "taxonomy_pairs"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = cache_dir / f"question_embedding_cache_{dataset}_{split}.pkl"
            index, metadata = load_faiss_store(collection_name)


            run_pipeline(
                taxonomy_path=taxonomy_path,
                db_root_path=db_root_path,
                index=index,
                metadata=metadata,
                embedding_fn=embedding_fn,
                cache_path=cache_path,
                top_k=top_k,
                output_csv=output_csv,
                gold_err_idx=gold_err_idx,
                retries=retries,
            )

            print(f"Finished: SPLIT={split}, EXPERIMENT={experiment_key}")
            switch_split_and_reload()

if __name__ == "__main__":
    run_error_repair_for_all(retries=5)
