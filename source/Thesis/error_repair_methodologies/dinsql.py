from pathlib import Path
import csv
import time
from datetime import datetime

from gold_errors.gold_errors_expanded import gold_err_idx_dev,gold_err_idx_test
from error_repair_methodologies.error_repair_prompts import build_gentle_self_correction_prompt, build_generic_self_correction_prompt
csv.field_size_limit(10**7)
import config
from config import EXPERIMENTS, get_splits_to_run, get_experiments_to_run, switch_split_and_reload,OUTPUT_PATH
from error_repair_methodologies.error_repair_utils import load_filtered_taxonomy, \
    reconstruct_context_from_top_databases, get_existing_output_state, extract_sql_from_response
from pipelines.rag_utils import execution_match

from sort_directories import sort_files_and_dirs_by_date
from model_call.query_model import call_model

from document_loader.documentation_db_matching import preload_db_schemas


def run_pipeline(taxonomy_path, db_root_path,gold_err_idx , top_k, output_csv):
    """
    Runs the DIN-SQL style self-correction pipeline:

    1. Load the annotated SQL error taxonomy (excluding gold errors and result mismatches).
    2. Preload database schema documents for all available databases.
    3. For each SQL error example:
        - Retrieve the top-k most relevant databases based on the question (using documentation retrieval).
        - Extract associated schema and foreign key information as evidence.
        - Build a "gentle" DIN-SQL prompt aimed at minimally repairing the SQL based on schema understanding.
        - Build a "generic" DIN-SQL prompt aimed at performing a full correction of the SQL if needed.
        - Generate two repaired SQL versions (gentle fix and generic fix) using an LLM.
        - Execute both repaired SQLs against the correct database and compare results to the gold SQL for correctness.
    4. Log all predictions, execution results, and errors into a structured output CSV file.

    Args:
        taxonomy_path (str): Path to the annotated error taxonomy CSV file.
        db_root_path (str): Root directory containing all the databases (.sqlite).
        top_k (int): Number of top retrieved databases used to build retrieval evidence.
        output_csv (str or Path): Output path to save the repair results CSV.

    Notes:
        - Gentle prompts attempt small safe corrections when possible.
        - Generic prompts allow larger structural changes if the SQL is heavily incorrect.
        - Final correctness is judged purely based on execution match (not text similarity).
        - Prompts follow DIN-SQL guidelines: fix SQLs to match question intent while following database schema constraints.
    """

    taxonomy_data = load_filtered_taxonomy(taxonomy_path,gold_err_idx)
    db_documents = preload_db_schemas()

    # Open the CSV file for writing.
    processed_ids, last_idx = get_existing_output_state(output_csv)

    file_exists = output_csv.exists()
    file_not_empty = file_exists and output_csv.stat().st_size > 0
    mode = "a" if file_not_empty else "w"

    print(f"Resuming from last processed idx: {last_idx}")
    print(f"Already processed rows: {len(processed_ids)}")

    with open(output_csv, mode, newline="", encoding="utf-8") as csvfile:
        fieldnames = [
            "idx", "question", "db_id", "reference_sql",
            "initial_generated_sql", "error_before_fix",
            "gentle_fix", "gentle_error", "gentle_result",
            "generic_fix", "generic_error", "generic_result",
            "top_databases"
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        if not file_not_empty:
            writer.writeheader()

        delay = 0
        last_call_time = None
        for example in taxonomy_data:
            idx = int(example["idx"])

            if idx in processed_ids:
                print(f"Skipping already processed idx: {idx}")
                continue
            question = example["question"]
            reference_sql = example["reference_sql"]
            db_id = example["db_id"]
            generated_sql = example["generated_sql"]
            em_error = example["error"]
            is_correct = example["correct"]

            evidence, desc_str, fk_str, top_databases  = reconstruct_context_from_top_databases(example, db_documents)

            print(f"Processed: {question} | DB: {db_id} | Generated answer: {generated_sql} | Correct: {is_correct}")
            print("-" * 50)

            # Prompt 2: Gentle Repair
            if last_call_time is not None:
                elapsed = time.time() - last_call_time
                if elapsed < delay:
                    time.sleep(delay - elapsed)
            last_call_time = time.time()
            gentle_prompt = build_gentle_self_correction_prompt(question, generated_sql, evidence, desc_str, fk_str)
            gentle_fix = call_model(gentle_prompt)
            gentle_fix = extract_sql_from_response(gentle_fix)
            em_result_gentle, gentle_error = execution_match(
                db_path=Path(db_root_path) / f'{db_id}/{db_id}.sqlite',
                generated_sql=gentle_fix,
                gold_sql=reference_sql
            )
            print(f"[{idx}] Gentle SQL: {gentle_fix} | Correct: {em_result_gentle}")
            print("-" * 50)

            # Prompt 3: Generic Repair
            elapsed = time.time() - last_call_time
            if elapsed < delay:
                time.sleep(delay - elapsed)
            last_call_time = time.time()
            generic_prompt = build_generic_self_correction_prompt(question, generated_sql, evidence, desc_str, fk_str)
            generic_fix = call_model(generic_prompt)
            generic_fix = extract_sql_from_response(generic_fix)
            em_result_generic, generic_error = execution_match(
                db_path=Path(db_root_path) / f'{db_id}/{db_id}.sqlite',
                generated_sql=generic_fix,
                gold_sql=reference_sql
            )

            print(f"[{idx}] Generic SQL: {generic_fix} | Correct: {em_result_generic}")
            print("-" * 60)

            writer.writerow({
                "idx": idx,
                "question": question,
                "db_id": db_id,
                "reference_sql": reference_sql,
                "initial_generated_sql": generated_sql,
                "error_before_fix": em_error,
                "gentle_fix": gentle_fix,
                "gentle_error": gentle_error,
                "gentle_result": em_result_gentle,
                "generic_fix": generic_fix,
                "generic_error": generic_error,
                "generic_result": em_result_generic,
                "top_databases": top_databases
            })
            csvfile.flush()
            processed_ids.add(idx)


if __name__ == "__main__":
    print("Running FAISS DINSQL error repair experiments...\n")

    for experiment_key in get_experiments_to_run():
        for split in get_splits_to_run():

            if experiment_key not in (
                    "docrag", "docaug_desc", "docaug_entity", "docaug_context_entity","ragfusion_entity"
            ):
                raise Exception(
                    "You should change the experiment key in .env to match DOCRAG experiments."
                )

            if split=="DEV":
                gold_err_idx = gold_err_idx_dev
            elif split=="TEST":
                gold_err_idx = gold_err_idx_test


            experiment_config = EXPERIMENTS[experiment_key]
            dataset = experiment_config["dataset"]
            topk = experiment_config["topk"]

            print(f"▶ Running: DATASET={dataset}, SPLIT={split}, EXPERIMENT={experiment_key}")
            path = Path(OUTPUT_PATH)
            repair_dir = path / "error_repair" / "dinsql" / dataset / split / experiment_key
            repair_dir.mkdir(parents=True, exist_ok=True)

            sorted_repair_files = sort_files_and_dirs_by_date(repair_dir)

            if sorted_repair_files:
                output_csv = repair_dir / sorted_repair_files[0]
                print(f"Resuming repair file: {output_csv}")
            else:
                timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
                output_csv = repair_dir / f"{timestamp}_results.csv"
                print(f"Creating new repair file: {output_csv}")


            # access file
            most_recent_file = 0
            input_path = Path(path / "docrag_csv" / dataset / split / experiment_key)
            sorted_results = sort_files_and_dirs_by_date(input_path)
            if sorted_results:
                most_recent_item = Path(input_path) / sorted_results[most_recent_file]
                custom_csv_path = most_recent_item
                print(f"Most recent item: {most_recent_item}")

            run_pipeline(
                taxonomy_path=custom_csv_path,
                db_root_path=config.DB_ROOT_PATH,
                top_k=topk,
                gold_err_idx=gold_err_idx,
                output_csv=output_csv
            )

            switch_split_and_reload()

            print(f"✔ Finished: SPLIT={split}, EXPERIMENT={experiment_key}\n")

    print("Done.")





