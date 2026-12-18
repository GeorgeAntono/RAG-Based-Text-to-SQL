#!/usr/bin/env python
import csv
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
import os

from sort_directories import sort_files_and_dirs_by_date
from pipelines.rag_utils import execution_match
from config import EXPERIMENTS, get_splits_to_run, get_experiments_to_run, switch_split_and_reload

csv.field_size_limit(10**7)
load_dotenv()

DATASET = os.getenv("DATASET")
SPLIT = os.getenv("SPLIT")
OUTPUT_PATH = os.getenv("OUTPUT_PATH")

DEV_SPIDER_DB_ROOT_PATH = os.getenv("DEV_SPIDER_DB_ROOT_PATH")
TEST_SPIDER_DB_ROOT_PATH = os.getenv("TEST_SPIDER_DB_ROOT_PATH")

VALID_EXPERIMENTS = {
    "docrag",
    "docaug_desc",
    "docaug_entity",
    "docaug_context_entity",
    "ragfusion_entity"
}


def get_db_root_path(split):
    if split == "DEV":
        return DEV_SPIDER_DB_ROOT_PATH
    if split == "TEST":
        return TEST_SPIDER_DB_ROOT_PATH
    raise ValueError(f"Unknown split: {split}")


def get_most_recent_csv(input_dir: Path) -> Path | None:
    if not input_dir.exists():
        print(f"Input directory does not exist: {input_dir}")
        return None

    sorted_results = sort_files_and_dirs_by_date(input_dir)

    for item in sorted_results:
        candidate = input_dir / item
        if candidate.is_file() and candidate.suffix == ".csv":
            return candidate

    print(f"No CSV files found in: {input_dir}")
    return None



def rerun_execution_match(csv_path, db_root_path, output_path, changes_output_path):
    updated_rows = []
    changed_rows = []

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames

        change_fields = fieldnames + [
            "old_correct",
            "old_error",
            "new_correct",
            "new_error"
        ]

        for row in reader:
            db_id = row["db_id"]
            reference_sql = row["reference_sql"]
            generated_sql = row["generated_sql"]

            old_correct = row["correct"]
            old_error = row["error"]

            changed = False

            if old_error == "Generated SQL is not a SELECT query":
                db_path = Path(db_root_path) / db_id / f"{db_id}.sqlite"

                em_result, em_error = execution_match(
                    db_path=db_path,
                    generated_sql=generated_sql,
                    gold_sql=reference_sql
                )

                new_correct = str(int(em_result))
                new_error = em_error

                if (
                    new_correct != str(old_correct)
                    or new_error != old_error
                ):
                    changed = True

                    changed_row = row.copy()
                    changed_row["old_correct"] = old_correct
                    changed_row["old_error"] = old_error
                    changed_row["new_correct"] = new_correct
                    changed_row["new_error"] = new_error

                    changed_rows.append(changed_row)

                row["correct"] = new_correct
                row["error"] = new_error

            updated_rows.append(row)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(updated_rows)

    with open(changes_output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=change_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(changed_rows)

    print(f"Saved corrected CSV: {output_path}")
    print(f"Saved changes CSV: {changes_output_path}")
    print(f"Rows changed: {len(changed_rows)}")


if __name__ == "__main__":

    for experiment_key in get_experiments_to_run():
        for split in get_splits_to_run():
            dataset = EXPERIMENTS[experiment_key]["dataset"]
            if experiment_key not in VALID_EXPERIMENTS:
                raise Exception(
                    "You should change the experiment key in .env to match a DOCRAG experiment."
                )

            print(f"▶ Running: DATASET={dataset}, SPLIT={split}, EXPERIMENT={experiment_key}")
            output_path = Path(OUTPUT_PATH)

            input_dir = (
                    output_path
                    / "docrag_csv"
                    / dataset
                    / split
                    / experiment_key
            )

            input_csv = get_most_recent_csv(input_dir)

            db_root_path = get_db_root_path(split)

            timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
            csv_dir = Path(output_path / "docrag_csv" / f"{dataset}" / f"{split}" / f"{experiment_key}")
            output_csv = csv_dir / f"{timestamp}_results.csv"
            # output_path = csv_path.with_name(csv_path.stem + "_execution_rerun.csv")
            changes_dir = (
                    output_path
                    / "changes_docrag_csv"
                    / dataset
                    / split
                    / experiment_key
            )
            changes_dir.mkdir(parents=True, exist_ok=True)
            changes_output_path =  changes_dir / f"{timestamp}_results.csv"

            print(f"Input CSV: {input_csv}")
            print(f"DB root: {db_root_path}")

            rerun_execution_match(
                csv_path=input_csv,
                db_root_path=db_root_path,
                output_path=output_csv,
                changes_output_path= changes_output_path
            )

            print(f"Finished: SPLIT={split}, EXPERIMENT={experiment_key}\n")
            switch_split_and_reload()


    print("Done.")

