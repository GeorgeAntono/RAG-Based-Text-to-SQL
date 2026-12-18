#!/usr/bin/env python
import csv
import os
from pathlib import Path
from collections import defaultdict
from dotenv import load_dotenv

import config
from analysis.disambiguation.disambiguation_measurement import suppress_stdout
from config import EXPERIMENTS, get_splits_to_run, get_experiments_to_run, switch_split_and_reload
from document_loader.documentation_db_matching import preload_db_schemas
from error_repair.sql_extraction import disambiguate_db_with_aliasesv2, disambiguate_db_with_aliases
from sort_directories import sort_files_and_dirs_by_date

csv.field_size_limit(10**7)

os.environ["HF_HUB_OFFLINE"] = "1"
load_dotenv()

OUTPUT_PATH = os.getenv("OUTPUT_PATH")


def is_h_error(row):
    """
    Returns True when the row should be excluded from the disambiguation benchmark.

    The benchmark excludes H-errors / retrieval-related cases because the target
    database is not reliably annotatable without manual review.
    """

    h_error_values = {
        "retrieval_error",
        "database_retrieval_error",
        "retrieval_generation_error",
        "H1",
        "H2",
        "H3",
        "H4",
        "H5",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
    }

    possible_columns = [
        "error_bucket",
        "error_type",
        "error_label",
        "final_error_type",
        "taxonomy_label",
        "manual_error_type",
    ]

    for col in possible_columns:
        value = row.get(col, "")
        if value is None:
            continue

        value = str(value).strip()

        if value in h_error_values:
            return True

        # Handles values such as "H3: wrong database retrieval"
        if value.upper().startswith(("H1", "H2", "H3", "H4", "H5")):
            return True

    return False


def disambiguation_on_generated_file(input_csv: Path, split: str, experiment_key: str, flag: str, db_documents):
    correct = 0
    total = 0

    none_predictions = []
    wrong_predictions = []
    excluded_h_errors = []

    print(f"\nStarting disambiguation test on: {input_csv}\n")

    with open(input_csv, newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)

        for row in reader:
            idx = row.get("idx", "").strip()
            sql = row.get("generated_sql", "").strip()
            db_id = row.get("db_id", "").strip().lower()

            if is_h_error(row):
                excluded_h_errors.append({
                    "idx": idx,
                    "split": split,
                    "experiment": experiment_key,
                    "flag": flag,
                    "sql": sql,
                    "input_csv": str(input_csv),
                    "error_bucket": row.get("error_bucket", ""),
                    "error_type": row.get("error_type", ""),
                })
                continue

            with suppress_stdout():
                if flag == "plain":
                    predicted_db = disambiguate_db_with_aliases(
                        sql,
                        db_documents,
                    )
                elif flag == "v2":
                    predicted_db = disambiguate_db_with_aliasesv2(
                        sql,
                        db_documents,
                    )
                else:
                    raise ValueError(f"Unknown disambiguation flag: {flag}")

            total += 1

            if predicted_db is None:
                none_predictions.append({
                    "idx": idx,
                    "split": split,
                    "experiment": experiment_key,
                    "flag": flag,
                    "actual_db": db_id,
                    "predicted_db": None,
                    "sql": sql,
                    "input_csv": str(input_csv),
                })
                continue

            if predicted_db.lower() == db_id:
                correct += 1
            else:
                wrong_predictions.append({
                    "idx": idx,
                    "split": split,
                    "experiment": experiment_key,
                    "flag": flag,
                    "actual_db": db_id,
                    "predicted_db": predicted_db,
                    "sql": sql,
                    "input_csv": str(input_csv),
                })

    accuracy = correct / total if total > 0 else 0

    print(f"Completed: SPLIT={split}, EXPERIMENT={experiment_key}, FLAG={flag}")
    print(f"Correct: {correct} | Total: {total} | Accuracy: {accuracy:.2%}")
    print(f"None predictions: {len(none_predictions)}")
    print(f"Wrong predictions: {len(wrong_predictions)}")
    print(f"Excluded H-errors: {len(excluded_h_errors)}")

    return {
        "correct": correct,
        "total": total,
        "none_predictions": none_predictions,
        "wrong_predictions": wrong_predictions,
        "excluded_h_errors": excluded_h_errors,
    }


def write_csv(path: Path, rows: list):
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = sorted(set().union(*(row.keys() for row in rows)))

    with open(path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_latex_table(summary):
    print("\n\nLaTeX table:\n")

    print(r"\begin{table}[H]")
    print(r"\centering")
    print(r"\caption{RISR Disambiguation: Correct Database Prediction Accuracy (DEV and TEST)}")
    print(r"\label{tab:risr_disambig_accuracy}")
    print(r"    \begin{tabular}{lccc}")
    print(r"    \toprule")
    print(r"    \textbf{Split} & \textbf{Correct} & \textbf{Total} & \textbf{Accuracy (\%)} \\")
    print(r"    \midrule")

    for split in ["DEV", "TEST"]:
        split_key = split.lower()
        correct = summary[split_key]["correct"]
        total = summary[split_key]["total"]
        accuracy = (correct / total * 100) if total > 0 else 0

        print(f"    {split}  & {correct} & {total} & {accuracy:.2f}\\% \\\\")

    print(r"    \bottomrule")
    print(r"    \end{tabular}")
    print(r"\end{table}")


def print_text_summary(summary):
    dev_none = summary["dev"]["none"]
    dev_wrong = summary["dev"]["wrong"]
    test_none = summary["test"]["none"]
    test_wrong = summary["test"]["wrong"]

    print("\n\nText summary:\n")

    print(
        "The overall frequency of null predictions and wrong predictions is summarized as follows: "
        f"for the TEST set, the disambiguation function produced \\texttt{{None}} predictions "
        f"in {test_none} cases and incorrect database predictions in {test_wrong} cases. "
        f"For the DEV set, these figures were {dev_none} and {dev_wrong}, respectively."
    )


if __name__ == "__main__":
    print("Running disambiguation tests on generated SQL outputs...\n")

    flags = ["plain", "v2"]

    allowed_experiments = {
        "docrag",
        "docaug_desc",
        "docaug_entity",
        "docaug_context_entity",
        "ragfusion_entity",
    }

    summary = defaultdict(lambda: {
        "correct": 0,
        "total": 0,
        "none": 0,
        "wrong": 0,
        "excluded_h_errors": 0,
    })

    all_none_predictions = []
    all_wrong_predictions = []
    all_excluded_h_errors = []

    for experiment_key in get_experiments_to_run():
        if experiment_key not in allowed_experiments:
            raise Exception(
                "You should change the experiment key in .env to match DOCRAG experiments."
            )

        for flag in flags:
            for split in get_splits_to_run():
                db_documents = preload_db_schemas()
                experiment_config = EXPERIMENTS[experiment_key]
                dataset = experiment_config["dataset"]

                print(
                    f"\n▶ Testing: DATASET={dataset}, SPLIT={split}, "
                    f"EXPERIMENT={experiment_key}, VERSION={flag}"
                )

                output_path = (
                    Path(OUTPUT_PATH)
                    / "truncation_results"
                    / dataset
                    / split
                    / experiment_key
                )

                sorted_results = sort_files_and_dirs_by_date(output_path)

                if not sorted_results:
                    print(f"⚠️ No result files found in: {output_path}")
                    switch_split_and_reload()
                    continue

                most_recent_file = 0
                custom_csv_path = Path(output_path) / sorted_results[most_recent_file]

                print(f"Most recent item: {custom_csv_path}")

                result = disambiguation_on_generated_file(
                    input_csv=custom_csv_path,
                    split=split,
                    experiment_key=experiment_key,
                    flag=flag,
                    db_documents=db_documents,
                )

                split_key = split.lower()

                summary[split_key]["correct"] += result["correct"]
                summary[split_key]["total"] += result["total"]
                summary[split_key]["none"] += len(result["none_predictions"])
                summary[split_key]["wrong"] += len(result["wrong_predictions"])
                summary[split_key]["excluded_h_errors"] += len(result["excluded_h_errors"])

                all_none_predictions.extend(result["none_predictions"])
                all_wrong_predictions.extend(result["wrong_predictions"])
                all_excluded_h_errors.extend(result["excluded_h_errors"])

                print(f"Finished: SPLIT={split}, EXPERIMENT={experiment_key}, VERSION={flag}")

                switch_split_and_reload()

    print("\n\n================ FINAL AGGREGATED RESULTS ================\n")

    for split in ["dev", "test"]:
        correct = summary[split]["correct"]
        total = summary[split]["total"]
        none_count = summary[split]["none"]
        wrong_count = summary[split]["wrong"]
        excluded_h = summary[split]["excluded_h_errors"]

        accuracy = correct / total if total > 0 else 0

        print(f"{split.upper()}:")
        print(f"  Correct: {correct}")
        print(f"  Total: {total}")
        print(f"  Accuracy: {accuracy:.2%}")
        print(f"  None predictions: {none_count}")
        print(f"  Wrong predictions: {wrong_count}")
        print(f"  Excluded H-errors: {excluded_h}")
        print()

    print_text_summary(summary)
    print_latex_table(summary)

    diagnostics_path = Path(OUTPUT_PATH) / "disambiguation_accuracy_diagnostics"

    write_csv(
        diagnostics_path / "none_predictions.csv",
        all_none_predictions,
    )

    write_csv(
        diagnostics_path / "wrong_predictions.csv",
        all_wrong_predictions,
    )

    write_csv(
        diagnostics_path / "excluded_h_errors.csv",
        all_excluded_h_errors,
    )

    print(f"\nDiagnostic CSVs written to: {diagnostics_path}")
    print("\nDone.")