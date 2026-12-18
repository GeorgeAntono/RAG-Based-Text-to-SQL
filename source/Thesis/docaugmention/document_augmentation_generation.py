#!/usr/bin/env python
import csv
import time
import argparse
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import config
from config import (
    DOCUMENTATION_STORAGE,
    EXPERIMENTS,
    AUGMENTATION_PIPELINES,
    get_splits_to_run,
    get_augmentation_experiments_to_run,
    switch_split_and_reload,
)
from docaugmention.augmentation_prompts import build_context_augmentation_prompt, build_entity_augmentation_prompt

from model_call.query_model import call_model
from sort_directories import sort_files_and_dirs_by_date


csv.field_size_limit(10**7)


def load_csv_rows(filepath: Path) -> List[Dict[str, str]]:
    rows = []

    with open(filepath, newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            rows.append(row)

    return rows


def get_processed_database_names(output_csv: Path) -> set[str]:
    """
    Returns database names already present in an existing augmented CSV.
    Used for resume behavior.
    """
    if not output_csv.exists():
        return set()

    processed = set()

    try:
        with open(output_csv, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                db_name = row.get("Database Name", "").strip()
                if db_name:
                    processed.add(db_name)

    except Exception as e:
        print(f"Error reading existing augmented CSV: {e}")

    return processed


def get_most_recent_documentation_csv(dataset: str, split: str, experiment_key: str) -> Path:
    docs_dir = (
        Path(DOCUMENTATION_STORAGE)
        / "docs_csv"
        / dataset
        / split
        / experiment_key
    )

    sorted_results = sort_files_and_dirs_by_date(docs_dir)

    if not sorted_results:
        raise FileNotFoundError(f"No documentation CSV found in {docs_dir}")

    latest_csv = docs_dir / sorted_results[0]
    print(f"Most recent documentation CSV: {latest_csv}")

    return latest_csv


def get_or_create_output_csv(
    dataset: str,
    split: str,
    experiment_key: str,
    custom_output_path: str | None = None,
) -> Path:
    if custom_output_path:
        output_csv = Path(custom_output_path)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        return output_csv

    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")

    output_csv = (
        Path(DOCUMENTATION_STORAGE)
        / "docs_csv"
        / dataset
        / split
        / experiment_key
        / f"{timestamp}_documentation.csv"
    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    return output_csv


def split_augmented_variants(augmented_text: str) -> List[str]:
    split_pattern = re.split(r"\[Variant \d+\]", augmented_text)
    return [variant.strip() for variant in split_pattern if variant.strip()]


def write_augmented_rows(
    rows: List[Dict[str, str]],
    output_csv: Path,
):
    file_exists = output_csv.exists()
    file_not_empty = file_exists and output_csv.stat().st_size > 0
    mode = "a" if file_not_empty else "w"

    with open(output_csv, mode, newline="", encoding="utf-8") as f:
        fieldnames = ["Database Name", "Documentation"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_not_empty:
            writer.writeheader()

        for row in rows:
            writer.writerow(row)

        f.flush()


def generate_context_augmentation(original_doc: str) -> str:
    prompt = build_context_augmentation_prompt(original_doc)
    response = call_model(prompt)
    print(response)
    return response


def generate_entity_augmentation(original_doc: str) -> str:
    prompt = build_entity_augmentation_prompt(original_doc)
    response = call_model(prompt)
    print(response)
    return response

def run_augmentation(
    dataset: str,
    split: str,
    experiment_key: str,
    input_csv: Path | None = None,
    output_csv: Path | None = None,
    delay: int=0,
):
    if experiment_key not in ("docaug_desc", "docaug_entity", "docaug_context_entity"):
        raise Exception(
            f"Unsupported augmentation experiment key: {experiment_key}. "
            f"Expected one of: {list(AUGMENTATION_PIPELINES.keys())}"
        )

    experiment_config = AUGMENTATION_PIPELINES[experiment_key]

    source_experiment_key = experiment_config["source_experiment"]
    target_experiment_key = experiment_config["target_experiment"]
    augmentation_type = experiment_config["augmentation_pipeline"]

    if input_csv is None:
        input_csv = get_most_recent_documentation_csv(
            dataset=dataset,
            split=split,
            experiment_key=source_experiment_key,
        )

    if output_csv is None:
        output_csv = get_or_create_output_csv(
            dataset=dataset,
            split=split,
            experiment_key=target_experiment_key,
        )

    print(f"Input documentation CSV: {input_csv}")
    print(f"Output augmented CSV: {output_csv}")
    print(f"Source experiment key: {source_experiment_key}")
    print(f"Target experiment key: {target_experiment_key}")
    print(f"Augmentation type: {augmentation_type}")

    confirm = input("\nCheck paths carefully. Start LLM augmentation? [y/N]: ").strip().lower()
    if confirm != "y":
        print("Aborted before running LLM calls.")
        return

    processed_db_names = get_processed_database_names(output_csv)
    documentation_rows = load_csv_rows(input_csv)

    print(f"Already processed databases: {len(processed_db_names)}")
    print(f"Loaded documentation rows: {len(documentation_rows)}")

    for row in documentation_rows:
        db_name = row["Database Name"].strip()
        documentation = row["Documentation"].strip()

        if db_name in processed_db_names:
            print(f"Skipping already processed database: {db_name}")
            continue

        print(f"\nGenerating augmented docs for: {db_name}")

        rows_to_write = [
            {
                "Database Name": db_name,
                "Documentation": documentation,
            }
        ]

        if augmentation_type == "context":
            augmented_blob = generate_context_augmentation(documentation)

        elif augmentation_type == "entity":
            augmented_blob = generate_entity_augmentation(documentation)

        elif augmentation_type == "context_entity":
            context_content = generate_context_augmentation(documentation)
            augmented_blob = generate_entity_augmentation(context_content)

        else:
            raise Exception(f"Unknown augmentation type: {augmentation_type}")

        variants = split_augmented_variants(augmented_blob)

        for variant in variants:
            rows_to_write.append({
                "Database Name": db_name,
                "Documentation": variant,
            })

        write_augmented_rows(rows_to_write, output_csv)

        processed_db_names.add(db_name)

        print(f"Saved {len(rows_to_write)} rows for database: {db_name}")
        time.sleep(delay)

    print(f"\n✅ Augmented documentation saved to {output_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_csv",
        type=str,
        default=None,
        help="Optional explicit documentation CSV to augment.",
    )

    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Optional explicit output CSV. If provided, script appends/resumes from it.",
    )

    parser.add_argument(
        "--delay",
        type=int,
        default=0,
        help="Delay between model calls.",
    )

    args = parser.parse_args()

    for augmentation_key in get_augmentation_experiments_to_run():
        for split in get_splits_to_run():
            pipeline_config = AUGMENTATION_PIPELINES[augmentation_key]

            source_experiment = pipeline_config["source_experiment"]
            target_experiment = pipeline_config["target_experiment"]

            dataset = EXPERIMENTS[source_experiment]["dataset"]

            print("=" * 80)
            print(f"▶ AUGMENTATION EXPERIMENT: {augmentation_key}")
            print(f"SOURCE EXPERIMENT: {source_experiment}")
            print(f"TARGET EXPERIMENT: {target_experiment}")
            print(f"DATASET: {dataset}")
            print(f"SPLIT: {split}")
            print("=" * 80)

            run_augmentation(
                dataset=dataset,
                split=split,
                experiment_key=augmentation_key,
                input_csv=Path(args.input_csv) if args.input_csv else None,
                output_csv=Path(args.output_csv) if args.output_csv else None,
                delay=args.delay,
            )

            switch_split_and_reload()

            print(f"✔ Finished augmentation: {augmentation_key}\n")

    print("Done.")

    print("Done.")