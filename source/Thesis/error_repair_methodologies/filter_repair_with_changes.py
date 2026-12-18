#!/usr/bin/env python
import os
from pathlib import Path
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv

from sort_directories import sort_files_and_dirs_by_date
from config import EXPERIMENTS, get_splits_to_run, get_experiments_to_run, switch_split_and_reload

load_dotenv()

OUTPUT_PATH = Path(os.getenv("OUTPUT_PATH"))

METHOD_DIRS = ["dinsql", "scriptsmith", "risr"]

VALID_EXPERIMENTS = {
    "docrag",
    "docaug_desc",
    "docaug_entity",
    "docaug_context_entity",
    "ragfusion_entity",
}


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


def remove_changed_idxs_from_repair(method: str, split: str, experiment_key: str):
    dataset = EXPERIMENTS[experiment_key]["dataset"]

    changes_dir = (
        OUTPUT_PATH
        / "changes_docrag_csv"
        / dataset
        / split
        / experiment_key
    )

    repair_dir = (
        OUTPUT_PATH
        / "error_repair"
        / method
        / dataset
        / split
        / experiment_key
    )

    changes_csv = get_most_recent_csv(changes_dir)
    repair_csv = get_most_recent_csv(repair_dir)

    if changes_csv is None:
        print(f"Skipping: no changes CSV found for {dataset} | {split} | {experiment_key}")
        return

    if repair_csv is None:
        print(f"Skipping: no repair CSV found for {method} | {dataset} | {split} | {experiment_key}")
        return

    print(f"Changes CSV: {changes_csv}")
    print(f"Repair CSV:  {repair_csv}")

    changes_df = pd.read_csv(changes_csv)
    repair_df = pd.read_csv(repair_csv)

    if "idx" not in changes_df.columns:
        raise ValueError(f"'idx' column not found in changes file: {changes_csv}")

    if "idx" not in repair_df.columns:
        raise ValueError(f"'idx' column not found in repair file: {repair_csv}")

    changed_idxs = set(changes_df["idx"].astype(int).tolist())

    before_count = len(repair_df)

    removed_df = repair_df[repair_df["idx"].astype(int).isin(changed_idxs)].copy()
    filtered_df = repair_df[~repair_df["idx"].astype(int).isin(changed_idxs)].copy()

    after_count = len(filtered_df)
    removed_count = len(removed_df)

    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")

    output_csv = repair_dir / f"{timestamp}_results.csv"

    removed_dir = (
        OUTPUT_PATH
        / "error_repair_removed_idxs"
        / method
        / dataset
        / split
        / experiment_key
    )
    removed_dir.mkdir(parents=True, exist_ok=True)

    removed_csv = removed_dir / f"{timestamp}_{method}_{dataset}_{split}_{experiment_key}_removed.csv"

    filtered_df.to_csv(output_csv, index=False)
    removed_df.to_csv(removed_csv, index=False)

    print(f"Saved filtered repair CSV: {output_csv}")
    print(f"Saved removed rows audit:   {removed_csv}")
    print(f"Rows before:  {before_count}")
    print(f"Rows removed: {removed_count}")
    print(f"Rows after:   {after_count}")


if __name__ == "__main__":
    print("Filtering repair files using changed WITH-fix idxs...\n")

    for experiment_key in get_experiments_to_run():
        if experiment_key not in VALID_EXPERIMENTS:
            raise Exception(
                "You should change the experiment key in .env to match a DOCRAG experiment."
            )

        for split in get_splits_to_run():
            for method in METHOD_DIRS:
                print(
                    f"Running: METHOD={method}, SPLIT={split}, "
                    f"EXPERIMENT={experiment_key}"
                )

                remove_changed_idxs_from_repair(
                    method=method,
                    split=split,
                    experiment_key=experiment_key,
                )

                print(
                    f"Finished: METHOD={method}, SPLIT={split}, "
                    f"EXPERIMENT={experiment_key}\n"
                )

            switch_split_and_reload()

    print("Done.")