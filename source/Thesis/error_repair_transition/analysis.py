#!/usr/bin/env python
import csv
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from sort_directories import sort_files_and_dirs_by_date
from document_loader.documentation_db_matching import preload_db_schemas
from config import EXPERIMENTS, switch_split_and_reload
from config import get_splits_to_run, get_experiments_to_run

from error_repair_transition.utils import (
    enrich_with_error_classification,
    save_enriched_repair_csv, load_dinsql, load_scriptsmith,load_risr
)

csv.field_size_limit(10**7)
load_dotenv()

OUTPUT_PATH = Path(os.getenv("OUTPUT_PATH"))
SQLMONITOR_PATH = Path(os.getenv("SQLMONITOR_PATH"))

METHOD_DIRS = ["dinsql","scriptsmith", "risr"]

VALID_EXPERIMENTS = {
    "docrag",
    "docaug_desc",
    "docaug_entity",
    "docaug_context_entity",
    "ragfusion_entity"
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


def analysis(split: str, method: str, experiment_key: str):
    experiment_config = EXPERIMENTS[experiment_key]
    dataset = experiment_config["dataset"]

    db_documents = preload_db_schemas()

    input_dir = (
        OUTPUT_PATH
        / "error_repair"
        / method
        / dataset
        / split
        / experiment_key
    )

    input_csv = get_most_recent_csv(input_dir)

    if method=="dinsql":
        df = load_dinsql(input_csv, dataset, split, experiment_key)
    elif method=="scriptsmith":
        df = load_scriptsmith(input_csv, dataset, split, experiment_key)
    elif method=="risr":
        df = load_risr(input_csv, dataset, split, experiment_key)

    if input_csv is None:
        print(f"Skipping {method} | {dataset} | {split} | {experiment_key}")
        return

    print(f"Reading: {input_csv}")

    enriched_df = enrich_with_error_classification(
        df=df,
        db_documents=db_documents,
        method=method,
    )

    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    output_filename = f"{timestamp}_{method}_{dataset}_{split}_{experiment_key}_classified.csv"

    for root_path in [OUTPUT_PATH, SQLMONITOR_PATH]:
        output_dir = (
            root_path
            / "error_repair_classified"
            / method
            / dataset
            / split
            / experiment_key
        )

        output_dir.mkdir(parents=True, exist_ok=True)
        output_csv = output_dir / output_filename

        enriched_df.to_csv(output_csv, index=False)
        print(f"Saved: {output_csv}")


print("Running analysis script...\n")

for method in METHOD_DIRS:
    for experiment_key in get_experiments_to_run():
        if experiment_key not in VALID_EXPERIMENTS:
            raise Exception(
                "You should change the experiment key in .env to match a DOCRAG experiment."
            )

        for split in get_splits_to_run():
            dataset = EXPERIMENTS[experiment_key]["dataset"]

            print(
                f" Running: METHOD={method}, DATASET={dataset}, "
                f"SPLIT={split}, EXPERIMENT={experiment_key}"
            )

            analysis(split=split, method=method, experiment_key=experiment_key)

            print(
                f" Finished: METHOD={method}, SPLIT={split}, "
                f"EXPERIMENT={experiment_key}\n"
            )

            switch_split_and_reload()

print("Done.")