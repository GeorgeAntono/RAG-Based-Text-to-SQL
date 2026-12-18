"""Export refined labels to a separate copy of the classified repair CSVs."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from analysis.repair_error_taxonomy import (
    LEGACY_NON_RETRIEVAL_LABELS,
    classify_sql_failure,
    find_database,
    retrieval_succeeded,
)
from utils.error_repair_utils import REFINED_REPAIR_PATH, REPAIR_PATH
from utils.gold_execution import GOLD_ERROR_IDS


STAGES = {
    "initial": ("initial_sql", "initial_error"),
    "repaired": ("repaired_sql", "repair_error"),
}


def reclassify_file(source: Path, target: Path) -> Counter:
    counts = Counter()
    with source.open(encoding="utf-8-sig", newline="") as incoming:
        reader = csv.DictReader(incoming)
        fields = reader.fieldnames or []
        required = {"idx", "dataset", "split", "db_id"}
        evidence = []
        for stage, columns in STAGES.items():
            required.update((*columns, f"{stage}_error_bucket"))
            evidence.append(f"{stage}_error_evidence")
        if missing := required.difference(fields):
            raise ValueError(f"{source} is missing columns {', '.join(sorted(missing))}")
        if set(evidence).intersection(fields):
            raise ValueError(f"{source} already contains refined classification evidence")

        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="") as outgoing:
            writer = csv.DictWriter(outgoing, fieldnames=[*fields, *evidence])
            writer.writeheader()
            for row in reader:
                dataset, split = row["dataset"].upper(), row["split"].upper()
                idx = row["idx"].strip()
                known_gold_error = dataset == "SPIDER" and idx.isdecimal() and (
                    int(idx) in GOLD_ERROR_IDS.get(split, ())
                )
                for stage, (sql_column, error_column) in STAGES.items():
                    bucket = f"{stage}_error_bucket"
                    if row[bucket].strip().casefold() not in LEGACY_NON_RETRIEVAL_LABELS:
                        continue
                    db_id = row.get(f"{stage}_predicted_db") or row["db_id"]
                    label, reason = classify_sql_failure(
                        row[sql_column], row[error_column],
                        retrieval_succeeded(row.get(f"{stage}_retrieval_success")),
                        find_database(dataset, split, db_id),
                    )
                    if label == "semantic_error" and known_gold_error:
                        label, reason = "unclassified_error", "Recorded mismatch for a known Spider gold error"
                    row[bucket] = label
                    row[f"{stage}_error_evidence"] = reason
                    counts[stage, label] += 1
                writer.writerow(row)
    return counts


def reclassify_repair_csvs(source: Path, destination: Path) -> tuple[int, Counter]:
    source, destination = source.resolve(), destination.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Source and destination must be separate directory trees")
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")
    files = sorted(source.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No classified repair CSVs found under {source}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    classify_sql_failure.cache_clear()
    with TemporaryDirectory(prefix="repair-labels-", dir=destination.parent) as temp:
        staged = Path(temp) / "snapshot"
        for path in files:
            counts.update(reclassify_file(path, staged / path.relative_to(source)))
        staged.rename(destination)
    return len(files), counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=REPAIR_PATH)
    parser.add_argument("--destination", type=Path, default=REFINED_REPAIR_PATH)
    args = parser.parse_args()
    try:
        files, counts = reclassify_repair_csvs(args.source, args.destination)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Wrote {files} classified CSV copies to {args.destination}")
    for (stage, label), count in sorted(counts.items()):
        print(f"{stage:<8} {label:<20} {count:>5}")


if __name__ == "__main__":
    main()
