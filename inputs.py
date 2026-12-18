"""Fixed input selection for the journal replication."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SPLITS = ("DEV", "TEST")
METHODS = ("naiverag", "docrag", "docaug_desc", "docaug_entity", "docaug_context_entity", "ragfusion_entity")
NAIVE = METHODS[0]
GOLD = json.loads((DATA / "gold_errors.json").read_text(encoding="utf8"))
csv.field_size_limit(10**7)


def key(row):
    return row["split"], int(row["idx"])


def deep_reciprocal_rank(row):
    """Score the first relevant hit at its original rank, before prompt truncation."""
    ranking = json.loads(row["retrieved_topN"])
    if row["method"] == NAIVE:
        gold = {tuple(pair) for pair in json.loads(row["gold_table_pairs"])}
        ranks = (hit["rank"] for hit in ranking if tuple(hit["pair"]) in gold)
    else:
        db = row["db_id"].strip().casefold()
        ranks = (hit["rank"] for hit in ranking if hit["db_id"].strip().casefold() == db)
    first = min(ranks, default=None)
    return 1 / first if first is not None else 0.0


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def save(path, header, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header.split() if isinstance(header, str) else header)
        writer.writerows(rows)


def load():
    records = {method: {} for method in METHODS}
    replay = {}
    repair = []
    inputs = json.loads((DATA / "inputs.json").read_text(encoding="utf8"))
    for entry in inputs:
        path = ROOT / entry["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Hash mismatch for {path}")
        method, split, role = (entry[k] for k in ("method", "split", "role"))
        count = 0
        for row in read_csv(path):
            count += 1
            if role == "repair":
                if row["split"] != split or row["rag_type"] != method:
                    raise ValueError(f"Unexpected repair key in {path}")
                repair.append(row)
                continue
            row.update(split=split, method=method)
            row["mrr"] = deep_reciprocal_rank(row)
            if method != NAIVE:
                dbs = {hit["db_id"] for hit in json.loads(row["retrieved_topk"])}
                row["unique"] = len(dbs)
                if row["gold_db_in_topk"] != row["retrieval_success"]:
                    raise ValueError(f"Retrieval flag mismatch in {path}")
            for col in ("retrieved_topN", "retrieved_topk", "retrieved_top5", "prompt"):
                row.pop(col, None)
            target = replay if role == "replay" else records[method]
            if key(row) in target:
                raise ValueError(f"Duplicate key in {path}")
            target[key(row)] = row
        if count != entry["rows"]:
            raise ValueError(f"Unexpected row count in {path}")
    baseline = records[NAIVE]
    if len(inputs) != 44 or len(baseline) != 1986 or len(repair) != 1568:
        raise ValueError("Incomplete input manifest")
    for method, by_key in records.items():
        if by_key.keys() != baseline.keys():
            raise ValueError(f"Unpaired keys for {method}")
        for k, row in by_key.items():
            if row["db_id"] != baseline[k]["db_id"] or row["question"] != baseline[k]["question"]:
                raise ValueError(f"Different question at {method} {k}")
    if baseline.keys() - {("DEV", 455), ("DEV", 456)} != replay.keys():
        raise ValueError("Unexpected replay key set")
    for k, row in replay.items():
        if any(row[col] != baseline[k][col] for col in
               ("generated_sql", "retrieval_success", "mrr", "manual_error_label")):
            raise ValueError(f"Replay mismatch at {k}")
    return records, replay, repair


def filtered(rows):
    for (split, idx), row in rows.items():
        if idx not in GOLD[split] and not row.get("manual_error_label", "").startswith("FP-A"):
            yield row
