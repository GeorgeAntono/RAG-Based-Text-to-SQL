"""Regenerate the replication results from the selected SQLMonitor exports."""
import argparse
from pathlib import Path
import tables
from manuscript import render
from evaluate_db import evaluate
from inputs import ROOT, NAIVE, load


def run(out, figures):
    out.mkdir(parents=True, exist_ok=True)
    records, replay, repair = load()
    paired = tables.cohorts(records, replay, out)
    tables.examples(records[NAIVE], out)
    tables.breakdown(paired, out)
    tables.tests(paired, out)
    tables.comparison(paired, out)
    tables.mrr_by_outcome(records, replay, out)
    tables.repairs(repair, records, out)
    print("Paired questions:", len(paired[NAIVE]), "Repair cases:", len(repair)//4)
    for split, ok, total, pct, wrong, null in evaluate(records, out):
        print(f"{split} database prediction {ok}/{total} ({pct}%), {wrong} wrong, {null} null")
    render(out)
    if figures:
        from figures import generate
        from repair_analysis import generate_repair
        generate(out)
        generate_repair(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--figures", action="store_true", help="run retrieval and repair tests and render their figures")
    args = parser.parse_args()
    run(args.out, args.figures)
