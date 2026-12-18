"""Database prediction on the journal's five documentation pipelines."""
import json
from collections import Counter
from disambiguation import disambiguate_db_with_aliases, disambiguate_db_with_aliasesv2
from inputs import DATA, METHODS, SPLITS, save


def evaluate(records, out):
    catalog = json.loads((DATA / "catalog.json").read_text(encoding="utf8"))
    modes = {"plain": disambiguate_db_with_aliases, "v2": disambiguate_db_with_aliasesv2}
    details, totals, predictions, excluded = [], [], [], []
    for split in SPLITS:
        documents = {}
        for db, tables in catalog[split].items():
            schema = "".join(f"Table: {table}\n" + "".join(f" - {col}:\n" for col in cols)
                             for table, cols in tables.items())
            documents[db] = {"metadata": {"db": db, "tables": tables}, "schema": schema}
        aggregate = Counter()
        for method in METHODS[1:]:
            scores = {mode: Counter() for mode in modes}
            for (s, idx), row in records[method].items():
                if s != split:
                    continue
                # These are the only H buckets present in the ten journal inputs.
                if row["error_bucket"] in ("retrieval_error", "retrieval_generation_error"):
                    excluded.append([split, method, idx, row["error_bucket"]])
                    continue
                if row["error_bucket"] not in ("No error", "syntax_error", "semantic_error"):
                    raise ValueError(f"Unknown disambiguation category at {split} {method} {idx}")
                gold = row["db_id"].strip().lower()
                for mode, predict in modes.items():
                    guess = predict(row["generated_sql"].strip(), documents)
                    status = "null" if guess is None else "correct" if guess.lower() == gold else "wrong"
                    predictions.append([split, method, idx, mode, gold, guess, status])
                    scores[mode][status] += 1
            for mode, score in scores.items():
                details.append([split, method, mode, *summary(score)])
                aggregate += score
        totals.append([split, *summary(aggregate)])
    totals.append(["DEV+TEST", *summary(Counter(x[-1] for x in predictions))])
    save(out / "disambiguation.csv", "split correct total accuracy_pct wrong null", totals)
    save(out / "by_mode.csv", "split method mode correct total accuracy_pct wrong null", details)
    save(out / "excluded_h.csv", "split method idx bucket", excluded)
    header = "split method idx mode actual_db predicted_db status"
    save(out / "predictions.csv", header, predictions)
    for status in ("wrong", "null"):
        save(out / f"{status}.csv", header, (x for x in predictions if x[-1] == status))
    return totals


def summary(counts):
    return [counts["correct"], counts.total(), f'{100*counts["correct"]/counts.total():.2f}',
            counts["wrong"], counts["null"]]
