"""Check the distributed snapshot and independently regenerate its numerical outputs."""
import argparse
from math import isclose
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from inputs import NAIVE, ROOT, deep_reciprocal_rank, read_csv
from reproduce import run


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_ranks():
    fusion = dict(method="ragfusion_entity", db_id="gold", db_mrr="0",
                  retrieved_topk='[{"db_id":"other","rank":1}]',
                  retrieved_topN='[{"db_id":"other","rank":1},{"db_id":"gold","rank":3},'
                                 '{"db_id":"gold","rank":7}]')
    check(deep_reciprocal_rank(fusion) == 1/3, "Missed a deep database hit")
    fusion.update(retrieved_topk='[{"db_id":"gold","rank":1}]', db_mrr="1")
    check(deep_reciprocal_rank(fusion) == 1/3, "Used the prompt rank after reordering")
    fusion["retrieved_topN"] = "[]"
    check(deep_reciprocal_rank(fusion) == 0, "Missing database should score zero")
    naive = dict(method=NAIVE, gold_table_pairs='[["db","a"],["db","b"]]',
                 retrieved_topN='[{"pair":["other","a"],"rank":1},{"pair":["db","b"],"rank":7},'
                                '{"pair":["db","a"],"rank":9}]')
    check(deep_reciprocal_rank(naive) == 1/7, "Wrong first gold table rank")


def verify_table10(path):
    rows = list(read_csv(path / "table10.csv"))
    latex = (path / "table10.tex").read_text(encoding="utf8")
    cells = re.findall(r"\\shortstack\{([\d.]+|-)\s*\\\\\s*\(n=(\d+)\)\}", latex)
    check(len(cells) == 36 and cells == [(r["mrr"], r["n"]) for r in rows],
          "Table 10 CSV and LaTeX differ")


def verify_repair(out, figures):
    rows = list(read_csv(out / "paired_repair.csv"))
    questions = {(r["split"], r["idx"]) for r in rows}
    check(len(rows) == 392 and len(questions) == 161 and sum(r["split"] == "DEV" for r in rows) == 139,
          "Unexpected repair cases or questions")
    if not figures:
        return
    expected = {("DIN-SQL Generic", "ScriptSmith"): (9, 93),
                ("DIN-SQL Generic", "RIR"): (0, 268),
                ("ScriptSmith", "RIR"): (6, 190)}
    for pair in read_csv(out / "table11.csv"):
        first, second = pair["first"], pair["second"]
        counts = tuple(sum((r[first], r[second]) == outcome for r in rows)
                       for outcome in (("1", "0"), ("0", "1")))
        check(counts == expected.pop((first, second)) == (int(pair["first_only"]), int(pair["second_only"])),
              f"Repair discordances differ for {first} and {second}")
    check(not expected, "Missing repair comparison")
    for name in ("repair_cd_average_ranks", "repair_friedman_summary"):
        check((out / (name + ".csv")).is_file(), f"Missing numerical output {name}")
    for name in ("repair_cd_average_ranks", "repair_friedman_summary", "table11"):
        check((out / (name + ".tex")).is_file(), f"Missing LaTeX output {name}")
    for name in ("fig-10-repair-success", "repair_pairwise_mcnemar"):
        check((out / (name + ".pdf")).read_bytes().startswith(b"%PDF-"), f"Invalid figure {name}")


def verify(figures):
    lines = (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    for line in lines:
        digest, name = line.split("  ", 1)
        check(sha256((ROOT / name).read_bytes()).hexdigest() == digest, f"Changed file {name}")
    print(f"Verified {len(lines)} package hashes")
    verify_ranks()
    with TemporaryDirectory() as folder:
        out = Path(folder)
        run(out, figures)
        verify_table10(out)
        verify_repair(out, figures)
        if figures:
            expected = {p.name for p in (ROOT / "results").iterdir() if p.is_file()}
            actual = {p.name for p in out.iterdir() if p.is_file()}
            check(actual == expected, f"Unexpected or missing results: {sorted(actual ^ expected)}")
        for file in sorted(out.rglob("*")):
            if not file.is_file() or file.suffix == ".pdf":
                continue
            rel = file.relative_to(out)
            reference = ROOT / "results" / rel
            if file.name == "table11.csv" or (file.name.startswith("repair_") and file.suffix == ".csv"):
                import pandas as pd
                pd.testing.assert_frame_equal(pd.read_csv(file), pd.read_csv(reference),
                                              check_exact=False, rtol=1e-8, atol=0)
            elif file.name.startswith(("friedman", "conover_holm")):
                import numpy as np
                import pandas as pd
                a, b = [pd.read_csv(x, index_col=0) for x in (file, reference)]
                check(a.index.equals(b.index) and a.columns.equals(b.columns), f"Labels differ for {rel}")
                np.testing.assert_allclose(a.values, b.values, rtol=1e-8, atol=0)
            elif file.name.startswith(("table06", "table07")) and file.suffix == ".csv":
                for actual, expected in zip(read_csv(file), read_csv(reference), strict=True):
                    a, b = float(actual.pop("p_unrounded")), float(expected.pop("p_unrounded"))
                    check(isclose(a, b, rel_tol=1e-12) and actual == expected, f"Test differs for {rel}")
            else:
                check(file.read_bytes() == reference.read_bytes(), f"Reproduction mismatch for {rel}")

        def rows(name):
            return list(read_csv(out / (name + ".csv")))

        totals = rows("table09")[-1]
        naive_h_errors = next(r for r in rows("table05") if r["group"] == "Total")
        check(int(totals["Naive_DEV"]) + int(totals["Naive_TEST"]) == int(naive_h_errors["n"]),
              "Tables 5 and 9 disagree on the Naive RAG H-error total")
        for r in rows("table08"):
            m, s = r["pipeline"], r["split"]
            check(int(r["n"]) == {"DEV": 862, "TEST": 948}[s], f"Wrong cohort {m} {s}")
            if s != "DEV":
                continue
            for metric, field in (("execution", "correct"), ("recall", "complete")):
                for split in ("DEV", "TEST"):
                    matrix = rows("paired_" + metric)
                    count = sum(int(x[m]) for x in matrix if x["split"] == split)
                    target = next(x[field] for x in rows("table08") if x["pipeline"] == m and x["split"] == split)
                    check(count == int(target), f"Matrix differs for {metric} {m} {split}")
        for n in ("table12", "table13"):
            check([sum(int(r[k]) for r in rows(n)) for k in ("n", "SCR-Gentle", "SCR-Generic", "FDR", "RIR")]
                  == [392, 3, 21, 105, 289], f"Repair totals differ for {n}")
        check(len(rows("wrong")) == 68 and not rows("null") and len(rows("excluded_h")) == 397,
              "Journal prediction diagnostics differ")
        check([(r["correct"], r["total"]) for r in rows("disambiguation")] ==
              [("9206", "9224"), ("9792", "9842"), ("18998", "19066")], "Prediction totals differ")
        print("Deep ranks, regenerated tables and prediction diagnostics passed.")
        if figures:
            print("Retrieval and repair figures, Friedman, Conover-Holm and exact McNemar-Holm checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true")
    verify(parser.parse_args().figures)
