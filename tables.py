"""Recompute the paper tables from SQLMonitor exports using split and idx as keys."""
import math
import re
from collections import Counter, defaultdict
from statistics import mean

from inputs import DATA, GOLD, METHODS, NAIVE, SPLITS, filtered, key, read_csv, save

SHORT = ("Naive", "DOCRAG", "Context", "Entity", "Both", "Fusion")
REPAIR = {"DIN-SQL Gentle": "SCR-Gentle", "DIN-SQL Generic": "SCR-Generic",
          "ScriptSmith": "FDR", "RISR": "RIR"}
TYPES = {"syntax_error": "Syntax", "schema_error": "Schema",
         "retrieval_error": "H2", "retrieval_generation_error": "H3"}


def correct(r):
    return int(r["error_bucket"] == "No error")


def hit(r):
    return {"True": 1, "False": 0}[r["retrieval_success"]]


def h_type(r):
    if r["error_bucket"] == "retrieval_error":
        return "H1" if float(r.get("recall_at_10", 0)) == 1 else "H2"
    return {"retrieval_generation_error": "H3", "cross_db_mixing_error": "H4"}.get(r["error_bucket"])


def execution_error(r):
    message = r["error"].strip().lower()
    for fragment, label in [("no such table", "No such table"), ("no such column", "No such column"),
                            ("syntax", "Syntax error"), ("mismatch", "Result mismatch")]:
        if fragment in message:
            return label
    return "Result mismatch" if message in ("", "nan", "none") else "Other"


def pct(x):
    return f"{100*x:.2f}"


def avg(rows, col, places=3):
    return f"{mean(float(r[col]) for r in rows):.{places}f}" if rows else "-"


def cohorts(records, replay, out):
    original = records[NAIVE]
    paired_keys = sorted(map(key, filtered(replay)))
    if Counter(s for s, i in paired_keys) != {"DEV": 862, "TEST": 948}:
        raise ValueError("Unexpected shared cohort")
    paired = {m: {k: (replay if m == NAIVE else records[m])[k] for k in paired_keys} for m in METHODS}
    ids = set(paired_keys)
    save(out / "cohort.csv", "split idx gold_exclusion false_positive included",
         ((s, i, int(i in GOLD[s]), row["manual_error_label"], int((s, i) in ids))
          for (s, i), row in sorted(original.items())))
    return paired


def examples(naive, out):
    pattern = re.compile(r"\b(?:FROM|JOIN)\s+([a-zA-Z_][\w\.]*)", re.I)
    counts = Counter(len(set(pattern.findall(r["reference_sql"]))) for r in naive.values())
    save(out / "table01.csv", "tables queries", sorted(counts.items()))
    fp = Counter((s, r["manual_error_label"][:5]) for (s, i), r in naive.items())
    labels = [f"FP-A{i}" for i in range(1, 6)]
    save(out / "table02.csv", "category DEV TEST total",
         ([label, fp["DEV", label], fp["TEST", label], fp["DEV", label]+fp["TEST", label]] for label in labels))
    rows = [naive["DEV", idx] for idx in (52, 84, 509, 54)]
    fields = "idx question generated_sql reference_sql db_id predicted_db gold_ranks"
    save(out / "table03.csv", "type " + fields, ([h_type(r), *(r[k] for k in fields.split())] for r in rows))


def breakdown(paired, out):
    rows = list(paired[NAIVE].values())
    result = []
    for group in ["Total", *sorted({r["error_bucket"] for r in rows})]:
        part = [r for r in rows if group == "Total" or r["error_bucket"] == group]
        result.append([group, len(part), pct(len(part)/len(rows)), pct(mean(map(correct, part))),
                       pct(mean(map(hit, part))), avg(part, "mrr")])
    save(out / "table04.csv", "group n share_pct execution_pct retrieval_pct mrr", result)
    result = []
    for label in ("Total", "H1", "H2", "H3", "H4"):
        part = [r for r in rows if h_type(r) and label in ("Total", h_type(r))]
        result.append([label, len(part), avg(part, "recall_at_5"), avg(part, "recall_at_10"),
                       avg(part, "mrr"), avg(part, "mean_gold_rank", 2)])
    save(out / "table05.csv", "group n recall5 recall10 mrr mean_rank", result)


def tests(paired, out):
    comparisons = {6: [(0,1), (1,2), (1,3), (1,4), (4,5)], 7: [(2,4), (2,3), (3,4)]}
    for number, pairs in comparisons.items():
        rows = []
        for i, j in pairs:
            left, right = paired[METHODS[i]], paired[METHODS[j]]
            for metric, score in (("recall", hit), ("execution", correct)):
                cells = Counter((score(left[k]), score(right[k])) for k in left)
                b, c = cells[1, 0], cells[0, 1]
                chi = (abs(b-c)-1)**2/(b+c) if b+c else 0
                p = math.erfc(math.sqrt(chi/2))
                rows.append([SHORT[i], SHORT[j], metric, len(left), cells[1, 1], b, c, cells[0, 0],
                             f"{chi:.4f}", f"{p:.5f}", "Yes" if p < .05 else "No", p])
        save(out / f"table{number:02}.csv",
             "left right metric n both left_only right_only neither chi2 p significant p_unrounded", rows)
    for metric, score in (("recall", hit), ("execution", correct)):
        save(out / f"paired_{metric}.csv", "split idx " + " ".join(SHORT),
             ([*k, *(score(paired[m][k]) for m in METHODS)] for k in paired[NAIVE]))


def comparison(data, out):
    performance = []
    for split in SPLITS:
        for i, method in enumerate(METHODS):
            rows = [r for (s, idx), r in data[method].items() if s == split]
            recall = mean(float(r["recall_at_5"]) for r in rows) if i == 0 else mean(map(hit, rows))
            performance.append([SHORT[i], split, len(rows), [5,3,18,18,18,18][i], pct(recall),
                                pct(mean(map(hit, rows))), pct(mean(float(r["mrr"]) for r in rows)),
                                avg(rows, "unique", 2) if i else "-", pct(mean(map(correct, rows))),
                                sum(map(correct, rows)), sum(map(hit, rows))])
    save(out / "table08.csv",
         "pipeline split n k recall_pct complete_pct mrr_pct unique_dbs execution_pct correct complete", performance)
    columns = []
    for method in METHODS:
        for s in SPLITS:
            columns.append(Counter((h_type(r), execution_error(r)) for k, r in data[method].items()
                                   if k[0] == s and h_type(r)))
    result = []
    for h in ("H1", "H2", "H3", "H4"):
        for label in ("Result mismatch", "No such table", "No such column", "Syntax error", "Other"):
            values = [c[h, label] for c in columns]
            if any(values):
                result.append([h, label, *values])
    result.append(["Total", "All", *(c.total() for c in columns)])
    save(out / "table09.csv", "type error " + " ".join(f"{m}_{s}" for m in SHORT for s in SPLITS), result)


def mrr_by_outcome(records, replay, out):
    """Table 10 retains the original per-method exclusions and refined SQL labels."""
    labels = ("Naive RAG", "DOCRAG", "DOCRAG Context-L.", "DOCRAG Entity-L.",
              "DOCRAG Both-L.", "Entity-L. RAG Fusion")
    outcomes = ("No error", "syntax_error", "schema_error", "retrieval_generation_error",
                "convention_error", "semantic_error")
    changes = {}
    for edit in read_csv(DATA / "table10_labels.csv"):
        case = (edit["method"], *key(edit))
        if case in changes or edit["refined"] not in outcomes:
            raise ValueError(f"Invalid Table 10 label at {case}")
        changes[case] = edit

    result = []
    for method, name in zip(METHODS, labels, strict=True):
        groups = defaultdict(list)
        source = replay if method == NAIVE else records[method]
        for row in filtered(source):
            case = (method, *key(row))
            bucket = row["error_bucket"]
            if edit := changes.pop(case, None):
                if bucket != edit["original"]:
                    raise ValueError(f"Unexpected Table 10 source label at {case}")
                bucket = edit["refined"]
            if bucket in ("retrieval_error", "cross_db_mixing_error"):
                continue
            if bucket not in outcomes:
                raise ValueError(f"Unexpected Table 10 outcome at {case}")
            groups[bucket].append(row)
        for bucket in outcomes:
            part = groups[bucket]
            result.append([name, bucket, len(part), avg(part, "mrr")])
    if changes:
        raise ValueError("Unused Table 10 label corrections")
    save(out / "table10.csv", "pipeline group n mrr", result)


def repairs(rows, records, out):
    cases = defaultdict(dict)
    for r in rows:
        case = (r["rag_type"], *key(r))
        name = REPAIR[r["method"]]
        if r["dataset"] != "SPIDER" or r["correct_after"] not in ("0", "1") or case[0] not in METHODS[1:]:
            raise ValueError(f"Invalid repair outcome {case}")
        base = records[case[0]][key(r)]
        if (base["error_bucket"] in ("", "No error") or
                any(r[k] != base[k] for k in ("db_id", "question", "reference_sql")) or
                (r["initial_sql"], r["initial_error"]) != (base["generated_sql"], base["error"])):
            raise ValueError(f"Repair does not match an initial failure {case}")
        if name in cases[case] or int(r["idx"]) in GOLD[r["split"]]:
            raise ValueError(f"Duplicate or excluded repair case {case}")
        cases[case][name] = r
    if len(cases) != 392:
        raise ValueError("Unexpected repair cohort")
    for case, by_name in cases.items():
        if set(by_name) != set(REPAIR.values()) or len({(r["initial_sql"], r["initial_error_bucket"])
                                                       for r in by_name.values()}) != 1:
            raise ValueError(f"Unmatched repair inputs {case}")
    # Keep SQLMonitor's column order. Initial error labels define the groups in Table 13.
    columns = {"DIN-SQL Generic": "SCR-Generic", "ScriptSmith": "FDR", "RIR": "RIR",
               "DIN-SQL Gentle": "SCR-Gentle"}
    paired = []
    for pipeline, split, idx in sorted(cases, key=lambda k: (k[1], METHODS.index(k[0]), k[2])):
        case = cases[pipeline, split, idx]
        paired.append([split, pipeline, idx, *(case[n]["correct_after"] for n in columns.values())])
    save(out / "paired_repair.csv", ["split", "pipeline", "idx", *columns], paired)
    result = {12: [], 13: []}
    for i, m in enumerate(METHODS[1:], 1):
        for split in SPLITS:
            for label in ("All", *TYPES.values()):
                group = [v for (pipeline, s, idx), v in cases.items() if s == split and pipeline == m
                         and label in ("All", TYPES[v["RIR"]["initial_error_bucket"]])]
                if not group:
                    continue
                values = []
                for name in REPAIR.values():
                    successes = sum(int(v[name]["correct_after"]) for v in group)
                    values.extend([successes, f"{100*successes/len(group):.{2 if label == 'All' else 1}f}"])
                result[12 if label == "All" else 13].append([SHORT[i], split, label, len(group), *values])
    for n, values in result.items():
        save(out / f"table{n}.csv", "pipeline split group n " + " ".join(f"{m} {m}_pct" for m in REPAIR.values()), values)
