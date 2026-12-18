"""Render LaTeX tables from the regenerated analysis outputs."""
from itertools import groupby
from inputs import read_csv
from tables import SHORT

LABELS = dict(zip(SHORT, ("Naive RAG", "DOCRAG", "Context-Level", "Entity-Level", "Both-Level", "RAG Fusion")))
END = r" \\"
MID = r"\midrule"


def row(*cells):
    return " & ".join(cells) + END


def table(caption, label, layout, lines):
    return "\n".join([
        r"\begin{table}[!htbp]", r"\centering\small", r"\setlength{\tabcolsep}{3pt}",
        r"\caption{" + caption + "}", r"\label{tab:" + label + "}",
        r"\begin{tabular}{@{}" + layout + "@{}}", r"\toprule", *lines,
        r"\bottomrule", r"\end{tabular}", r"\end{table}", ""
    ])


def render(out):
    def data(number):
        return list(read_csv(out / f"table{number:02}.csv"))

    def write(name, text):
        (out / name).write_text(text, encoding="utf8", newline="\n")

    names = {"cross_db_mixing_error": "Cross-DB mixing error", "retrieval_error": "Retrieval error",
             "retrieval_generation_error": "Retrieval-generation error",
             "schema_resolution_error": "Schema resolution error", "semantic_error": "Semantic error",
             "syntax_error": "Syntax error"}
    lines = [row("Group", "N", r"Total \%", "Execution accuracy", "Retrieval success", "MRR"), MID]
    for x in data(4):
        lines.append(row(names.get(x["group"], x["group"]), f'{int(x["n"]):,}', x["share_pct"]+r"\%",
                         x["execution_pct"]+r"\%", x["retrieval_pct"]+r"\%", x["mrr"]))
    write("table04.tex", table("Summary of retrieval and error metrics for Naive RAG.",
                               "error_category_summary", "lrrrrr", lines))
    lines = [row("Group", "N", "Recall@5", "Recall@10", "MRR", "Mean gold rank"), MID]
    for x in data(5):
        lines.append(row(x["group"], x["n"], x["recall5"], x["recall10"], x["mrr"], x["mean_rank"]))
    write("table05.tex", table("Naive RAG H1--H4 error breakdown.",
                               "retrieval_error_summary", "lrrrrr", lines))

    tests = []
    for n, label, caption in [
        (6, "stepwise_mcnemar_complete_recall", "Stepwise comparisons"),
        (7, "stepwise_mcnemar_docaugmentation", "Comparisons among augmentation variants")
    ]:
        lines = [row("Comparison", "Metric", r"$\chi^2$", "$p$", "Sig."), MID]
        for x in data(n):
            pair = LABELS[x["left"]] + r" $\rightarrow$ " + LABELS[x["right"]]
            metric = "Complete recall" if x["metric"] == "recall" else "Execution"
            p = "$<0.00001$" if float(x["p_unrounded"]) < .00001 else x["p"]
            lines.append(row(pair, metric, x["chi2"], p, x["significant"]))
        tests.append(table(caption + " using continuity-corrected McNemar tests on 1,810 paired questions.",
                           label, "llrrc", lines))
    write("tables06-07.tex", "\n".join(tests))

    lines = [row("Pipeline", "Split", "$k$", "Recall", r"\shortstack{Complete\\recall}",
                 "MRR", r"\shortstack{Unique\\DBs}", "EX"), MID]
    for i, x in enumerate(data(8)):
        if i == 6:
            lines.append(MID)
        lines.append(row(LABELS[x["pipeline"]], x["split"], x["k"], x["recall_pct"]+r"\%",
                         x["complete_pct"]+r"\%", x["mrr_pct"]+r"\%", x["unique_dbs"],
                         x["execution_pct"]+r"\%"))
    tables = [table(r"Retrieval and execution accuracy (EX) on the same 862 DEV and 948 TEST questions. "
                    r"Unique DBs is the mean number of distinct databases returned. The value of $k$ is the configured limit.",
                    "retrieval-ex-ragfusion", "llrrrrrr", lines)]
    lines = [row("", "", *(r"\multicolumn{2}{c}{" + m + "}" for m in SHORT)),
             row("Type", "Diagnostic", *(["DEV", "TEST"]*6)), MID]
    previous = ""
    for x in data(9):
        h = x["type"]
        if previous and previous != h:
            lines.append(MID)
        values = list(x.values())[2:]
        lines.append(row(h if h != previous else "", x["error"] if h != "Total" else "",
                         *("--" if a == "0" else a for a in values)))
        previous = h
    tables.append(table(r"Retrieval-related errors by execution diagnostic on the shared sample. Dashes denote zero.",
                        "h-error-mapping-devtest", "ll*{12}{r}", lines).replace(
                            r"\centering\small", r"\centering\scriptsize").replace("{3pt}", "{2pt}"))
    write("tables08-09.tex", "\n".join(tables))

    lines = [row("Method", "Correct", "Syntax er.", "Schema er.",
                 r"\shortstack{Retrieval-\\generation er.}", r"\shortstack{Convention\\er.}",
                 "Semantic er."), MID]
    for name, group in groupby(data(10), key=lambda x: x["pipeline"]):
        cells = [r"\shortstack{" + x["mrr"] + r" \\ (n=" + x["n"] + ")}" for x in group]
        lines.append(row(name, *cells))
    write("table10.tex", table(
        "MRR by retrieval method and initial SQL outcome, pooled across DEV and TEST. "
        "Ranks come from the full retrieval lists. The table uses the SQL error taxonomy "
        "of Shen et al. and includes retrieval-generation errors for comparison.",
        "mrr-error-comparison-by-method", "lcccccc", lines))

    lines = [row("Split", "Correct", "Evaluations", "Wrong", "Null", "Accuracy"), MID]
    for x in read_csv(out / "disambiguation.csv"):
        lines.append(row(x["split"], x["correct"], x["total"], x["wrong"], x["null"], x["accuracy_pct"]+r"\%"))
    write("disambiguation-table.tex", table(
        "Database prediction across the two RIR disambiguation modes. Each eligible pipeline output contributes two evaluations.",
        "RIR_disambig_accuracy", "lrrrrr", lines))
