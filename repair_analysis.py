"""Generate Table 11 and Figure 10 from the same repair cases as Tables 12–13."""
import os
import sys

import pandas as pd
from matplotlib import rc_context

from inputs import ROOT

# The upstream helpers use absolute imports and call load_dotenv on import.
# Only the calculation and rendering functions are needed for the fixed snapshot.
sys.path.insert(0, str(ROOT / "source" / "SQLMonitor"))
previous = os.environ.get("PYTHON_DOTENV_DISABLED")
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
try:
    from analysis.mcnemar import mcnemar_repair_sqlmonitor as repair
    from utils.latex_table_exporter import dataframe_to_latex
finally:
    sys.path.pop(0)
    if previous is None:
        del os.environ["PYTHON_DOTENV_DISABLED"]
    else:
        os.environ["PYTHON_DOTENV_DISABLED"] = previous


def generate_repair(out):
    outcomes = pd.read_csv(out / "paired_repair.csv").set_index(
        ["split", "pipeline", "idx"], verify_integrity=True)
    if (list(outcomes) != [*repair.METHODS, repair.DIN_GENTLE] or
            len(outcomes) != 392 or not outcomes.isin([0, 1]).all().all()):
        raise ValueError("Invalid paired repair outcomes")

    comparisons = repair.compare_methods(outcomes)
    ranks, friedman = repair.summarize_critical_difference(outcomes)
    for name, frame in (("table11", comparisons), ("repair_cd_average_ranks", ranks),
                        ("repair_friedman_summary", friedman)):
        frame.to_csv(out / f"{name}.csv", index=False, lineterminator="\n")

    # Match the SQLMonitor Critical Difference page's display precision.
    ranks["Mean rank"] = ranks["Mean rank"].map("{:.3f}".format)
    ranks["Success (%)"] = ranks["Success (%)"].map("{:.2f}".format)
    friedman["Friedman chi-square"] = friedman["Friedman chi-square"].map("{:.3f}".format)
    friedman["p-value"] = friedman["p-value"].map("{:.2e}".format)
    pairwise = repair.repair_mcnemar_table(outcomes, comparisons)
    tables = {
        "repair_cd_average_ranks": dataframe_to_latex(
            ranks, "Repair success and mean ranks on matched, initially incorrect Spider cases.",
            "tab:repair_cd_average_ranks", escape=True),
        "repair_friedman_summary": dataframe_to_latex(
            friedman, "Friedman omnibus test using matched pipeline cases as blocks. "
            "A Spider question can appear in several blocks.",
            "tab:repair_friedman_summary", escape=True),
        "table11": repair.repair_mcnemar_latex(pairwise, len(outcomes)),
    }
    for name, latex in tables.items():
        (out / f"{name}.tex").write_text(latex, encoding="utf8", newline="\n")

    with rc_context({"pdf.fonttype": 42}):
        success = repair.graph_repair_success(
            outcomes, comparisons, title=f"Repair success ({len(outcomes)} cases)")
        differences = repair.graph_pairwise_differences(comparisons, len(outcomes))
        for name, figure in (("fig-10-repair-success", success), ("repair_pairwise_mcnemar", differences)):
            figure.savefig(out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
