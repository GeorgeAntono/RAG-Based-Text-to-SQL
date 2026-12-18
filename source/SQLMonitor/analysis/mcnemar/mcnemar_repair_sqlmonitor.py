"""Verify the Spider repair cohort, run paired tests, and write vector PDF figures.

Run from the repository root with ``python -m analysis.mcnemar.mcnemar_repair_sqlmonitor``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import accumulate, combinations
from pathlib import Path

import pandas as pd
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from scipy.stats import friedmanchisquare

from analysis.mcnemar.critical_difference_fawaz import graph_success_rates
from analysis.mcnemar.mcnemar_rag_sqlmonitor import (
    DATASET,
    EXPERIMENT_LABELS,
    find_latest_csv,
    get_output_root,
    make_contingency_table,
    mcnemar_test_from_table,
)
from utils.gold_execution import read_analysis_csv
from utils.latex_table_exporter import dataframe_to_latex

SPLITS = ("DEV", "TEST")
PIPELINES = tuple(pipeline for pipeline in EXPERIMENT_LABELS if pipeline != "naiverag")
DIN_GENTLE = "DIN-SQL Gentle"
METHODS = ("DIN-SQL Generic", "ScriptSmith", "RIR")
DIRECTORY_METHODS = {
    "dinsql": (METHODS[0], DIN_GENTLE),
    "scriptsmith": (METHODS[1],),
    "risr": (METHODS[2],),
}
INITIAL_COLUMNS = ["db_id", "question", "reference_sql", "initial_sql", "initial_error_bucket"]
REPAIR_COLUMNS = ["idx", "dataset", "split", "rag_type", "method", *INITIAL_COLUMNS,
                  "initial_error", "correct_after"]


def verify_initial_queries(
    expected: pd.DataFrame, observed: pd.DataFrame, source: Path
) -> None:
    if not expected.index.equals(observed.index):
        missing = expected.index.difference(observed.index).tolist()
        extra = observed.index.difference(expected.index).tolist()
        raise ValueError(f"{source}: mismatched case IDs, missing {missing[:5]}, extra {extra[:5]}")
    differences = expected.ne(observed).any(axis=1)
    if differences.any():
        ids = differences.index[differences].tolist()
        raise ValueError(f"{source}: initial query or label differs for IDs {ids[:5]}")


def load_repair_outcomes(output_root: Path) -> pd.DataFrame:
    """Return one verified row per split, pipeline, and initially incorrect query."""
    grouped_outcomes = {}
    for split in SPLITS:
        for pipeline in PIPELINES:
            method_rows = {}
            for directory, expected_methods in DIRECTORY_METHODS.items():
                source = find_latest_csv(
                    output_root / "error_repair_classified" / directory / DATASET / split / pipeline
                )
                rows = read_analysis_csv(source, usecols=REPAIR_COLUMNS, keep_default_na=False)
                rows["method"] = rows["method"].replace({"RISR": "RIR"})
                actual_context = set(rows[["dataset", "split", "rag_type"]].itertuples(index=False, name=None))
                if actual_context != {(DATASET, split, pipeline)} or set(rows["method"]) != set(expected_methods):
                    raise ValueError(f"{source}: unexpected dataset, split, pipeline, or method")
                if not rows["correct_after"].astype(str).isin(["0", "1"]).all():
                    raise ValueError(f"{source}: repair outcomes must be recorded as 0 or 1")
                if rows.duplicated(["method", "idx"]).any():
                    raise ValueError(f"{source}: duplicate repair outcomes for a method and question")
                for method, group in rows.groupby("method", sort=False):
                    method_rows[method] = group.set_index("idx").sort_index()

            initial = method_rows[METHODS[0]][INITIAL_COLUMNS + ["initial_error"]]
            for method, rows in method_rows.items():
                verify_initial_queries(initial, rows[initial.columns], Path(f"{split}/{pipeline}/{method}"))

            source = find_latest_csv(output_root / "docrag_united_directories" / pipeline / DATASET / split)
            generation_columns = {
                "generated_sql": "initial_sql",
                "error_bucket": "initial_error_bucket",
            }
            baseline_fields = ["idx", "db_id", "question", "reference_sql", *generation_columns]
            baseline = read_analysis_csv(source, usecols=baseline_fields, keep_default_na=False)
            if baseline["idx"].duplicated().any():
                raise ValueError(f"{source}: duplicate generation outcomes for a question")
            baseline = baseline.set_index("idx").rename(columns=generation_columns)
            baseline = baseline.loc[baseline.index.intersection(initial.index)].sort_index()
            verify_initial_queries(initial[INITIAL_COLUMNS], baseline[INITIAL_COLUMNS], source)
            initial_status = baseline["initial_error_bucket"].str.strip().str.lower()
            if initial_status.isin(["", "no error", "no_error"]).any():
                raise ValueError(f"{source}: repair cohort contains a correct or unclassified query")

            grouped_outcomes[split, pipeline] = pd.DataFrame({
                method: rows["correct_after"].astype(int) for method, rows in method_rows.items()
            })

    return pd.concat(grouped_outcomes, names=["split", "pipeline", "idx"])[[*METHODS, DIN_GENTLE]]


def holm_adjust(pvalues: pd.Series) -> pd.Series:
    ordered = pvalues.sort_values()
    adjusted = accumulate(
        (min(1.0, count * pvalue) for count, pvalue in zip(range(len(ordered), 0, -1), ordered)),
        max,
    )
    return pd.Series(list(adjusted), index=ordered.index).reindex(pvalues.index)


def question_sign_flip_pvalue(first: pd.Series, second: pd.Series) -> float:
    question_differences = (second - first).groupby(level=["split", "idx"]).sum()
    signed_totals = Counter({0: 1})
    for difference in question_differences[question_differences != 0]:
        updated = Counter()
        for total, count in signed_totals.items():
            updated[total + difference] += count
            updated[total - difference] += count
        signed_totals = updated
    observed = abs(question_differences.sum())
    return sum(count for total, count in signed_totals.items() if abs(total) >= observed) / sum(
        signed_totals.values()
    )


def compare_methods(outcomes: pd.DataFrame) -> pd.DataFrame:
    by_method = outcomes.to_dict()
    results = []
    for first, second in combinations(METHODS, 2):
        table = make_contingency_table(by_method[first], by_method[second])
        first_only, second_only = table["only_1_pass"], table["only_2_pass"]
        test = mcnemar_test_from_table(table, continuity_correction=True, exact=True)
        results.append({
            "first": first,
            "second": second,
            "first_only": first_only,
            "second_only": second_only,
            "difference": (second_only - first_only) / table["total"],
            "chi2": test["chi2"],
            "exact_p": test["p_value"],
            "question_p": question_sign_flip_pvalue(outcomes[first], outcomes[second]),
        })
    comparisons = pd.DataFrame(results)
    comparisons["holm_p"] = holm_adjust(comparisons["exact_p"])
    comparisons["question_holm_p"] = holm_adjust(comparisons["question_p"])
    return comparisons


def repair_mcnemar_table(outcomes: pd.DataFrame, comparisons: pd.DataFrame) -> pd.DataFrame:
    """Present each comparison in the paper's order, with rates in matching order."""
    names = {"DIN-SQL Generic": "SCR-Generic", "ScriptSmith": "FDR", "RIR": "RIR"}
    rates = outcomes.mean()
    rows = []
    for pair in comparisons.iloc[::-1].itertuples(index=False):
        a, b = pair.second, pair.first
        rows.append({
            "Comparison": f"{names[a]} vs. {names[b]}",
            "Correction rates": f"{rates[a]:.2%} vs. {rates[b]:.2%}",
            "χ²": f"{pair.chi2:.4f}",
            "Holm p": f"{pair.holm_p:.2e}",
            "Sig.": "Yes" if pair.holm_p < 0.05 else "No",
        })
    return pd.DataFrame(rows)


def repair_mcnemar_latex(table: pd.DataFrame, case_count: int) -> str:
    def format_p(value: str) -> str:
        mantissa, exponent = value.split("e")
        return rf"${mantissa}\times 10^{{{int(exponent)}}}$"

    latex = table.rename(columns={"χ²": r"$\chi^2$", "Holm p": r"$p_{\mathrm{Holm}}$"})
    latex["Correction rates"] = latex["Correction rates"].str.replace("%", r"\%", regex=False)
    latex[r"$p_{\mathrm{Holm}}$"] = table["Holm p"].map(format_p)
    return dataframe_to_latex(
        latex,
        f"Pairwise McNemar tests for repair success on {case_count} matched cases. "
        r"The $\chi^2$ statistics include a continuity correction. Significance is based "
        r"on two-sided exact $p$-values adjusted by Holm's method ($\alpha=0.05$).",
        "tab:repair_pairwise_mcnemar", column_format="lcrcc",
    )


def summarize_critical_difference(outcomes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    paired = outcomes[list(METHODS)]
    mean_ranks = paired.rank(axis=1, ascending=False, method="average").mean().sort_values(kind="stable")
    repairs = paired.sum().reindex(mean_ranks.index)
    ranks = pd.DataFrame({
        "Method": mean_ranks.index,
        "Mean rank": mean_ranks.to_numpy(),
        "Repaired": repairs.to_numpy(),
        "Cases": len(paired),
        "Success (%)": 100 * repairs.to_numpy() / len(paired),
    })
    # Friedman is undefined when all methods tie in every case.
    statistic, pvalue = float("nan"), float("nan")
    if paired.nunique(axis=1).gt(1).any():
        statistic, pvalue = friedmanchisquare(*paired.to_numpy().T)
    omnibus = pd.DataFrame([{
        "Cases": len(paired),
        "Questions": paired.index.droplevel("pipeline").nunique(),
        "Methods": len(METHODS),
        "Friedman chi-square": statistic,
        "df": len(METHODS) - 1,
        "p-value": pvalue,
    }])
    return ranks, omnibus


def graph_repair_success(
    outcomes: pd.DataFrame, comparisons: pd.DataFrame, *, font_size: float = 10,
    title: str | None = None,
) -> Figure:
    pvalues = pd.DataFrame(1.0, index=list(METHODS), columns=list(METHODS))
    for row in comparisons.itertuples(index=False):
        pvalues.loc[row.first, row.second] = pvalues.loc[row.second, row.first] = row.holm_p
    labels = {"DIN-SQL Generic": "SCR", "ScriptSmith": "FDR"}
    return graph_success_rates(
        outcomes[list(METHODS)].rename(columns=labels), "Success rate", font_size=font_size,
        title=title, adjusted_pvalues=pvalues.rename(index=labels, columns=labels),
    )


def graph_pairwise_differences(comparisons: pd.DataFrame, case_count: int) -> Figure:
    fig = Figure(figsize=(7.8, 3.1), layout="constrained")
    ax = fig.subplots()
    positions = range(len(comparisons))
    ax.barh(positions, comparisons["difference"], height=0.46, color="#34698c")
    for position, row in zip(positions, comparisons.itertuples(index=False)):
        offset = 5 if row.difference >= 0 else -5
        ax.annotate(
            f"{row.difference * 100:+.2f} pp\nHolm p = {row.holm_p:.2e}",
            (row.difference, position), xytext=(offset, 0), textcoords="offset points",
            ha="left" if offset > 0 else "right", va="center", fontsize=9,
        )
    labels = [f"{row.second} vs\n{row.first}" for row in comparisons.itertuples(index=False)]
    ax.set_yticks(positions, labels)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.invert_yaxis()
    minimum = comparisons["difference"].min()
    ax.set_xlim(minimum - 0.23 if minimum < 0 else 0,
                max(0, comparisons["difference"].max() + 0.23))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0, symbol=""))
    ax.set_xlabel("Difference in repair success (percentage points)")
    ax.set_title(f"Pairwise repair comparisons ({case_count} cases)", loc="left", pad=10)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dedede", linewidth=0.6)
    ax.axvline(0, color="#777777", linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    return fig


def write_figures(outcomes: pd.DataFrame, comparisons: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with rc_context({"pdf.fonttype": 42}):
        success_figure = graph_repair_success(
            outcomes, comparisons, title=f"Repair success ({len(outcomes)} cases)",
        )
        pairwise_figure = graph_pairwise_differences(comparisons, len(outcomes))
        for figure, name in (
            (success_figure, "repair_success_fawaz.pdf"),
            (pairwise_figure, "repair_pairwise_mcnemar.pdf"),
        ):
            path = output_dir / name
            figure.savefig(path)
            print(path.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=get_output_root())
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/repair_mcnemar"))
    args = parser.parse_args()

    outcomes = load_repair_outcomes(args.data_root)
    comparisons = compare_methods(outcomes)
    split = outcomes.index.get_level_values("split")
    questions = outcomes.index.droplevel("pipeline").nunique()
    print(f"Verified {len(outcomes)} paired cases ({questions} questions).")
    print("Method                  DEV       TEST      Overall")
    for method in outcomes.columns:
        values = [outcomes.loc[split == name, method] for name in SPLITS] + [outcomes[method]]
        counts = "   ".join(f"{result.sum():>3}/{len(result):<3}" for result in values)
        print(f"{method:<21} {counts} ({values[-1].mean():.2%})")
    print("\nTwo-sided exact McNemar tests with Holm correction")
    print(comparisons.to_string(index=False, float_format=lambda value: f"{value:.5g}"))
    print("question_holm_p uses joint sign flips across pipelines for each question.\n")
    write_figures(outcomes, comparisons, args.output_dir)


if __name__ == "__main__":
    main()
