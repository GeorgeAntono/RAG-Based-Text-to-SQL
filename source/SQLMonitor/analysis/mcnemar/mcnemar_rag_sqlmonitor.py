#!/usr/bin/env python
"""
McNemar analysis for SQL Monitor outputs.

This is the SQL Monitor version of the McNemar scripts/notebook. It is
self-contained and reads the latest available CSVs from this repository's
outputs layout:

- outputs/naiverag/{dataset}/{split}/*.csv
- outputs/docrag_united_directories/{variant}/{dataset}/{split}/*.csv
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
import scipy.stats as ss
import scikit_posthocs as sp
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.gold_execution import exclude_gold_errors, read_analysis_csv
from utils.util_file import sort_files_by_date

load_dotenv()


DATASET = "SPIDER"

EXPERIMENT_LABELS = {
    "naiverag": "Naive RAG",
    "docrag": "DOCRAG",
    "docaug_desc": "Context-Level DOCRAG",
    "docaug_entity": "Entity-Level DOCRAG",
    "docaug_context_entity": "Both-Level DOCRAG",
    "ragfusion_entity": "Entity-Level RAG Fusion",
}

# Keep each pipeline's color fixed across metrics. Dark shades keep the
# directly labeled lines legible against a white page.
RETRIEVAL_COLORS = {
    "ragfusion_entity": "#0072B2",
    "docaug_context_entity": "#B34B00",
    "docaug_entity": "#007665",
    "docaug_desc": "#53235F",
    "docrag": "#AA4074",
    "naiverag": "#343434",
}

ANALYSIS_PAIRS = {
    "stepwise": [
        ("naiverag", "docrag"),
        ("docrag", "docaug_desc"),
        ("docrag", "docaug_entity"),
        ("docrag", "docaug_context_entity"),
        ("docaug_context_entity", "ragfusion_entity"),
    ],
    "docrag_variants": [
        ("docaug_desc", "docaug_context_entity"),
        ("docaug_desc", "docaug_entity"),
        ("docaug_entity", "docaug_context_entity"),
    ],
}

@dataclass(frozen=True)
class ExperimentRows:
    key: str
    rows: pd.DataFrame
    source_paths: tuple[Path, ...]
    excluded_false_positive_rows: int = 0


FALSE_POSITIVE_LABEL_PREFIXES = (
    "FP-A1",
    "FP-A2",
    "FP-A3",
    "FP-A4",
    "FP-A5",
    "FP-B2",
)


def get_output_root() -> Path:
    output_path = os.getenv("OUTPUT_PATH")

    if output_path:
        return Path(output_path)

    return Path.cwd() / "outputs"


def is_naive_experiment(experiment_key: str) -> bool:
    return experiment_key == "naiverag"


def get_experiment_label(experiment_key: str) -> str:
    return EXPERIMENT_LABELS.get(experiment_key, experiment_key)


def get_experiment_output_dir(experiment_key: str, split: str, dataset: str = DATASET) -> Path:
    root = get_output_root()

    if is_naive_experiment(experiment_key):
        return root / "naiverag" / dataset / split

    return root / "docrag_united_directories" / experiment_key / dataset / split


def find_latest_csv(output_dir: Path) -> Path:
    if not output_dir.exists():
        raise FileNotFoundError(f"Output directory does not exist: {output_dir}")

    sorted_names = sort_files_by_date(str(output_dir))

    for name in sorted_names:
        path = output_dir / name

        if path.is_file() and path.suffix.lower() == ".csv":
            return path

    raise FileNotFoundError(f"No timestamped CSV file found in: {output_dir}")


def is_false_positive_label(value) -> bool:
    if pd.isna(value):
        return False

    label = str(value).strip()

    if not label:
        return False

    return label.startswith(FALSE_POSITIVE_LABEL_PREFIXES)


def get_false_positive_keys(splits: tuple[str, ...] = ("DEV", "TEST")) -> set[tuple[str, int]]:
    """
    Reads the latest Naive RAG files and returns false-positive keys to remove
    from every experiment in McNemar analyses.
    """
    false_positive_keys = set()

    for split in splits:
        csv_path = find_latest_csv(get_experiment_output_dir("naiverag", split))
        df = read_analysis_csv(csv_path, usecols=lambda col: col in {"idx", "manual_error_label"})

        if "manual_error_label" not in df.columns:
            continue

        labelled = df[df["manual_error_label"].apply(is_false_positive_label)].copy()

        for idx in pd.to_numeric(labelled["idx"], errors="coerce").dropna().astype(int):
            false_positive_keys.add((split.upper(), int(idx)))

    return false_positive_keys


def parse_bool_or_int(value) -> int:
    if pd.isna(value):
        raise ValueError("Cannot parse NaN as binary value")

    text = str(value).strip().lower()

    if text in {"true", "1", "yes"}:
        return 1

    if text in {"false", "0", "no"}:
        return 0

    raise ValueError(f"Cannot parse binary value: {value}")


def get_top_k(experiment_key: str) -> int:
    if is_naive_experiment(experiment_key):
        return 5

    if experiment_key == "docrag":
        return 3

    if experiment_key == "ragfusion_entity":
        return 4

    return 18


def load_experiment_rows(experiment_key: str, splits: tuple[str, ...] = ("DEV", "TEST")) -> ExperimentRows:
    frames = []
    source_paths = []

    for split in splits:
        output_dir = get_experiment_output_dir(experiment_key, split)
        csv_path = find_latest_csv(output_dir)

        df = read_analysis_csv(csv_path)
        df["_split"] = split
        df["_experiment_key"] = experiment_key
        df["_source_csv"] = str(csv_path)

        frames.append(df)
        source_paths.append(csv_path)

    rows = pd.concat(frames, ignore_index=True)

    return ExperimentRows(
        key=experiment_key,
        rows=rows,
        source_paths=tuple(source_paths),
    )


def load_experiments_for_pairs(pairs: list[tuple[str, str]]) -> dict[str, ExperimentRows]:
    experiment_keys = []

    for left, right in pairs:
        if left not in experiment_keys:
            experiment_keys.append(left)
        if right not in experiment_keys:
            experiment_keys.append(right)

    return {
        experiment_key: load_experiment_rows(experiment_key)
        for experiment_key in experiment_keys
    }


def valid_rows(
    rows: pd.DataFrame,
    false_positive_keys: set[tuple[str, int]] | None = None,
) -> pd.DataFrame:
    out = exclude_gold_errors(rows, rows["_split"].str.upper())
    out["_idx_int"] = pd.to_numeric(out["idx"], errors="coerce")
    out = out[out["_idx_int"].notna()].copy()
    out["_idx_int"] = out["_idx_int"].astype(int)
    false_positive_keys = false_positive_keys or set()

    keep_mask = []

    for _, row in out.iterrows():
        split = str(row["_split"]).upper()
        idx = int(row["_idx_int"])
        keep_mask.append((split, idx) not in false_positive_keys)

    return out.loc[keep_mask].copy()


def build_execution_outcomes(
    rows: pd.DataFrame,
    false_positive_keys: set[tuple[str, int]] | None = None,
) -> dict[tuple[str, int], int]:
    outcomes = {}

    for _, row in valid_rows(rows, false_positive_keys=false_positive_keys).iterrows():
        split = str(row["_split"]).upper()
        idx = int(row["_idx_int"])

        error_bucket = str(row.get("error_bucket", "")).strip()
        correct = int(error_bucket == "No error")

        outcomes[(split, idx)] = correct

    return outcomes


def build_recall_outcomes(
    rows: pd.DataFrame,
    experiment_key: str,
    false_positive_keys: set[tuple[str, int]] | None = None,
) -> dict[tuple[str, int], int]:
    outcomes = {}

    for _, row in valid_rows(rows, false_positive_keys=false_positive_keys).iterrows():
        split = str(row["_split"]).upper()
        idx = int(row["_idx_int"])

        try:
            hit = parse_bool_or_int(row["retrieval_success"])
        except (KeyError, ValueError, TypeError):
            continue

        outcomes[(split, idx)] = hit

    return outcomes


def make_contingency_table(outcomes_1: dict, outcomes_2: dict) -> dict[str, int]:
    shared_keys = set(outcomes_1) & set(outcomes_2)

    table = {
        "total": len(shared_keys),
        "both_pass": 0,
        "only_1_pass": 0,
        "only_2_pass": 0,
        "both_fail": 0,
    }

    for key in shared_keys:
        left = outcomes_1[key]
        right = outcomes_2[key]

        if left == 1 and right == 1:
            table["both_pass"] += 1
        elif left == 1 and right == 0:
            table["only_1_pass"] += 1
        elif left == 0 and right == 1:
            table["only_2_pass"] += 1
        else:
            table["both_fail"] += 1

    return table


def mcnemar_test_from_table(
    table: dict[str, int], *, continuity_correction: bool = True, exact: bool = False
) -> dict[str, float | int | bool]:
    """Return McNemar results, with an optional exact binomial p-value."""
    b = table["only_1_pass"]
    c = table["only_2_pass"]

    if b + c == 0:
        chi2_stat = 0.0
        p_value = 1.0
        odds_ratio = math.inf
    else:
        difference = abs(b - c) - int(continuity_correction)
        chi2_stat = difference ** 2 / (b + c)
        # chi-square survival function for df=1.
        p_value = math.erfc(math.sqrt(chi2_stat / 2))
        if exact:
            p_value = ss.binomtest(b, n=b + c, p=0.5).pvalue
        odds_ratio = b / c if c else math.inf

    return {
        "chi2": chi2_stat,
        "p_value": p_value,
        "odds_ratio": odds_ratio,
        "significant": p_value < 0.05,
        "discordant_1": b,
        "discordant_2": c,
    }


def compute_summary(
    rows: pd.DataFrame,
    experiment_key: str,
    false_positive_keys: set[tuple[str, int]] | None = None,
) -> dict[str, float | int]:
    recall_outcomes = build_recall_outcomes(
        rows,
        experiment_key,
        false_positive_keys=false_positive_keys,
    )
    exec_outcomes = build_execution_outcomes(
        rows,
        false_positive_keys=false_positive_keys,
    )

    recall_hits = sum(recall_outcomes.values())
    exec_hits = sum(exec_outcomes.values())

    return {
        "top_k": get_top_k(experiment_key),
        "recall_hits": recall_hits,
        "recall_total": len(recall_outcomes),
        "recall_rate": 100 * recall_hits / len(recall_outcomes) if recall_outcomes else 0.0,
        "exec_hits": exec_hits,
        "exec_total": len(exec_outcomes),
        "exec_rate": 100 * exec_hits / len(exec_outcomes) if exec_outcomes else 0.0,
    }


def latex_float(value, decimals: int = 4) -> str:
    if value == math.inf:
        return r"$\infty$"

    return f"{value:.{decimals}f}"


def generate_latex_performance_summary_table(summary_stats: dict, approach_order: list[str], caption: str, label: str) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Approach & Recall Metric & Recall & Execution Accuracy & Valid Exec. N \\",
        r"\midrule",
    ]

    for experiment_key in approach_order:
        if experiment_key not in summary_stats:
            continue

        stats = summary_stats[experiment_key]
        approach_label = get_experiment_label(experiment_key)
        recall_metric = f"Recall@{stats['top_k']}"
        recall_str = (
            f"{stats['recall_hits']}/{stats['recall_total']} "
            f"({stats['recall_rate']:.2f}\\%)"
        )
        exec_str = (
            f"{stats['exec_hits']}/{stats['exec_total']} "
            f"({stats['exec_rate']:.2f}\\%)"
        )

        lines.append(
            f"{approach_label} & {recall_metric} & {recall_str} & {exec_str} & {stats['exec_total']} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\end{table}",
    ])

    return "\n".join(lines)


def generate_latex_mcnemar_table(results: dict, pairs: list[tuple[str, str]], caption: str, label: str) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Comparison & Metric & $\chi^2$ & $p$ & Sig. \\",
        r"\midrule",
    ]

    for left_key, right_key in pairs:
        result = results.get((left_key, right_key))

        if result is None:
            continue

        comparison = (
            f"{get_experiment_label(left_key)} "
            r"$\rightarrow$ "
            f"{get_experiment_label(right_key)}"
        )

        recall_test = result.get("mcnemar_recall")

        if recall_test is not None:
            lines.append(
                f"{comparison} "
                f"& Complete Recall "
                f"& {recall_test['chi2']:.4f} "
                f"& {recall_test['p_value']:.5f} "
                f"& {'Yes' if recall_test['significant'] else 'No'} \\\\"
            )

        exec_test = result.get("mcnemar_exec")

        if exec_test is not None:
            lines.append(
                f"{comparison} "
                f"& Execution "
                f"& {exec_test['chi2']:.4f} "
                f"& {exec_test['p_value']:.5f} "
                f"& {'Yes' if exec_test['significant'] else 'No'} \\\\"
            )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\end{table}",
    ])

    return "\n".join(lines)


def critical_difference_results_to_df(cd_results: dict | None) -> pd.DataFrame:
    if cd_results is None:
        return pd.DataFrame()

    rows = []

    for rank_order, (experiment_key, avg_rank) in enumerate(cd_results["avg_ranks"].items(), start=1):
        rows.append({
            "experiment": experiment_key,
            "Approach": get_experiment_label(experiment_key),
            "Avg. Rank": round(float(avg_rank), 3),
            "Rank Order": rank_order,
        })

    return pd.DataFrame(rows)


def friedman_summary_to_df(cd_results_by_metric: dict[str, dict | None]) -> pd.DataFrame:
    metric_labels = {
        "complete_recall": "Complete Recall",
        "execution": "Execution",
    }
    rows = []

    for metric_name, cd_results in cd_results_by_metric.items():
        if cd_results is None:
            continue

        rows.append({
            "Metric": metric_labels.get(metric_name, metric_name),
            "Shared N": cd_results["n_queries"],
            "Methods": cd_results["n_methods"],
            "Friedman chi-square": round(float(cd_results["friedman_statistic"]), 4),
            "p-value": round(float(cd_results["friedman_pvalue"]), 5),
        })

    return pd.DataFrame(rows)


def generate_latex_critical_difference_table(cd_results: dict | None, caption: str, label: str) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Approach & Avg. Rank & Rank Order \\",
        r"\midrule",
    ]

    if cd_results is not None:
        for rank_order, (experiment_key, avg_rank) in enumerate(cd_results["avg_ranks"].items(), start=1):
            lines.append(
                f"{get_experiment_label(experiment_key)} & {avg_rank:.3f} & {rank_order} \\\\"
            )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\end{table}",
    ])

    return "\n".join(lines)


def generate_latex_friedman_summary_table(cd_results_by_metric: dict[str, dict | None], caption: str, label: str) -> str:
    metric_labels = {
        "complete_recall": "Complete Recall",
        "execution": "Execution",
    }
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Metric & Shared N & Methods & Friedman $\chi^2$ & $p$ \\",
        r"\midrule",
    ]

    for metric_name, cd_results in cd_results_by_metric.items():
        if cd_results is None:
            continue

        lines.append(
            f"{metric_labels.get(metric_name, metric_name)} "
            f"& {cd_results['n_queries']} "
            f"& {cd_results['n_methods']} "
            f"& {cd_results['friedman_statistic']:.4f} "
            f"& {cd_results['friedman_pvalue']:.5f} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\end{table}",
    ])

    return "\n".join(lines)


def run_mcnemar_analysis(
    pairs: list[tuple[str, str]],
    title: str,
    verbose: bool = True,
    exclude_false_positives: bool = True,
) -> tuple[dict, dict, dict]:
    experiments = load_experiments_for_pairs(pairs)
    false_positive_keys = get_false_positive_keys() if exclude_false_positives else set()

    if false_positive_keys:
        experiments = {
            key: ExperimentRows(
                key=experiment.key,
                rows=experiment.rows,
                source_paths=experiment.source_paths,
                excluded_false_positive_rows=int(
                    experiment.rows.apply(
                        lambda row: (
                            str(row.get("_split", "")).upper(),
                            int(row["idx"]) if pd.notna(row.get("idx")) else -1,
                        ) in false_positive_keys,
                        axis=1,
                    ).sum()
                ),
            )
            for key, experiment in experiments.items()
        }

    if verbose:
        print("\n" + "=" * 90)
        print(title)
        print("=" * 90)

        for experiment_key, experiment in experiments.items():
            print(f"\n{get_experiment_label(experiment_key)}")
            for path in experiment.source_paths:
                print(f"  {path}")
            if false_positive_keys:
                print(f"  false positives excluded: {experiment.excluded_false_positive_rows}")

    summary_stats = {
        key: compute_summary(experiment.rows, key, false_positive_keys=false_positive_keys)
        for key, experiment in experiments.items()
    }

    results = {}

    for left_key, right_key in pairs:
        left = experiments[left_key]
        right = experiments[right_key]

        left_recall = build_recall_outcomes(
            left.rows,
            left_key,
            false_positive_keys=false_positive_keys,
        )
        right_recall = build_recall_outcomes(
            right.rows,
            right_key,
            false_positive_keys=false_positive_keys,
        )
        recall_table = make_contingency_table(left_recall, right_recall)
        recall_test = mcnemar_test_from_table(recall_table)

        left_exec = build_execution_outcomes(
            left.rows,
            false_positive_keys=false_positive_keys,
        )
        right_exec = build_execution_outcomes(
            right.rows,
            false_positive_keys=false_positive_keys,
        )
        exec_table = make_contingency_table(left_exec, right_exec)
        exec_test = mcnemar_test_from_table(exec_table)

        results[(left_key, right_key)] = {
            "recall_table": recall_table,
            "mcnemar_recall": recall_test,
            "exec_table": exec_table,
            "mcnemar_exec": exec_test,
        }

    return experiments, summary_stats, results


def build_metric_matrix(
    experiments: dict[str, ExperimentRows],
    metric_name: str,
    approach_order: list[str],
    false_positive_keys: set[tuple[str, int]] | None = None,
) -> pd.DataFrame:
    metric_outcomes = {}

    for experiment_key in approach_order:
        if experiment_key not in experiments:
            continue

        if metric_name == "complete_recall":
            metric_outcomes[experiment_key] = build_recall_outcomes(
                experiments[experiment_key].rows,
                experiment_key,
                false_positive_keys=false_positive_keys,
            )
        elif metric_name == "execution":
            metric_outcomes[experiment_key] = build_execution_outcomes(
                experiments[experiment_key].rows,
                false_positive_keys=false_positive_keys,
            )
        else:
            raise ValueError("metric_name must be either 'complete_recall' or 'execution'")

    shared_keys = None

    for outcomes in metric_outcomes.values():
        if shared_keys is None:
            shared_keys = set(outcomes)
        else:
            shared_keys &= set(outcomes)

    if not shared_keys:
        return pd.DataFrame()

    shared_keys = sorted(shared_keys)

    return pd.DataFrame(
        {
            experiment_key: [outcomes[key] for key in shared_keys]
            for experiment_key, outcomes in metric_outcomes.items()
        },
        index=pd.MultiIndex.from_tuples(shared_keys, names=["split", "idx"]),
    )


def compute_critical_difference_results(
    experiments: dict[str, ExperimentRows],
    metric_name: str,
    approach_order: list[str],
    false_positive_keys: set[tuple[str, int]] | None = None,
) -> dict | None:
    df_wide = build_metric_matrix(
        experiments=experiments,
        metric_name=metric_name,
        approach_order=approach_order,
        false_positive_keys=false_positive_keys,
    )

    if df_wide.empty or df_wide.shape[1] < 2:
        return None

    arrays = [
        df_wide[col].values
        for col in df_wide.columns
    ]
    friedman = ss.friedmanchisquare(*arrays)

    ranks_per_query = df_wide.rank(axis=1, ascending=False, method="average")
    avg_ranks = ranks_per_query.mean(axis=0).sort_values()

    pvals = sp.posthoc_conover_friedman(
        df_wide.reset_index(drop=True),
        p_adjust="holm",
    )
    pvals.index = df_wide.columns
    pvals.columns = df_wide.columns

    return {
        "df_wide": df_wide,
        "ranks_per_query": ranks_per_query,
        "avg_ranks": avg_ranks,
        "pvals": pvals,
        "friedman_statistic": friedman.statistic,
        "friedman_pvalue": friedman.pvalue,
        "n_queries": df_wide.shape[0],
        "n_methods": df_wide.shape[1],
    }


def pairwise_mcnemar_pvalues(outcomes: pd.DataFrame) -> pd.DataFrame:
    """Return Bonferroni-adjusted p-values for all pairs of methods."""
    methods = outcomes.columns
    outcomes_by_method = outcomes.to_dict()
    n_comparisons = math.comb(len(methods), 2)
    pvalues = pd.DataFrame(1.0, index=methods, columns=methods)

    for left, right in combinations(methods, 2):
        table = make_contingency_table(outcomes_by_method[left], outcomes_by_method[right])
        test = mcnemar_test_from_table(table, continuity_correction=False)
        adjusted_pvalue = min(1.0, test["p_value"] * n_comparisons)
        pvalues.loc[left, right] = adjusted_pvalue
        pvalues.loc[right, left] = adjusted_pvalue

    return pvalues


def plot_critical_difference_diagram(
    cd_results: dict | None, title: str | None = None, *, font_size: int = 18
) -> Figure | None:
    if cd_results is None:
        return None

    outcomes = cd_results["df_wide"]
    success_rates = outcomes.mean()
    labels = [
        f"{get_experiment_label(experiment_key).replace('-Level ', ' ')} ({rate:.3f})"
        for experiment_key, rate in success_rates.items()
    ]
    success_rates.index = labels
    # Align the Holm-adjusted Conover results before applying display labels.
    pvalues = cd_results["pvals"].loc[outcomes.columns, outcomes.columns].copy()
    pvalues.index = pvalues.columns = labels

    fig = Figure(figsize=(max(11, 0.5 * font_size), 3.25), dpi=180)
    ax = fig.subplots()

    if title:
        ax.set_title(title, pad=12, fontsize=font_size + 3)

    # The plotting helper sorts positions in ascending order.
    artists = sp.critical_difference_diagram(
        -success_rates,
        pvalues,
        ax=ax,
        label_fmt_left="{label}",
        label_fmt_right="{label}",
        color_palette={
            label: RETRIEVAL_COLORS[key]
            for key, label in zip(outcomes.columns, labels)
        },
        label_props={"fontsize": max(6, font_size - 7)},
        marker_props={"clip_on": False},
    )

    for label, elbow in zip(artists["labels"], artists["elbows"]):
        if label.get_ha() == "right":
            edge, label_position = -1.0, -1.015
        else:
            edge, label_position = 0.0, 0.015
        label.set_x(label_position)
        elbow.set_xdata([edge, *elbow.get_xdata()[1:]])

    ticks = [value / 5 for value in range(5, -1, -1)]
    ax.set_xticks([-value for value in ticks], [f"{value:.1f}" for value in ticks])
    ax.set_xlim(-1, 0)
    ax.xaxis.set_label_position("top")
    #ax.set_xlabel("Success Rate", fontsize=font_size)
    ax.tick_params(axis="x", labelsize=max(6, font_size - 9))
    fig.tight_layout()

    return fig


def summary_stats_to_df(summary_stats: dict, approach_order: list[str]) -> pd.DataFrame:
    rows = []

    for experiment_key in approach_order:
        if experiment_key not in summary_stats:
            continue

        stats = summary_stats[experiment_key]
        rows.append({
            "experiment": experiment_key,
            "Approach": get_experiment_label(experiment_key),
            "Recall Metric": f"Recall@{stats['top_k']}",
            "Recall Hits": stats["recall_hits"],
            "Recall Total": stats["recall_total"],
            "Recall Rate (%)": round(stats["recall_rate"], 2),
            "Execution Hits": stats["exec_hits"],
            "Execution Total": stats["exec_total"],
            "Execution Accuracy (%)": round(stats["exec_rate"], 2),
        })

    return pd.DataFrame(rows)


def mcnemar_results_to_df(results: dict, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    rows = []

    for left_key, right_key in pairs:
        result = results.get((left_key, right_key))

        if result is None:
            continue

        comparison = f"{get_experiment_label(left_key)} -> {get_experiment_label(right_key)}"

        for metric_label, table_key, test_key in [
            ("Recall", "recall_table", "mcnemar_recall"),
            ("Execution", "exec_table", "mcnemar_exec"),
        ]:
            table = result[table_key]
            test = result[test_key]
            rows.append({
                "comparison_key": f"{left_key}__{right_key}",
                "Comparison": comparison,
                "Metric": metric_label,
                "Shared Total": table["total"],
                "Both Pass": table["both_pass"],
                "Only Left Pass (b)": table["only_1_pass"],
                "Only Right Pass (c)": table["only_2_pass"],
                "Both Fail": table["both_fail"],
                "Chi-square": round(test["chi2"], 4),
                "p-value": round(test["p_value"], 5),
                "Odds Ratio": "inf" if test["odds_ratio"] == math.inf else round(test["odds_ratio"], 4),
                "Significant": "Yes" if test["significant"] else "No",
            })

    return pd.DataFrame(rows)


def get_analysis_artifacts(
    analysis_name: str,
    exclude_false_positives: bool = True,
):
    if analysis_name not in ANALYSIS_PAIRS:
        raise KeyError(f"Unknown analysis: {analysis_name}")

    pairs = ANALYSIS_PAIRS[analysis_name]
    title = analysis_name.replace("_", " ").title()
    experiments, summary_stats, results = run_mcnemar_analysis(
        pairs=pairs,
        title=title,
        verbose=False,
        exclude_false_positives=exclude_false_positives,
    )
    false_positive_keys = get_false_positive_keys() if exclude_false_positives else set()

    approach_order = []
    for left_key, right_key in pairs:
        if left_key not in approach_order:
            approach_order.append(left_key)
        if right_key not in approach_order:
            approach_order.append(right_key)

    performance_latex = generate_latex_performance_summary_table(
        summary_stats=summary_stats,
        approach_order=approach_order,
        caption=(
            f"Performance summary for {title.lower()} across pooled DEV and TEST splits. "
            "Recall is reported at the method-specific cutoff, and metrics are computed "
            "after applying the configured exclusions."
        ),
        label=f"tab:{analysis_name}_performance_summary",
    )

    mcnemar_latex = generate_latex_mcnemar_table(
        results=results,
        pairs=pairs,
        caption=f"McNemar test results for {title.lower()} across retrieval and execution metrics.",
        label=f"tab:{analysis_name}_mcnemar_results",
    )

    cd_results_by_metric = {
        "complete_recall": compute_critical_difference_results(
            experiments=experiments,
            metric_name="complete_recall",
            approach_order=approach_order,
            false_positive_keys=false_positive_keys,
        ),
        "execution": compute_critical_difference_results(
            experiments=experiments,
            metric_name="execution",
            approach_order=approach_order,
            false_positive_keys=false_positive_keys,
        ),
    }

    cd_recall_latex = generate_latex_critical_difference_table(
        cd_results=cd_results_by_metric["complete_recall"],
        caption=(
            f"Average-rank results for Critical Difference analysis on complete recall "
            f"for {title.lower()} across pooled DEV and TEST splits."
        ),
        label=f"tab:{analysis_name}_cd_complete_recall_avg_ranks",
    )

    cd_execution_latex = generate_latex_critical_difference_table(
        cd_results=cd_results_by_metric["execution"],
        caption=(
            f"Average-rank results for Critical Difference analysis on execution accuracy "
            f"for {title.lower()} across pooled DEV and TEST splits."
        ),
        label=f"tab:{analysis_name}_cd_execution_avg_ranks",
    )

    friedman_latex = generate_latex_friedman_summary_table(
        cd_results_by_metric=cd_results_by_metric,
        caption=(
            f"Friedman test summary for Critical Difference analysis for {title.lower()} "
            "across pooled DEV and TEST splits."
        ),
        label=f"tab:{analysis_name}_friedman_cd_summary",
    )

    return {
        "analysis_name": analysis_name,
        "title": title,
        "pairs": pairs,
        "experiments": experiments,
        "summary_stats": summary_stats,
        "results": results,
        "approach_order": approach_order,
        "summary_df": summary_stats_to_df(summary_stats, approach_order),
        "mcnemar_df": mcnemar_results_to_df(results, pairs),
        "performance_latex": performance_latex,
        "mcnemar_latex": mcnemar_latex,
        "cd_results_by_metric": cd_results_by_metric,
        "cd_recall_df": critical_difference_results_to_df(cd_results_by_metric["complete_recall"]),
        "cd_execution_df": critical_difference_results_to_df(cd_results_by_metric["execution"]),
        "friedman_df": friedman_summary_to_df(cd_results_by_metric),
        "cd_recall_latex": cd_recall_latex,
        "cd_execution_latex": cd_execution_latex,
        "friedman_latex": friedman_latex,
        "exclude_false_positives": exclude_false_positives,
        "excluded_false_positive_keys": false_positive_keys,
    }


def print_summary(summary_stats: dict, approach_order: list[str]) -> None:
    print("\nPerformance summary")

    for experiment_key in approach_order:
        if experiment_key not in summary_stats:
            continue

        stats = summary_stats[experiment_key]
        print(
            f"  {get_experiment_label(experiment_key)}: "
            f"Recall@{stats['top_k']} {stats['recall_hits']}/{stats['recall_total']} "
            f"({stats['recall_rate']:.2f}%), "
            f"Execution {stats['exec_hits']}/{stats['exec_total']} "
            f"({stats['exec_rate']:.2f}%)"
        )


def print_mcnemar_results(results: dict, pairs: list[tuple[str, str]]) -> None:
    print("\nMcNemar results")

    for left_key, right_key in pairs:
        result = results[(left_key, right_key)]
        comparison = f"{get_experiment_label(left_key)} -> {get_experiment_label(right_key)}"

        print(f"\n  {comparison}")

        for metric_label, table_key, test_key in [
            ("Recall", "recall_table", "mcnemar_recall"),
            ("Execution", "exec_table", "mcnemar_exec"),
        ]:
            table = result[table_key]
            test = result[test_key]
            print(
                f"    {metric_label}: total={table['total']}, "
                f"b={test['discordant_1']}, c={test['discordant_2']}, "
                f"chi2={test['chi2']:.4f}, p={test['p_value']:.5f}, "
                f"odds={latex_float(test['odds_ratio'])}, "
                f"significant={'Yes' if test['significant'] else 'No'}"
            )


def main() -> None:
    for analysis_name, pairs in ANALYSIS_PAIRS.items():
        title = analysis_name.replace("_", " ").title()
        _, summary_stats, results = run_mcnemar_analysis(pairs, title)

        approach_order = []
        for left_key, right_key in pairs:
            if left_key not in approach_order:
                approach_order.append(left_key)
            if right_key not in approach_order:
                approach_order.append(right_key)

        print_summary(summary_stats, approach_order)
        print_mcnemar_results(results, pairs)

        print("\nPerformance Summary LaTeX Table\n")
        print(
            generate_latex_performance_summary_table(
                summary_stats=summary_stats,
                approach_order=approach_order,
                caption=(
                    f"Performance summary for {title.lower()} across pooled DEV and TEST splits. "
                    "Recall is reported at the method-specific cutoff, and metrics are computed "
                    "after applying the configured exclusions."
                ),
                label=f"tab:{analysis_name}_performance_summary",
            )
        )

        print("\nMcNemar LaTeX Table\n")
        print(
            generate_latex_mcnemar_table(
                results=results,
                pairs=pairs,
                caption=f"McNemar test results for {title.lower()} across retrieval and execution metrics.",
                label=f"tab:{analysis_name}_mcnemar_results",
            )
        )


if __name__ == "__main__":
    main()
