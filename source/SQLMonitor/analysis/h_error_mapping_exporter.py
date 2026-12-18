from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from utils.latex_table_exporter import available_metric_specs, build_grouped_summary_table


# ---------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------

H_ERROR_EXPERIMENT_ORDER = [
    "Naive RAG",
    "DOCRAG",
    "DOCRAG with Context Augmentation",
    "DOCRAG with Entity Augmentation",
    "DOCRAG with Context and Entity Augmentation",
    "Entity Level RAG Fusion",
]

H_ERROR_EXPERIMENT_DISPLAY = {
    "Naive RAG": "RAG",
    "DOCRAG": "DOCRAG",
    "DOCRAG with Context Augmentation": "Context-L.",
    "DOCRAG with Entity Augmentation": "Entity-L.",
    "DOCRAG with Context and Entity Augmentation": "Both-L.",
    "Entity Level RAG Fusion": "E.L. RAG-Fusion",
}

H_ERROR_ORDER = ["H1", "H2", "H3", "H4"]

EXECUTION_ERROR_ORDER = [
    "Result mismatch",
    "No such table",
    "No such column",
    "Syntax error",
    "Other",
]

SPLIT_ORDER = ["DEV", "TEST"]


# ---------------------------------------------------------------------
# H-error and execution-error classification
# ---------------------------------------------------------------------

def classify_h_error(row: pd.Series) -> Optional[str]:
    error_bucket = str(row.get("error_bucket", "")).strip()

    schema_coverage_label = str(
        row.get(
            "schema_coverage_label",
            row.get("db_coverage_label", "")
        )
    ).strip()

    if error_bucket == "retrieval_error":
        recall_at_10 = pd.to_numeric(row.get("recall_at_10"), errors="coerce")
        if pd.notna(recall_at_10) and 0 <= recall_at_10 <= 1:
            # The retrieval bucket already requires incomplete coverage at rank 5.
            return "H1" if recall_at_10 == 1 else "H2"

    if (
        error_bucket == "retrieval_error"
        and schema_coverage_label == "ranking_truncation_error"
    ):
        return "H1"
    if (
        error_bucket == "retrieval_error"
        and (schema_coverage_label == "semantic_grounding_error" or schema_coverage_label == "db_semantic_grounding_error")
    ):
        return "H2"

    if error_bucket == "retrieval_generation_error":
        return "H3"

    if error_bucket == "cross_db_mixing_error":
        return "H4"

    return None


def build_naive_retrieval_error_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize the exclusive Naive RAG H1–H4 categories."""
    h_error_buckets = ("retrieval_error", "retrieval_generation_error", "cross_db_mixing_error")
    h_errors = df.loc[df["error_bucket"].isin(h_error_buckets)].copy()
    retrieval_errors = h_errors["error_bucket"].eq("retrieval_error")
    for column, inclusive in (("recall_at_5", "left"), ("recall_at_10", "both")):
        recall = pd.to_numeric(h_errors[column], errors="coerce")
        if not recall.loc[retrieval_errors].between(0, 1, inclusive=inclusive).all():
            raise ValueError(f"The paper breakdown requires valid {column} for every retrieval error")
        h_errors[column] = recall

    h_errors["Group"] = h_errors.apply(classify_h_error, axis=1)
    registry = available_metric_specs("Naive RAG")
    metric_names = ("N", "Recall@5", "Recall@10", "MRR", "Mean rank")
    return build_grouped_summary_table(
        h_errors,
        rag_type="Naive RAG",
        groupby="Group",
        metrics=[registry[name] for name in metric_names],
    )


def classify_execution_error(row: pd.Series) -> str:
    """
    Maps the execution-level failure to a compact table label.

    Priority:
    1. no such table
    2. no such column
    3. syntax error
    4. result mismatch
    5. other
    """
    error_text = str(row.get("error", "")).strip().lower()
    error_bucket = str(row.get("error_bucket", "")).strip()

    if "no such table" in error_text:
        return "No such table"

    if "no such column" in error_text:
        return "No such column"

    if "syntax" in error_text or error_bucket == "syntax_error":
        return "Syntax error"

    # In your files, result mismatches often have no SQLite error message
    # but are still not correct.
    if (
        error_bucket in {
            "semantic_error",
            "retrieval_error",
            "retrieval_generation_error",
            "cross_db_mixing_error",
        }
        and error_text in {"", "nan", "none"}
    ):
        return "Result mismatch"

    if "mismatch" in error_text:
        return "Result mismatch"

    return "Other"


def add_h_error_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["h_error_type"] = df.apply(classify_h_error, axis=1)
    df["execution_error_type"] = df.apply(classify_execution_error, axis=1)

    return df


# ---------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------

def build_h_error_mapping_counts(
    experiment_dfs_by_split: dict[str, dict[str, pd.DataFrame]],
    experiment_order: Optional[list[str]] = None,
    split_order: Optional[list[str]] = None,
) -> dict:
    """
    Returns nested counts:

    counts[h_error][execution_error][experiment_name][split] = count
    """
    experiment_order = experiment_order or H_ERROR_EXPERIMENT_ORDER
    split_order = split_order or SPLIT_ORDER

    counts = {}

    for h_error in H_ERROR_ORDER:
        counts[h_error] = {}

    for split in split_order:
        split_dfs = experiment_dfs_by_split.get(split, {})

        for experiment_name in experiment_order:
            if experiment_name not in split_dfs:
                continue

            df = add_h_error_columns(split_dfs[experiment_name])

            h_error_df = df[df["h_error_type"].notna()].copy()

            for _, row in h_error_df.iterrows():
                h_error = row["h_error_type"]
                exec_error = row["execution_error_type"]

                counts.setdefault(h_error, {})
                counts[h_error].setdefault(exec_error, {})
                counts[h_error][exec_error].setdefault(experiment_name, {})
                counts[h_error][exec_error][experiment_name].setdefault(split, 0)

                counts[h_error][exec_error][experiment_name][split] += 1

    return counts


def build_h_error_totals(
    counts: dict,
    experiment_order: Optional[list[str]] = None,
    split_order: Optional[list[str]] = None,
) -> dict:
    """
    Totals all H-errors per experiment and split.
    """
    experiment_order = experiment_order or H_ERROR_EXPERIMENT_ORDER
    split_order = split_order or SPLIT_ORDER

    totals = {
        experiment_name: {
            split: 0
            for split in split_order
        }
        for experiment_name in experiment_order
    }

    for h_error, exec_error_map in counts.items():
        for exec_error, experiment_map in exec_error_map.items():
            for experiment_name, split_map in experiment_map.items():
                for split, value in split_map.items():
                    totals[experiment_name][split] += value

    return totals


def get_count(
    counts: dict,
    h_error: str,
    exec_error: str,
    experiment_name: str,
    split: str,
) -> int:
    return (
        counts
        .get(h_error, {})
        .get(exec_error, {})
        .get(experiment_name, {})
        .get(split, 0)
    )


def format_count(value: int) -> str:
    return "--" if value == 0 else str(value)


def ordered_execution_errors_for_h_error(counts: dict, h_error: str) -> list[str]:
    """
    Keeps execution error rows compact:
    only include execution-error categories that appear for this H-error.
    """
    present_errors = set(counts.get(h_error, {}).keys())

    ordered = [
        exec_error
        for exec_error in EXECUTION_ERROR_ORDER
        if exec_error in present_errors
    ]

    extra = sorted(present_errors - set(ordered))

    return ordered + extra


# ---------------------------------------------------------------------
# LaTeX generation
# ---------------------------------------------------------------------

def generate_latex_h_error_mapping_table(
    counts: dict,
    caption: str,
    label: str,
    experiment_order: Optional[list[str]] = None,
    split_order: Optional[list[str]] = None,
) -> str:
    experiment_order = experiment_order or H_ERROR_EXPERIMENT_ORDER
    split_order = split_order or SPLIT_ORDER

    totals = build_h_error_totals(
        counts=counts,
        experiment_order=experiment_order,
        split_order=split_order,
    )

    lines = []

    lines.append("\\begin{table*}[!htbp]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")

    # 2 fixed columns + 2 columns per experiment
    col_spec = "|l|l|" + "cc|" * len(experiment_order)

    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append("\\hline")

    header_1 = (
        "\\multirow{2}{*}{\\textbf{Error Type}} & "
        "\\multirow{2}{*}{\\textbf{Ex. Error}}"
    )

    for experiment_name in experiment_order:
        display_name = H_ERROR_EXPERIMENT_DISPLAY.get(
            experiment_name,
            experiment_name,
        )
        header_1 += f" & \\multicolumn{{2}}{{c|}}{{\\textbf{{{display_name}}}}}"

    header_1 += " \\\\"

    lines.append(header_1)

    cline_end = 2 + (2 * len(experiment_order))
    lines.append(f"\\cline{{3-{cline_end}}}")

    header_2 = " & "

    for _ in experiment_order:
        for split in split_order:
            header_2 += f" & \\textbf{{{split}}}"

    header_2 += " \\\\"

    lines.append(header_2)
    lines.append("\\hline")

    for h_error in H_ERROR_ORDER:
        execution_errors = ordered_execution_errors_for_h_error(
            counts=counts,
            h_error=h_error,
        )

        if not execution_errors:
            continue

        for row_idx, exec_error in enumerate(execution_errors):
            if row_idx == 0:
                line = f"\\multirow{{{len(execution_errors)}}}{{*}}{{{h_error}}}"
            else:
                line = ""

            line += f" & {exec_error}"

            for experiment_name in experiment_order:
                for split in split_order:
                    value = get_count(
                        counts=counts,
                        h_error=h_error,
                        exec_error=exec_error,
                        experiment_name=experiment_name,
                        split=split,
                    )
                    line += f" & {format_count(value)}"

            line += " \\\\"
            lines.append(line)

            if row_idx < len(execution_errors) - 1:
                lines.append(f"\\cline{{2-{cline_end}}}")

        lines.append("\\hline")

    # Total row
    total_line = "\\textbf{H errors} & "

    for experiment_name in experiment_order:
        for split in split_order:
            value = totals.get(experiment_name, {}).get(split, 0)
            total_line += f" & \\textbf{{{format_count(value)}}}"

    total_line += " \\\\"

    lines.append(total_line)
    lines.append("\\hline")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}")

    return "\n".join(lines)


def export_latex_h_error_mapping_table(
    counts: dict,
    output_path: str | Path,
    caption: str,
    label: str,
    experiment_order: Optional[list[str]] = None,
    split_order: Optional[list[str]] = None,
) -> str:
    latex = generate_latex_h_error_mapping_table(
        counts=counts,
        caption=caption,
        label=label,
        experiment_order=experiment_order,
        split_order=split_order,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(latex, encoding="utf-8")

    return latex