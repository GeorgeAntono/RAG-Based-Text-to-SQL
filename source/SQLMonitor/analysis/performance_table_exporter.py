from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Optional

import pandas as pd

from utils.util_file import get_split, safe_parse


# ---------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------

EXPERIMENT_CONFIG = {
    "Naive RAG": {
        "display_name": "Naive RAG",
        "top_k": 5,
        "type": "naive",
    },
    "DOCRAG": {
        "display_name": "DOCRAG",
        "top_k": 3,
        "type": "docrag",
    },
    "DOCRAG with Context Augmentation": {
        "display_name": "DOCRAG Context-L. Aug.",
        "top_k": 18,
        "type": "docrag",
    },
    "DOCRAG with Entity Augmentation": {
        "display_name": "DOCRAG Entity-L. Aug.",
        "top_k": 18,
        "type": "docrag",
    },
    "DOCRAG with Context and Entity Augmentation": {
        "display_name": "DOCRAG Both-L. Aug.",
        "top_k": 18,
        "type": "docrag",
    },
    "Entity Level RAG Fusion": {
        "display_name": "Entity-L. RAG Fusion",
        "top_k": 18,
        "type": "docrag",
    },
}

EXPERIMENT_ORDER = [
    "Naive RAG",
    "DOCRAG",
    "DOCRAG with Context Augmentation",
    "DOCRAG with Entity Augmentation",
    "DOCRAG with Context and Entity Augmentation",
    "Entity Level RAG Fusion",
]

SPLIT_ORDER = ["DEV", "TEST"]


# ---------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------

def parse_list_column(value):
    """
    Parses JSON / Python-literal list columns such as retrieved_topk,
    retrieved_topN, retrieved_tables, etc.
    """
    parsed = safe_parse(value)

    if isinstance(parsed, list):
        return parsed

    return []


def get_db_from_retrieved_item(item):
    """
    Handles both DB-level and DB-table retrieval formats.

    DB-level examples:
        {"db_id": "concert_singer", "normalized_db_id": "concert_singer"}

    Naive/table-level examples:
        {"db": "concert_singer", "table": "singer", ...}
    """
    if not isinstance(item, dict):
        return None

    for key in ["normalized_db_id", "db_id", "db"]:
        value = item.get(key)

        if value is not None and str(value).strip():
            return str(value).strip().lower()

    return None


def count_unique_dbs_in_retrieved(value):
    items = parse_list_column(value)

    unique_dbs = {
        db
        for db in (get_db_from_retrieved_item(item) for item in items)
        if db is not None
    }

    return len(unique_dbs)


def infer_split_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds a split column if it does not exist.
    """
    df = df.copy()

    if "split" not in df.columns:
        df["split"] = df["db_id"].apply(get_split)

    return df


def as_bool_series(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": True,
            "1": True,
            "yes": True,
            "false": False,
            "0": False,
            "no": False,
        })
    )


# ---------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------

def compute_execution_accuracy(df: pd.DataFrame) -> float:
    """
    Computes execution accuracy.

    Preferred:
        error_bucket == 'No error'

    Fallback:
        correct column, if available.
    """
    if len(df) == 0:
        return float("nan")

    if "error_bucket" in df.columns:
        return df["error_bucket"].eq("No error").mean()

    if "correct" in df.columns:
        return pd.to_numeric(df["correct"], errors="coerce").mean()

    return float("nan")


def compute_recall_at_k(df: pd.DataFrame, experiment_type: str, top_k: int) -> float:
    """
    Recreates the table's Recall@K.

    For Naive RAG:
        use recall_at_5 if available.

    For DOCRAG / augmented / RAG-Fusion:
        prefer gold_db_in_topk when top_k is 18 or when no exact db_recall_at_k exists.
        otherwise use db_recall_at_{top_k}.
    """
    if len(df) == 0:
        return float("nan")

    if experiment_type == "naive":
        if "recall_at_5" in df.columns:
            return pd.to_numeric(df["recall_at_5"], errors="coerce").mean()

        if "retrieval_success" in df.columns:
            return as_bool_series(df["retrieval_success"]).mean()

        return float("nan")

    exact_recall_col = f"db_recall_at_{top_k}"

    if exact_recall_col in df.columns:
        return pd.to_numeric(df[exact_recall_col], errors="coerce").mean()

    if "gold_db_in_topk" in df.columns:
        return as_bool_series(df["gold_db_in_topk"]).mean()

    if "retrieval_success" in df.columns:
        return as_bool_series(df["retrieval_success"]).mean()

    return float("nan")


def compute_complete_recall_at_k(
    df: pd.DataFrame,
    experiment_type: str,
    top_k: int,
) -> float:
    """
    Computes Complete Recall@K.

    This is a binary all-or-nothing retrieval success metric.

    For Naive RAG:
        use retrieval_success when available.

    For DOCRAG / augmented / RAG-Fusion:
        use gold_db_in_topk when available.

    Fallback:
        use db_recall_at_k only if no binary complete-recall column exists.
    """
    if len(df) == 0:
        return float("nan")

    if experiment_type == "naive":
        if "retrieval_success" in df.columns:
            return as_bool_series(df["retrieval_success"]).mean()

        if "recall_at_5" in df.columns:
            return pd.to_numeric(df["recall_at_5"], errors="coerce").mean()

        return float("nan")

    if "gold_db_in_topk" in df.columns:
        return as_bool_series(df["gold_db_in_topk"]).mean()

    exact_recall_col = f"db_recall_at_{top_k}"

    if exact_recall_col in df.columns:
        return pd.to_numeric(df[exact_recall_col], errors="coerce").mean()

    if "retrieval_success" in df.columns:
        return as_bool_series(df["retrieval_success"]).mean()

    return float("nan")

def compute_mrr(df: pd.DataFrame, experiment_type: str) -> float:
    if len(df) == 0:
        return float("nan")

    if experiment_type == "naive":
        if "mrr" in df.columns:
            return pd.to_numeric(df["mrr"], errors="coerce").mean()
        return float("nan")

    if "db_mrr" in df.columns:
        return pd.to_numeric(df["db_mrr"], errors="coerce").mean()

    if "mrr" in df.columns:
        return pd.to_numeric(df["mrr"], errors="coerce").mean()

    return float("nan")


def compute_avg_unique_dbs(df: pd.DataFrame, experiment_type: str) -> Optional[float]:
    """
    For Naive RAG, the original table reports '-'.

    For DOCRAG variants and RAG-Fusion, this computes the average number
    of unique databases in retrieved_topk, falling back to retrieved_topN.
    """
    if experiment_type == "naive" or len(df) == 0:
        return None

    retrieval_col = None

    if "retrieved_topk" in df.columns:
        retrieval_col = "retrieved_topk"
    elif "retrieved_topN" in df.columns:
        retrieval_col = "retrieved_topN"

    if retrieval_col is None:
        return float("nan")

    return df[retrieval_col].apply(count_unique_dbs_in_retrieved).mean()


def format_percentage(value: float) -> str:
    if pd.isna(value):
        return "-"
    return f"{value * 100:.2f}\\%"


def format_float(value: Optional[float], decimals: int = 2) -> str:
    if value is None:
        return "-"
    if pd.isna(value):
        return "-"
    return f"{value:.{decimals}f}"


# ---------------------------------------------------------------------
# Table creation
# ---------------------------------------------------------------------

def build_performance_summary_rows_by_split(
    experiment_dfs_by_split,
    experiment_order=None,
    split_order=None,
):
    experiment_order = experiment_order or EXPERIMENT_ORDER
    split_order = split_order or SPLIT_ORDER

    rows = []

    for split in split_order:
        split_experiment_dfs = experiment_dfs_by_split.get(split, {})

        for experiment_name in experiment_order:
            if experiment_name not in split_experiment_dfs:
                continue

            config = EXPERIMENT_CONFIG[experiment_name]

            split_df = split_experiment_dfs[experiment_name].copy()

            if split_df.empty:
                continue

            experiment_type = config["type"]
            top_k = config["top_k"]

            recall_at_k = compute_recall_at_k(
                split_df,
                experiment_type=experiment_type,
                top_k=top_k,
            )

            complete_recall_at_k = compute_complete_recall_at_k(
                split_df,
                experiment_type=experiment_type,
                top_k=top_k,
            )

            mrr = compute_mrr(
                split_df,
                experiment_type=experiment_type,
            )

            avg_unique_dbs = compute_avg_unique_dbs(
                split_df,
                experiment_type=experiment_type,
            )

            execution_accuracy = compute_execution_accuracy(split_df)

            rows.append({
                "Experiment": config["display_name"],
                "Split": split,
                "Top-k": top_k,
                "Recall@K": recall_at_k,
                "Complete Recall@K": complete_recall_at_k,
                "MRR": mrr,
                "Avg. Unique DBs": avg_unique_dbs,
                "EX": execution_accuracy,
            })

    return rows


def build_performance_summary_df_by_split(
    experiment_dfs_by_split,
    experiment_order=None,
    split_order=None,
):
    rows = build_performance_summary_rows_by_split(
        experiment_dfs_by_split=experiment_dfs_by_split,
        experiment_order=experiment_order,
        split_order=split_order,
    )

    return pd.DataFrame(rows)


def build_performance_summary_df(
    experiment_dfs: dict[str, pd.DataFrame],
    experiment_order: Optional[list[str]] = None,
    split_order: Optional[list[str]] = None,
) -> pd.DataFrame:
    rows = build_performance_summary_rows_by_split(
        experiment_dfs_by_split=experiment_dfs,
        experiment_order=experiment_order,
        split_order=split_order,
    )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# LaTeX generation
# ---------------------------------------------------------------------

def dataframe_to_performance_latex(
    table_df: pd.DataFrame,
    caption: str,
    label: str,
    bold_best: bool = True,
) -> str:
    """
    Generates the same table structure as your thesis table.
    """
    df = table_df.copy()

    lines = []

    lines.append("\\begin{table}[!htbp]")
    lines.append("\\centering")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append("\\small")
    lines.append("\\begin{tabular}{lccccccc}")
    lines.append("\\toprule")
    lines.append(
        "\\textbf{Experiment} & "
        "\\textbf{Split} & "
        "\\textbf{Top-$k$} & "
        "\\textbf{Recall@K} & "
        "\\textbf{Complete Recall@K} & "
        "\\textbf{MRR} & "
        "\\textbf{Avg. Unique DBs} & "
        "\\textbf{EX} \\\\"
    )
    lines.append("\\midrule")

    for split_idx, split in enumerate(SPLIT_ORDER):
        split_df = df[df["Split"].eq(split)].copy()

        if split_df.empty:
            continue

        best_recall = split_df["Recall@K"].max()
        best_complete_recall = split_df["Complete Recall@K"].max()
        best_mrr = split_df["MRR"].max()
        best_unique = split_df["Avg. Unique DBs"].dropna().max()
        best_ex = split_df["EX"].max()

        for _, row in split_df.iterrows():
            experiment = row["Experiment"]
            top_k = int(row["Top-k"])

            recall_str = format_percentage(row["Recall@K"])
            complete_recall_str = format_percentage(row["Complete Recall@K"])
            mrr_str = format_percentage(row["MRR"])
            unique_str = format_float(row["Avg. Unique DBs"], decimals=2)
            ex_str = format_percentage(row["EX"])

            if bold_best:
                if not pd.isna(row["Recall@K"]) and row["Recall@K"] == best_recall:
                    recall_str = f"\\textbf{{{recall_str}}}"

                if (
                        not pd.isna(row["Complete Recall@K"])
                        and row["Complete Recall@K"] == best_complete_recall
                ):
                    complete_recall_str = f"\\textbf{{{complete_recall_str}}}"

                if not pd.isna(row["MRR"]) and row["MRR"] == best_mrr:
                    mrr_str = f"\\textbf{{{mrr_str}}}"

                if (
                        row["Avg. Unique DBs"] is not None
                        and not pd.isna(row["Avg. Unique DBs"])
                        and row["Avg. Unique DBs"] == best_unique
                ):
                    unique_str = f"\\textbf{{{unique_str}}}"

                if not pd.isna(row["EX"]) and row["EX"] == best_ex:
                    ex_str = f"\\textbf{{{ex_str}}}"

            if experiment == "Entity-L. RAG Fusion":
                experiment = f"\\textbf{{{experiment}}}"

            lines.append(
                f"{experiment} & "
                f"{split} & "
                f"{top_k} & "
                f"{recall_str} & "
                f"{complete_recall_str} & "
                f"{mrr_str} & "
                f"{unique_str} & "
                f"{ex_str} \\\\"
            )

        if split_idx < len(SPLIT_ORDER) - 1:
            lines.append("\\midrule")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    return "\n".join(lines)


def export_performance_latex_table(
    table_df: pd.DataFrame,
    output_path: str | Path,
    caption: str,
    label: str,
    bold_best: bool = True,
) -> str:
    latex = dataframe_to_performance_latex(
        table_df=table_df,
        caption=caption,
        label=label,
        bold_best=bold_best,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(latex, encoding="utf-8")

    return latex