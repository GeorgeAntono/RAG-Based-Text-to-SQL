from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional, Any

import pandas as pd


# ---------------------------------------------------------------------
# Column schema resolution
# ---------------------------------------------------------------------

DOCRAG_TYPES = {
    "DOCRAG",
    "DOCRAG with Entity Augmentation",
    "DOCRAG with Context Augmentation",
    "DOCRAG with Context and Entity Augmentation",
}

RAG_FUSION_TYPES = {
    "Entity Level RAG Fusion",
}

ERROR_LABEL_MAP = {
    "No error": "No error",
    "cross_db_mixing_error": "Cross-DB mixing error",
    "retrieval_error": "Retrieval error",
    "retrieval_generation_error": "Retrieval-generation error",
    "semantic_error": "Semantic error",
    "syntax_error": "Syntax error",
}

SCHEMA_COVERAGE_LABEL_MAP = {
    "schema_covered_top5": "Covered top-5",
    "ranking_truncation_error": "Truncation error",
    "semantic_grounding_error": "Grounding error",
}


def prettify_error_label(value):
    if pd.isna(value):
        return value

    value = str(value)

    return ERROR_LABEL_MAP.get(
        value,
        value.replace("_", " ").capitalize()
    )

def prettify_schema_coverage_label(value):
    if pd.isna(value):
        return value

    value = str(value)

    return SCHEMA_COVERAGE_LABEL_MAP.get(
        value,
        value.replace("_", " ").capitalize()
    )

@dataclass
class RetrievalColumnSchema:
    coverage_col: str
    recall_primary_col: str
    recall_10_col: str
    mrr_col: str
    mean_rank_col: str
    rank_label: str
    recall_primary_label: str


def resolve_retrieval_schema(rag_type: str) -> RetrievalColumnSchema:
    """
    Resolve the correct metric columns depending on the RAG setup.

    Naive RAG uses DB-table retrieval metrics.
    DOCRAG and RAG-Fusion use database-level retrieval metrics.
    """
    is_db_level = rag_type in DOCRAG_TYPES or rag_type in RAG_FUSION_TYPES

    if is_db_level:
        return RetrievalColumnSchema(
            coverage_col="db_coverage_label",
            recall_primary_col="db_recall_at_3",
            recall_10_col="db_recall_at_10",
            mrr_col="db_mrr",
            mean_rank_col="mean_gold_db_rank",
            rank_label="Mean gold DB rank",
            recall_primary_label="Recall@3",
        )

    return RetrievalColumnSchema(
        coverage_col="schema_coverage_label",
        recall_primary_col="recall_at_5",
        recall_10_col="recall_at_10",
        mrr_col="mrr",
        mean_rank_col="mean_gold_rank",
        rank_label="Mean gold rank",
        recall_primary_label="Recall@5",
    )


# ---------------------------------------------------------------------
# Dynamic filtering
# ---------------------------------------------------------------------

@dataclass
class FilterRule:
    """
    Generic filter rule.

    Examples
    --------
    FilterRule("error_bucket", "isin", ["Retrieval error"])
    FilterRule("schema_coverage_label", "notin", ["schema_covered_top5"])
    FilterRule("manual_error_label", "contains", "H3")
    FilterRule("mrr", "lt", 1.0)
    """
    column: str
    op: str
    value: Any


def apply_filter_rules(df: pd.DataFrame, rules: Optional[list[FilterRule]] = None) -> pd.DataFrame:
    if not rules:
        return df.copy()

    filtered = df.copy()

    for rule in rules:
        if rule.column not in filtered.columns:
            continue

        col = filtered[rule.column]
        op = rule.op.lower()

        if op == "eq":
            filtered = filtered[col == rule.value]

        elif op == "neq":
            filtered = filtered[col != rule.value]

        elif op == "isin":
            filtered = filtered[col.isin(rule.value)]

        elif op == "notin":
            filtered = filtered[~col.isin(rule.value)]

        elif op == "contains":
            filtered = filtered[col.astype(str).str.contains(str(rule.value), case=False, na=False)]

        elif op == "not_contains":
            filtered = filtered[~col.astype(str).str.contains(str(rule.value), case=False, na=False)]

        elif op == "isna":
            filtered = filtered[col.isna()]

        elif op == "notna":
            filtered = filtered[col.notna()]

        elif op == "gt":
            filtered = filtered[pd.to_numeric(col, errors="coerce") > rule.value]

        elif op == "gte":
            filtered = filtered[pd.to_numeric(col, errors="coerce") >= rule.value]

        elif op == "lt":
            filtered = filtered[pd.to_numeric(col, errors="coerce") < rule.value]

        elif op == "lte":
            filtered = filtered[pd.to_numeric(col, errors="coerce") <= rule.value]

        else:
            raise ValueError(f"Unsupported filter operation: {rule.op}")

    return filtered


def apply_query_filter(df: pd.DataFrame, query: Optional[str] = None) -> pd.DataFrame:
    """
    Optional pandas-query based filter.

    Example
    -------
    query = "error_bucket != 'No error' and retrieval_success == False"
    """
    if not query or not query.strip():
        return df.copy()

    return df.query(query).copy()


# ---------------------------------------------------------------------
# Metric definitions
# ---------------------------------------------------------------------

MetricFunction = Callable[[pd.DataFrame, pd.DataFrame, RetrievalColumnSchema], Any]


@dataclass
class MetricSpec:
    name: str
    label: str
    func: MetricFunction
    decimals: int = 3
    percentage: bool = False


def _safe_mean(df: pd.DataFrame, col: str) -> float:
    if col not in df.columns or len(df) == 0:
        return float("nan")
    return pd.to_numeric(df[col], errors="coerce").mean()


def _safe_rate(df: pd.DataFrame, condition: pd.Series) -> float:
    if len(df) == 0:
        return float("nan")
    return condition.mean()


def default_retrieval_metrics() -> list[MetricSpec]:
    return [
        MetricSpec(
            name="n",
            label="N",
            func=lambda subset, overall, schema: len(subset),
            decimals=0,
        ),
        MetricSpec(
            name="share_total",
            label="Total \%",
            func=lambda subset, overall, schema: len(subset) / len(overall) if len(overall) else float("nan"),
            decimals=2,
            percentage=True,
        ),
        MetricSpec(
            name="retrieval_success",
            label="Retrieval success",
            func=lambda subset, overall, schema: _safe_mean(subset, "retrieval_success"),
            decimals=2,
            percentage=True,
        ),
        MetricSpec(
            name="execution_accuracy",
            label="Execution accuracy",
            func=lambda subset, overall, schema: _safe_rate(
                subset,
                subset["error_bucket"].eq("No error") if "error_bucket" in subset.columns else pd.Series(False, index=subset.index),
            ),
            decimals=2,
            percentage=True,
        ),
        MetricSpec(
            name="recall_primary",
            label="Recall@k",
            func=lambda subset, overall, schema: _safe_mean(subset, schema.recall_primary_col),
            decimals=3,
        ),
        MetricSpec(
            name="recall_10",
            label="Recall@10",
            func=lambda subset, overall, schema: _safe_mean(subset, schema.recall_10_col),
            decimals=3,
        ),
        MetricSpec(
            name="mrr",
            label="MRR",
            func=lambda subset, overall, schema: _safe_mean(subset, schema.mrr_col),
            decimals=3,
        ),
        MetricSpec(
            name="mean_rank",
            label="Mean gold rank",
            func=lambda subset, overall, schema: _safe_mean(subset, schema.mean_rank_col),
            decimals=2,
        ),
    ]


def default_error_metrics() -> list[MetricSpec]:
    return [
        MetricSpec(
            name="n",
            label="N",
            func=lambda subset, overall, schema: len(subset),
            decimals=0,
        ),
        MetricSpec(
            name="share_total",
            label="Total \%",
            func=lambda subset, overall, schema: len(subset) / len(overall) if len(overall) else float("nan"),
            decimals=2,
            percentage=True,
        ),
        MetricSpec(
            name="execution_accuracy",
            label="Execution accuracy",
            func=lambda subset, overall, schema: _safe_rate(
                subset,
                subset["error_bucket"].eq("No error") if "error_bucket" in subset.columns else pd.Series(False, index=subset.index),
            ),
            decimals=2,
            percentage=True,
        ),
        MetricSpec(
            name="retrieval_success",
            label="Retrieval success",
            func=lambda subset, overall, schema: _safe_mean(subset, "retrieval_success"),
            decimals=2,
            percentage=True,
        ),
        MetricSpec(
            name="mrr",
            label="MRR",
            func=lambda subset, overall, schema: _safe_mean(subset, schema.mrr_col),
            decimals=3,
        ),
    ]
def available_metric_specs(rag_type: str) -> dict[str, MetricSpec]:
    """
    Returns all available metric specs.
    The keys are user-facing names for Streamlit selection.
    """
    schema = resolve_retrieval_schema(rag_type)

    metrics = {
        "N": MetricSpec(
            name="n",
            label="N",
            func=lambda subset, overall, schema: len(subset),
            decimals=0,
        ),
        "Total \%": MetricSpec(
            name="share_total",
            label="Total \%",
            func=lambda subset, overall, schema: len(subset) / len(overall) if len(overall) else float("nan"),
            decimals=2,
            percentage=True,
        ),
        "Retrieval success": MetricSpec(
            name="retrieval_success",
            label="Retrieval success",
            func=lambda subset, overall, schema: _safe_mean(subset, "retrieval_success"),
            decimals=2,
            percentage=True,
        ),
        "Execution accuracy": MetricSpec(
            name="execution_accuracy",
            label="Execution accuracy",
            func=lambda subset, overall, schema: _safe_rate(
                subset,
                subset["error_bucket"].eq("No error")
                if "error_bucket" in subset.columns
                else pd.Series(False, index=subset.index),
            ),
            decimals=2,
            percentage=True,
        ),
        "Recall@5": MetricSpec(
            name="recall_5",
            label="Recall@5",
            func=lambda subset, overall, schema: _safe_mean(
                subset,
                "recall_at_5" if "recall_at_5" in subset.columns else "db_recall_at_5"
            ),
            decimals=3,
        ),
        "Recall@10": MetricSpec(
            name="recall_10",
            label="Recall@10",
            func=lambda subset, overall, schema: _safe_mean(subset, schema.recall_10_col),
            decimals=3,
        ),
        "MRR": MetricSpec(
            name="mrr",
            label="MRR",
            func=lambda subset, overall, schema: _safe_mean(subset, schema.mrr_col),
            decimals=3,
        ),
        "Mean rank": MetricSpec(
            name="mean_rank",
            label=schema.rank_label,
            func=lambda subset, overall, schema: _safe_mean(subset, schema.mean_rank_col),
            decimals=2,
        ),
    }

    return metrics

# ---------------------------------------------------------------------
# Summary table creation
# ---------------------------------------------------------------------

@dataclass
class TableSection:
    """
    One row/section in the final LaTeX table.

    Example
    -------
    TableSection(
        label="Retrieval errors excluding top-5-covered schemas",
        rules=[
            FilterRule("error_bucket", "isin", ["Retrieval error"]),
            FilterRule("schema_coverage_label", "notin", ["schema_covered_top5"]),
        ],
    )
    """
    label: str
    rules: list[FilterRule] = field(default_factory=list)
    query: Optional[str] = None


def summarize_section(
    overall_df: pd.DataFrame,
    section: TableSection,
    rag_type: str,
    metrics: list[MetricSpec],
) -> dict[str, Any]:
    schema = resolve_retrieval_schema(rag_type)

    subset = apply_filter_rules(overall_df, section.rules)
    subset = apply_query_filter(subset, section.query)

    row = {"Subset": section.label}

    for metric in metrics:
        value = metric.func(subset, overall_df, schema)

        if pd.isna(value):
            row[metric.label] = "-"
        elif metric.percentage:
            row[metric.label] = f"{value * 100:.{metric.decimals}f}\\%"
        elif metric.decimals == 0:
            row[metric.label] = f"{int(value):,}"
        else:
            row[metric.label] = f"{value:.{metric.decimals}f}"

    return row


def build_summary_table(
    df: pd.DataFrame,
    rag_type: str,
    sections: list[TableSection],
    metrics: Optional[list[MetricSpec]] = None,
) -> pd.DataFrame:
    """
    Build a flexible summary table where each row corresponds to a custom subset.

    The denominator for '% of total' is always the full input df.
    """
    if metrics is None:
        metrics = default_retrieval_metrics()

    rows = [
        summarize_section(
            overall_df=df,
            section=section,
            rag_type=rag_type,
            metrics=metrics,
        )
        for section in sections
    ]

    return pd.DataFrame(rows)


def build_grouped_summary_table(
    df: pd.DataFrame,
    rag_type: str,
    groupby: str | list[str],
    metrics: Optional[list[MetricSpec]] = None,
    base_rules: Optional[list[FilterRule]] = None,
    base_query: Optional[str] = None,
    include_total_row: bool = True,
) -> pd.DataFrame:
    """
    Build a grouped table, e.g. by error_bucket, source_file, split, coverage label.

    The denominator for '% of total' remains the full input df,
    not the group-filtered dataframe.
    """
    if metrics is None:
        metrics = default_retrieval_metrics()

    base_df = apply_filter_rules(df, base_rules)
    base_df = apply_query_filter(base_df, base_query)

    if isinstance(groupby, str):
        group_cols = [groupby]
    else:
        group_cols = groupby

    missing = [col for col in group_cols if col not in base_df.columns]
    if missing:
        raise ValueError(f"Cannot group by missing columns: {missing}")

    schema = resolve_retrieval_schema(rag_type)
    rows = []

    if include_total_row:
        total_row = {"Group": "Total"}
        for metric in metrics:
            value = metric.func(base_df, df, schema)

            if pd.isna(value):
                total_row[metric.label] = "-"
            elif metric.percentage:
                total_row[metric.label] = f"{value * 100:.{metric.decimals}f}\\%"
            elif metric.decimals == 0:
                total_row[metric.label] = f"{int(value):,}"
            else:
                total_row[metric.label] = f"{value:.{metric.decimals}f}"

        rows.append(total_row)

    for group_value, subset in base_df.groupby(group_cols, dropna=False):
        if isinstance(group_value, tuple):
            group_label = " / ".join(str(v) for v in group_value)
        else:
            group_label = str(group_value)

        row = {"Group": group_label}

        for metric in metrics:
            value = metric.func(subset, df, schema)

            if pd.isna(value):
                row[metric.label] = "-"
            elif metric.percentage:
                row[metric.label] = f"{value * 100:.{metric.decimals}f}\\%"
            elif metric.decimals == 0:
                row[metric.label] = f"{int(value):,}"
            else:
                row[metric.label] = f"{value:.{metric.decimals}f}"

        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# LaTeX export
# ---------------------------------------------------------------------

def dataframe_to_latex(
    table_df: pd.DataFrame,
    caption: str,
    label: str,
    column_format: Optional[str] = None,
    escape: bool = False,
) -> str:
    """
    Convert a dataframe to a LaTeX table.

    Uses booktabs formatting by default.
    Keep escape=False because percentages are already formatted as '\\%'.
    """
    if column_format is None:
        column_format = "l" + "r" * (len(table_df.columns) - 1)

    return table_df.to_latex(
        index=False,
        escape=escape,
        caption=caption,
        label=label,
        column_format=column_format,
        multicolumn=True,
        multicolumn_format="c",
        bold_rows=False,
    )


def export_latex_table(
    table_df: pd.DataFrame,
    output_path: str | Path,
    caption: str,
    label: str,
    column_format: Optional[str] = None,
    escape: bool = False,
) -> str:
    """
    Save a LaTeX table to disk and return the generated LaTeX string.
    """
    latex = dataframe_to_latex(
        table_df=table_df,
        caption=caption,
        label=label,
        column_format=column_format,
        escape=escape,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(latex, encoding="utf-8")

    return latex