from functools import lru_cache

import pandas as pd

from analysis.repair_error_taxonomy import (
    classify_sql_failure,
    find_database,
    retrieval_succeeded,
)


ERROR_BUCKET_DISPLAY = {
    "No error": "Correct",
    "syntax_error": "Syntax error",
    "schema_error": "Schema error",
    "retrieval_generation_error": "Retrieval-generation error",
    "logic_error": "Logic error",
    "convention_error": "Convention error",
    "semantic_error": "Semantic error",
}

LATEX_METHOD_LABELS = {
    "DOCRAG with Context Augmentation": "DOCRAG Context-L.",
    "DOCRAG with Entity Augmentation": "DOCRAG Entity-L.",
    "DOCRAG with Context and Entity Augmentation": "DOCRAG Both-L.",
    "Entity Level RAG Fusion": "Entity-L. RAG Fusion",
}

ERROR_BUCKET_ORDER = tuple(ERROR_BUCKET_DISPLAY)
BUCKET_ALIASES = {
    **{display.casefold(): bucket for bucket, display in ERROR_BUCKET_DISPLAY.items()},
    "no error": "No error",
    "needs review": "unclassified_error",
    "schema_resolution_error": "schema_error",
    "retrieval error": "retrieval_error",
    "retrieval error (schema grounding error)": "retrieval_error",
    "retrieval error: schema grounding error": "retrieval_error",
    "cross-db mixing error": "cross_db_mixing_error",
}
PRESERVED_BUCKETS = {
    "No error",
    "schema_error",
    "logic_error",
    "convention_error",
    "unclassified_error",
    "retrieval_error",
    "retrieval_generation_error",
    "cross_db_mixing_error",
}


def get_mrr_column(df: pd.DataFrame) -> str:
    if "mrr_normalized" in df.columns:
        return "mrr_normalized"

    if "db_mrr" in df.columns:
        return "db_mrr"

    if "mrr" in df.columns:
        return "mrr"

    raise KeyError("No MRR column found. Expected 'db_mrr' or 'mrr'.")


def refine_initial_error_buckets(df: pd.DataFrame) -> pd.Series:
    """Resolve legacy and generic SQL failure labels from generation diagnostics."""
    refined = df["error_bucket"].astype("string").str.strip().str.casefold().replace(BUCKET_ALIASES)
    needs_classification = ~refined.isin(PRESERVED_BUCKETS)
    fields = ["generated_sql", "error", "retrieval_success", "dataset", "split", "db_id"]
    candidates = df.loc[needs_classification].reindex(columns=fields).astype(object).fillna("")
    database_path = lru_cache(maxsize=256)(find_database)
    refined.loc[needs_classification] = [
        classify_sql_failure(
            str(sql),
            str(error).lstrip().partition("\n")[0],
            retrieval_succeeded(retrieved),
            database_path(str(dataset).upper(), str(split).upper(), str(db_id)),
        )[0]
        for sql, error, retrieved, dataset, split, db_id in candidates.itertuples(index=False, name=None)
    ]
    return refined


def build_small_mrr_error_comparison_df(
    df: pd.DataFrame,
    method_col: str = "rag_type",
) -> pd.DataFrame:
    """
    Pools DEV and TEST together and compares MRR by method and error_bucket.
    """
    df = df.copy()

    if "error_bucket" not in df.columns:
        raise KeyError("Column 'error_bucket' is required.")

    if method_col not in df.columns:
        raise KeyError(f"Column '{method_col}' is required.")

    df["error_bucket"] = refine_initial_error_buckets(df)
    mrr_col = get_mrr_column(df)
    df[mrr_col] = pd.to_numeric(df[mrr_col], errors="coerce")

    rows = []

    methods = [method for method in df[method_col].dropna().unique()]

    for method in methods:
        method_df = df[df[method_col].eq(method)].copy()

        for error_bucket in ERROR_BUCKET_ORDER:
            subset = method_df[method_df["error_bucket"].eq(error_bucket)].copy()

            rows.append({
                "Method": str(method),
                "Error": ERROR_BUCKET_DISPLAY.get(error_bucket, error_bucket),
                "error_bucket": error_bucket,
                "N": len(subset),
                "Mean MRR": subset[mrr_col].mean(),
            })

    return pd.DataFrame(rows)

def format_float(value, decimals=3):
    if pd.isna(value):
        return "-"
    return f"{value:.{decimals}f}"


def generate_latex_small_mrr_error_table(
    comparison_df: pd.DataFrame,
    caption: str,
    label: str,
) -> str:
    pivot = comparison_df.pivot_table(
        index="Method",
        columns="Error",
        values=["Mean MRR", "N"],
        aggfunc="first",
        dropna=False,
    )
    show_logic = (comparison_df["Error"].eq("Logic error") & comparison_df["N"].gt(0)).any()
    buckets = [bucket for bucket in ERROR_BUCKET_ORDER if bucket != "logic_error" or show_logic]
    columns = "l" + "c" * len(buckets)
    headings = ["Method"] + [ERROR_BUCKET_DISPLAY[bucket].replace(" error", " er.") for bucket in buckets]
    headers = [r"\textbf{" + heading + "}" for heading in headings]
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\small",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{columns}}}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    for method in comparison_df["Method"].drop_duplicates():
        cells = []
        for bucket in buckets:
            error_label = ERROR_BUCKET_DISPLAY[bucket]

            if (
                ("N", error_label) in pivot.columns
                and method in pivot.index
                and pd.notna(pivot.loc[method, ("N", error_label)])
            ):
                mean_mrr = pivot.loc[method, ("Mean MRR", error_label)]
                count = pivot.loc[method, ("N", error_label)]
                cells.append(
                    f"\\shortstack{{{format_float(mean_mrr)} \\\\ (n={int(count)})}}"
                )
            else:
                cells.append("\\shortstack{- \\\\ (n=0)}")

        method_label = LATEX_METHOD_LABELS.get(method, method)
        lines.append(f"{method_label} & " + " & ".join(cells) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    return "\n".join(lines)
