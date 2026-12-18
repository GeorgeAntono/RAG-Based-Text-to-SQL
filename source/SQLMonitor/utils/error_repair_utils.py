from pathlib import Path

import pandas as pd
import streamlit as st
import os
from dotenv import load_dotenv

from utils.gold_execution import read_analysis_csv
from utils.util_file import sort_files_by_date, validate_timestamped_csvs

load_dotenv()

OUTPUT_PATH = os.getenv("OUTPUT_PATH")


BASE_PATH = Path(OUTPUT_PATH or "outputs")
REPAIR_PATH = BASE_PATH / "error_repair_classified"
REFINED_REPAIR_PATH = BASE_PATH / "error_repair_refined"

METHOD_DIRS = {
    "DIN-SQL": "dinsql",
    "ScriptSmith": "scriptsmith",
    "RISR": "risr",
    "RISR_Trace": "risr_trace_replay"
}

EXPERIMENT_DIRS = {
    "Naive RAG": "taxonomy_automated",
    "DOCRAG": "docrag",
    "DOCRAG with Entity Augmentation": "docaug_entity",
    "DOCRAG with Context Augmentation": "docaug_desc",
    "DOCRAG with Context and Entity Augmentation": "docaug_context_entity",
    "Entity Level RAG Fusion": "ragfusion_entity",
}

NEW_ANALYSIS_COLS = [
    "initial_retrieval_success",
    "initial_predicted_db",
    "initial_error_bucket",
    "initial_classified_gold_pairs",
    "initial_classified_retrieval_pairs",
    "repaired_retrieval_success",
    "repaired_predicted_db",
    "repaired_error_bucket",
    "repaired_classified_gold_pairs",
    "repaired_classified_retrieval_pairs",
]


NORMALIZED_REQUIRED_COLS = {
    "idx",
    "question",
    "db_id",
    "dataset",
    "split",
    "rag_type",
    "method",
    "reference_sql",
    "initial_sql",
    "initial_error",
    "repaired_sql",
    "repair_error",
    "correct_after",
    "top_databases"
}

# ---------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------

def find_repair_csv_files(
    method: str,
    dataset: str,
    split: str,
    rag_type: str,
    only_most_recent: bool = True,
    *,
    repair_root: Path = REPAIR_PATH,
) -> list[Path]:
    """
    Find repair-method CSV files for a specific method, dataset,
    split, and experiment.

    Files are sorted using timestamp naming convention
    (newest first).

    Directory format:
    error_repair_methods/{method_dir}/{dataset}/{split}/{experiment_dir}/
    """

    method_dir = METHOD_DIRS[method]
    experiment_dir = EXPERIMENT_DIRS[rag_type]

    root = repair_root / method_dir / dataset / split / experiment_dir

    if not root.exists():
        return []

    validate_timestamped_csvs(root)

    sorted_names = sort_files_by_date(str(root))

    sorted_csvs = [
        root / name
        for name in sorted_names
        if name.endswith(".csv")
    ]

    if only_most_recent:
        return sorted_csvs[:1]

    return sorted_csvs


def discover_available_options(repair_root: Path = REPAIR_PATH) -> tuple[list[str], list[str]]:
    """Infer available datasets and splits from the directory tree."""
    datasets = set()
    splits = set()

    for method_dir in METHOD_DIRS.values():
        method_root = repair_root / method_dir
        if not method_root.exists():
            continue

        for dataset_path in method_root.iterdir():
            if dataset_path.is_dir():
                datasets.add(dataset_path.name)
                for split_path in dataset_path.iterdir():
                    if split_path.is_dir():
                        splits.add(split_path.name)

    return sorted(datasets), sorted(splits)


def select_repair_root() -> Path:
    roots = {"Original labels": REPAIR_PATH}
    if REFINED_REPAIR_PATH.is_dir():
        roots = {"Refined labels": REFINED_REPAIR_PATH, **roots}
    selection = st.sidebar.selectbox("Repair labels", list(roots))
    return roots[selection]


# ---------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------

def normalize_correct(value) -> int:
    """Convert common correctness encodings to integer 0/1."""
    if pd.isna(value):
        return 0

    if isinstance(value, str):
        value = value.strip().lower()
        if value in {"1", 1}:
            return 1
        if value in {"0", 0}:
            return 0

    return int(value)


def normalize_error(value) -> str:
    """Normalize empty, NaN, and whitespace-only error fields."""
    if pd.isna(value):
        return ""
    return str(value).strip()


def has_error(value) -> int:
    """Return 1 if an error message is present, else 0."""
    return int(normalize_error(value) != "")


def read_many_csvs(paths: list[Path]) -> pd.DataFrame:
    """Read and concatenate multiple CSV files."""
    if not paths:
        return pd.DataFrame()

    frames = []
    for path in paths:
        temp = read_analysis_csv(path)
        temp["source_file"] = str(path)
        frames.append(temp)

    return pd.concat(frames, ignore_index=True)


def optional_column(df: pd.DataFrame, column: str, default=pd.NA):
    """Return a dataframe column when present, otherwise a default Series."""
    if column in df.columns:
        return df[column]

    if isinstance(default, pd.Series):
        return default.reindex(df.index)

    return pd.Series([default] * len(df), index=df.index)


def repair_analysis_columns(df: pd.DataFrame, repair_prefix: str | None = None) -> dict:
    """
    Map classified repair columns to the normalized initial/repaired schema.

    Newer classified CSVs already use initial_* and repaired_* columns. Older
    method-specific CSVs used a single error_bucket-style analysis block, so we
    treat that as the initial classification and leave repaired classification
    blank unless a repair-prefixed column is available.
    """
    repaired_bucket_col = f"{repair_prefix}_error_bucket" if repair_prefix else "repaired_error_bucket"
    repaired_retrieval_col = f"{repair_prefix}_retrieval_success" if repair_prefix else "repaired_retrieval_success"
    repaired_predicted_db_col = f"{repair_prefix}_predicted_db" if repair_prefix else "repaired_predicted_db"
    repaired_gold_pairs_col = f"{repair_prefix}_classified_gold_pairs" if repair_prefix else "repaired_classified_gold_pairs"
    repaired_retrieval_pairs_col = f"{repair_prefix}_classified_retrieval_pairs" if repair_prefix else "repaired_classified_retrieval_pairs"

    return {
        "initial_retrieval_success": optional_column(
            df, "initial_retrieval_success", optional_column(df, "retrieval_success")
        ),
        "initial_predicted_db": optional_column(
            df, "initial_predicted_db", optional_column(df, "predicted_db")
        ),
        "initial_error_bucket": optional_column(
            df, "initial_error_bucket", optional_column(df, "error_bucket", "Unknown")
        ),
        "initial_classified_gold_pairs": optional_column(
            df, "initial_classified_gold_pairs", optional_column(df, "classified_gold_pairs")
        ),
        "initial_classified_retrieval_pairs": optional_column(
            df, "initial_classified_retrieval_pairs", optional_column(df, "classified_retrieval_pairs")
        ),
        "repaired_retrieval_success": optional_column(
            df, "repaired_retrieval_success", optional_column(df, repaired_retrieval_col)
        ),
        "repaired_predicted_db": optional_column(
            df, "repaired_predicted_db", optional_column(df, repaired_predicted_db_col)
        ),
        "repaired_error_bucket": optional_column(
            df, "repaired_error_bucket", optional_column(df, repaired_bucket_col, "Unknown")
        ),
        "repaired_classified_gold_pairs": optional_column(
            df, "repaired_classified_gold_pairs", optional_column(df, repaired_gold_pairs_col)
        ),
        "repaired_classified_retrieval_pairs": optional_column(
            df, "repaired_classified_retrieval_pairs", optional_column(df, repaired_retrieval_pairs_col)
        ),
    }


# ---------------------------------------------------------------------
# Schema-specific loaders
# ---------------------------------------------------------------------



def get_sorted_files(dataset, method, split, rag_type, only_most_recent=True):
    file_dir = (
        REPAIR_PATH
        / method
        / dataset
        / split
        / EXPERIMENT_DIRS[rag_type]
    )

    if not file_dir.exists():
        return []

    sorted_names = sort_files_by_date(file_dir)

    sorted_csvs = [
        file_dir / name
        for name in sorted_names
        if name.endswith(".csv")
    ]

    if only_most_recent:
        return sorted_csvs[:1]

    return sorted_csvs


def load_normalized_repair(paths: list[Path]) -> pd.DataFrame:
    df = read_many_csvs(paths)

    if df.empty:
        return pd.DataFrame()

    if not NORMALIZED_REQUIRED_COLS.issubset(set(df.columns)):
        return pd.DataFrame()

    df["initial_error"] = df["initial_error"].apply(normalize_error)
    df["repair_error"] = df["repair_error"].apply(normalize_error)
    df["correct_after"] = df["correct_after"].apply(normalize_correct)

    for col, values in repair_analysis_columns(df).items():
        df[col] = values

    return df

def require_columns(df: pd.DataFrame, required: list[str], method: str, paths: list[Path]) -> bool:
    """Validate schema and show a warning instead of silently failing."""

    missing = [col for col in required if col not in df.columns]

    if not missing:
        return True

    st.warning(
        f"{method} files were found but skipped because required columns are missing: "
        f"{missing}. Files: {[str(p) for p in paths]}"
    )

    return False

def load_dinsql(paths: list[Path], dataset: str, split: str, rag_type: str) -> pd.DataFrame:
    df = read_many_csvs(paths)
    if df.empty:
        return pd.DataFrame()

    analysis_cols = repair_analysis_columns(df, repair_prefix="gentle")

    gentle = pd.DataFrame({
        "idx": df["idx"],
        "question": df["question"],
        "db_id": df["db_id"],
        "dataset": dataset,
        "split": split,
        "rag_type": rag_type,
        "method": "DIN-SQL Gentle",
        "reference_sql": df["reference_sql"],
        "initial_sql": df["initial_generated_sql"],
        "initial_error": df["error_before_fix"].apply(normalize_error),
        "repaired_sql": df["gentle_fix"],
        "repair_error": df["gentle_error"].apply(normalize_error),
        "correct_after": df["gentle_result"].apply(normalize_correct),
        "top_databases": df.get("top_databases", ""),
        "source_file": df["source_file"],
        **analysis_cols,
    })

    analysis_cols = repair_analysis_columns(df, repair_prefix="generic")

    generic = pd.DataFrame({
        "idx": df["idx"],
        "question": df["question"],
        "db_id": df["db_id"],
        "dataset": dataset,
        "split": split,
        "rag_type": rag_type,
        "method": "DIN-SQL Generic",
        "reference_sql": df["reference_sql"],
        "initial_sql": df["initial_generated_sql"],
        "initial_error": df["error_before_fix"].apply(normalize_error),
        "repaired_sql": df["generic_fix"],
        "repair_error": df["generic_error"].apply(normalize_error),
        "correct_after": df["generic_result"].apply(normalize_correct),
        "top_databases": df.get("top_databases", ""),
        "source_file": df["source_file"],
        **analysis_cols,
    })

    out = pd.concat([gentle, generic], ignore_index=True)

    return out


def load_scriptsmith(paths: list[Path], dataset: str, split: str, rag_type: str) -> pd.DataFrame:

    df = read_many_csvs(paths)

    if df.empty:
        return pd.DataFrame()

    required = [
        "idx",
        "question",
        "db_id",
        "reference_sql",
        "initial_generated_sql",
        "error_before_fix",
        "feedback_response",
        "repaired_generated_sql",
        "error_after_fix",
        "correct",

    ]

    if not require_columns(df, required, "ScriptSmith", paths):
        return pd.DataFrame()

    out = pd.DataFrame({
        "idx": df["idx"],
        "question": df["question"],
        "db_id": df["db_id"],
        "dataset": dataset,
        "split": split,
        "rag_type": rag_type,
        "method": "ScriptSmith",
        "reference_sql": df["reference_sql"],
        "initial_sql": df["initial_generated_sql"],
        "initial_error": df["error_before_fix"].apply(normalize_error),
        "feedback_response": df["feedback_response"],
        "repaired_sql": df["repaired_generated_sql"],
        "repair_error": df["error_after_fix"].apply(normalize_error),
        "correct_after": df["correct"].apply(normalize_correct),
        "top_databases": df["top_databases"] if "top_databases" in df.columns else "",
        "source_file": df["source_file"],
        **repair_analysis_columns(df),
    })

    return out


def load_risr(paths: list[Path], dataset: str, split: str, rag_type: str) -> pd.DataFrame:
    df = read_many_csvs(paths)
    if df.empty:
        return pd.DataFrame()

    out = pd.DataFrame({
        "idx": df["idx"],
        "question": df["question"],
        "db_id": df["db_id"],
        "dataset": dataset,
        "split": split,
        "rag_type": rag_type,
        "method": "RISR",
        "reference_sql": df["reference_sql"],
        "initial_sql": df["initial_generated_sql"],
        "initial_error": df["error_before_fix"].apply(normalize_error),
        "repaired_sql": df["repaired_generated_sql"],
        "repair_error": df["error_after_fix"].apply(normalize_error),
        "correct_after": df["correct"].apply(normalize_correct),
        "top_databases": df.get("top_databases", ""),
        "source_file": df["source_file"],
        **repair_analysis_columns(df),
    })

    return out

def classify_execution_error(error_text):
    if error_text is None or pd.isna(error_text):
        return "No error"

    error_text = str(error_text).strip()
    lower_error = error_text.lower()

    if lower_error == "" or lower_error in {"none", "nan", "no error"}:
        return "No error"

    if lower_error.startswith("result mismatch"):
        return "Result mismatch"

    if lower_error.startswith("no such table") or "no such table" in lower_error:
        return "No such table"

    if lower_error.startswith("no such column") or "no such column" in lower_error:
        return "No such column"

    if "syntax error" in lower_error:
        return "Syntax error"

    if "ambiguous column" in lower_error:
        return "Ambiguous column"

    if "misuse of aggregate" in lower_error:
        return "Aggregate misuse"

    if "no such function" in lower_error:
        return "No such function"

    return "Other execution error"
