import pandas as pd
from error_classification.error_classification_faiss import classify_error_type_docrag
from pathlib import Path
import ast

CANONICAL_COLS = [
    "idx", "question", "db_id",
    "dataset", "split", "rag_type", "method",
    "reference_sql",
    "initial_sql", "initial_error",
    "repaired_sql", "repair_error", "correct_after",
    "top_databases", "source_file",
]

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
        temp = pd.read_csv(path)
        temp["source_file"] = str(path)
        frames.append(temp)

    return pd.concat(frames, ignore_index=True)


def require_columns(df: pd.DataFrame, required: list[str], method: str, paths: list[Path]) -> bool:
    """Validate schema and show a warning instead of silently failing."""

    missing = [col for col in required if col not in df.columns]

    if not missing:
        return True

    return False


def load_dinsql(input_csv: Path, dataset: str, split: str, rag_type: str) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    if df.empty:
        return pd.DataFrame()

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
    })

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
    })

    return pd.concat([gentle, generic], ignore_index=True)


def load_scriptsmith(input_csv: Path, dataset: str, split: str, rag_type: str) -> pd.DataFrame:

    df = pd.read_csv(input_csv)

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

    return pd.DataFrame({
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
    })


def load_risr(input_csv: Path, dataset: str, split: str, rag_type: str) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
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
        "initial_top_databases": df.get("initial_top_databases", ""),
    })

    optional_cols = ["attempts", "generic_fix_flag", "cross_db_fix_flag", "attempt_trace"]
    for col in optional_cols:
        if col in df.columns:
            out[col] = df[col]
        else:
            out[col] = pd.NA

    return out



def save_enriched_repair_csv(
    df: pd.DataFrame,
    output_path: Path,
    method_dir: str,
    dataset: str,
    split: str,
    rag_type: str,
):
    out_dir = output_path / "error_repair" / method_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    out_file = out_dir / f"{dataset}_{split}_{rag_type}_{method_dir}_classified.csv"
    df.to_csv(out_file, index=False)
    print(f"Saved: {out_file}")

def enrich_with_error_classification(
    df: pd.DataFrame,
    db_documents: dict,
    method: str
) -> pd.DataFrame:
    enriched_rows = []

    for _, row in df.iterrows():
        enriched = row.to_dict()

        reference_sql = row["reference_sql"]
        generated_sql = row["initial_sql"]
        repaired_sql = row["repaired_sql"]
        db_id = row["db_id"]
        execution_error = row["repair_error"]
        results_topk = row["top_databases"]
        initial_error = row["initial_error"]


        if isinstance(results_topk, str):
            results_topk = ast.literal_eval(results_topk)

        assert isinstance(results_topk, list) and all(
            isinstance(x, str) for x in results_topk
        ), f"results_topk must be a list[str], got: {type(results_topk)} -> {results_topk}"

        if method == "risr":

            initial_dbs = row["initial_top_databases"]

            if isinstance(initial_dbs, str):
                initial_dbs = ast.literal_eval(initial_dbs)

            assert isinstance(initial_dbs, list) and all(
                isinstance(x, str) for x in initial_dbs
            ), f"Initial dbs must be a list[str], got: {type(initial_dbs)} -> {initial_dbs}"

            initial_info = classify_error_type_docrag(
                reference_sql=reference_sql,
                generated_sql=generated_sql,
                db_id=db_id,
                results=initial_dbs,
                db_documents=db_documents,
                execution_error=initial_error,
            )
        else:

            initial_info = classify_error_type_docrag(
                reference_sql=reference_sql,
                generated_sql=generated_sql,
                db_id=db_id,
                results=results_topk,
                db_documents=db_documents,
                execution_error=initial_error,
            )

        error_info = classify_error_type_docrag(
            reference_sql=reference_sql,
            generated_sql=repaired_sql,
            db_id=db_id,
            results=results_topk,
            db_documents=db_documents,
            execution_error=execution_error,
        )

        enriched["initial_retrieval_success"]= initial_info["retrieval_success"]
        enriched["initial_predicted_db"] = initial_info["predicted_db"]
        enriched["initial_error_bucket"] = initial_info["error_bucket"]
        enriched["initial_classified_gold_pairs"] = initial_info.get("gold_pairs")
        enriched["initial_classified_retrieval_pairs"] = initial_info.get("retrieval_pairs")
        enriched["repaired_retrieval_success"] = error_info["retrieval_success"]
        enriched["repaired_predicted_db"] = error_info["predicted_db"]
        enriched["repaired_error_bucket"] = error_info["error_bucket"]
        enriched["repaired_classified_gold_pairs"] = error_info.get("gold_pairs")
        enriched["repaired_classified_retrieval_pairs"] = error_info.get("retrieval_pairs")

        enriched_rows.append(enriched)

    return pd.DataFrame(enriched_rows)



def run_error_repair_analysis(
    output_path: Path,
    db_documents: dict,
    configs: list[dict],
    results_topk_lookup: dict = None,
):
    if results_topk_lookup is None:
        results_topk_lookup = {}

    all_enriched = []

    for cfg in configs:
        dataset = cfg["dataset"]
        split = cfg["split"]
        rag_type = cfg["rag_type"]

        dinsql_df = load_dinsql(
            paths=cfg.get("dinsql_paths", []),
            dataset=dataset,
            split=split,
            rag_type=rag_type,
        )

        scriptsmith_df = load_scriptsmith(
            paths=cfg.get("scriptsmith_paths", []),
            dataset=dataset,
            split=split,
            rag_type=rag_type,
        )

        risr_df = load_risr(
            paths=cfg.get("risr_paths", []),
            dataset=dataset,
            split=split,
            rag_type=rag_type,
        )

        method_frames = [
            ("dinsql", dinsql_df),
            ("scriptsmith", scriptsmith_df),
            ("risr", risr_df),
        ]

        for method_dir, df in method_frames:
            if df.empty:
                continue

            enriched_df = enrich_with_error_classification(
                df=df,
                db_documents=db_documents,
            )

            save_enriched_repair_csv(
                df=enriched_df,
                output_path=output_path,
                method_dir=method_dir,
                dataset=dataset,
                split=split,
                rag_type=rag_type,
            )

            all_enriched.append(enriched_df)

    if not all_enriched:
        return pd.DataFrame()

    combined = pd.concat(all_enriched, ignore_index=True)

    combined_dir = output_path / "error_repair"
    combined_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(combined_dir / "all_repair_methods_classified.csv", index=False)

    return combined