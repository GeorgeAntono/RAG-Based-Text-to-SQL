import json
import ast
import csv
csv.field_size_limit(10**7)
from typing import Any, Dict, List, Tuple
from pipelines.docrag_utils import build_docrag_schema_strings, extract_schema_info
import re
from pathlib import Path
# Load error taxonomy excluding F1-F4
def load_filtered_taxonomy(filepath, gold_err_idx):
    filtered_data = []
    with open(filepath, newline='', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            idx = int(row.get("idx", "").strip())
            if row["correct"] in (1, "1"):
                continue
            if idx in gold_err_idx:
                continue
            if row["error"].lower().startswith("result mismatch"):
                continue
            filtered_data.append(row)
    return filtered_data

def safe_literal_eval(value: Any, default: Any = None) -> Any:
    if value is None:
        return default

    if isinstance(value, (list, dict, tuple)):
        return value

    if not isinstance(value, str):
        return default

    value = value.strip()

    if not value:
        return default

    try:
        return ast.literal_eval(value)
    except Exception:
        try:
            return json.loads(value)
        except Exception:
            return default

def reconstruct_context_from_top_databases(
    row: Dict[str, Any],
    db_documents: Dict[str, Any],
) -> Tuple[str, str, str, List[str]]:
    """
    Prefer saved context if present. Otherwise reconstruct from saved top_databases.

    This avoids rerunning FAISS retrieval.
    """

    saved_evidence = row.get("evidence", "")
    saved_desc_str = row.get("desc_str", "")
    saved_fk_str = row.get("fk_str", "")

    if saved_evidence and saved_desc_str and saved_fk_str:
        top_databases = safe_literal_eval(row.get("top_databases"), default=[])
        return saved_evidence, saved_desc_str, saved_fk_str, top_databases

    top_databases = safe_literal_eval(row.get("top_databases"), default=[])

    if not isinstance(top_databases, list):
        top_databases = []

    normalized_top_databases = []

    for item in top_databases:
        if isinstance(item, str):
            normalized_top_databases.append(item)
        elif isinstance(item, dict):
            db_name = (
                item.get("database_name")
                or item.get("db_id")
                or item.get("database")
                or item.get("db_name")
            )
            if db_name:
                normalized_top_databases.append(db_name)
        elif isinstance(item, (list, tuple)) and len(item) > 0:
            normalized_top_databases.append(item[0])

    normalized_top_databases = list(dict.fromkeys(normalized_top_databases))

    if not normalized_top_databases:
        fallback_db_id = row.get("db_id")
        if fallback_db_id:
            normalized_top_databases = [fallback_db_id]

    matched_schemas = extract_schema_info(
        db_documents=db_documents,
        top_databases=normalized_top_databases,
    )

    evidence, desc_str, fk_str = build_docrag_schema_strings(
        db_documents=db_documents,
        matched_schemas=matched_schemas,
    )

    return evidence, desc_str, fk_str, normalized_top_databases

def clean_sql(model_output: str) -> str:
    if model_output is None:
        return ""

    text = model_output.strip()

    match = re.search(
        r"```(?:sql|sqlite)?\s*(.*?)```",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    if match:
        return match.group(1).strip()

    text = re.sub(r"^```(?:sql|sqlite)?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text).strip()

    return text

import re

def extract_sql_from_response(response: str) -> str:
    if not response:
        return ""

    text = response.strip()

    # 1. Prefer fenced code blocks
    fenced = re.findall(
        r"```(?:sql|sqlite)?\s*(.*?)```",
        text,
        flags=re.IGNORECASE | re.DOTALL
    )
    if fenced:
        text = fenced[-1].strip()

    # 2. Remove leading markdown/comment-only lines
    lines = text.splitlines()
    cleaned_lines = []

    for line in lines:
        stripped = line.strip()

        if not stripped:
            continue

        # remove comment/header lines before SQL
        if stripped.startswith("--") and not cleaned_lines:
            continue

        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines).strip()

    # 3. Find actual SQL start
    match = re.search(
        r"\b(SELECT|WITH)\b",
        text,
        flags=re.IGNORECASE
    )

    if not match:
        return text

    sql = text[match.start():].strip()

    # 4. Cut off after first semicolon if present
    if ";" in sql:
        sql = sql[:sql.find(";") + 1]

    return sql.strip()

def get_existing_output_state(output_csv: Path):
    processed_ids = set()

    if output_csv.exists() and output_csv.stat().st_size > 0:
        with open(output_csv, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("idx"):
                    processed_ids.add(int(row["idx"]))

    last_idx = max(processed_ids) if processed_ids else -1
    return processed_ids, last_idx