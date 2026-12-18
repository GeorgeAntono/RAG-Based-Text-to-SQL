import re
import json
from error_repair.sql_extraction import extract_tables_columns_with_aliases


def extract_sql(text: str) -> str:
    """
    Extract a single executable SQL statement from model output.
    Handles markdown code fences, prose before/after, and trailing commentary.
    """
    if not text:
        return ""

    text = text.strip()

    # 1. Prefer fenced ```sql ... ``` or ``` ... ```
    code_block_patterns = [
        r"```sql\s*(.*?)```",
        r"```sqlite\s*(.*?)```",
        r"```\s*(.*?)```",
    ]

    for pattern in code_block_patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if match:
            candidate = match.group(1).strip()
            return clean_sql(candidate)

    # 2. Otherwise try to find first SELECT/WITH/... until the last semicolon
    sql_start = re.search(r"\b(WITH|SELECT|INSERT|UPDATE|DELETE)\b", text, flags=re.IGNORECASE)
    if sql_start:
        candidate = text[sql_start.start():].strip()

        # If there is at least one semicolon, keep only through the first full statement.
        semicolon_pos = candidate.find(";")
        if semicolon_pos != -1:
            candidate = candidate[:semicolon_pos + 1]

        return clean_sql(candidate)

    # 3. Fallback: return cleaned raw text
    return clean_sql(text)


def clean_sql(sql: str) -> str:
    """
    Clean extracted SQL for execution.
    """
    sql = sql.strip()

    # Remove accidental leading language tags
    sql = re.sub(r"^(sql|sqlite)\s*", "", sql, flags=re.IGNORECASE)

    # Remove surrounding backticks if any survived
    sql = sql.strip("`").strip()

    # Remove prose lines before actual SQL
    lines = sql.splitlines()
    filtered_lines = []
    started = False

    for line in lines:
        if not started and re.search(r"\b(WITH|SELECT|INSERT|UPDATE|DELETE)\b", line, flags=re.IGNORECASE):
            started = True
        if started:
            filtered_lines.append(line)

    sql = "\n".join(filtered_lines).strip()

    # Keep only first SQL statement if extra text follows
    semicolon_pos = sql.find(";")
    if semicolon_pos != -1:
        sql = sql[:semicolon_pos + 1]

    return sql.strip()

def get_gold_table_pairs(reference_sql: str, db_id: str):
    """
    Extract required tables from gold SQL and attach the known gold db_id.
    """
    gold_tables, _, _ = extract_tables_columns_with_aliases(reference_sql)
    return {(db_id.lower(), table.lower()) for table in gold_tables}

def get_gold_column_triples(reference_sql: str, db_id: str):
    gold_tables, gold_columns, _ = extract_tables_columns_with_aliases(reference_sql)
    triples = set()
    for table, columns in gold_columns:
        triples.add((db_id.lower(), table.lower(), columns.lower()))
    return triples

def extract_table_names(sql_query):
    sql_query = sql_query.replace('`', '')
    table_names = re.findall(r'FROM\s+([\w]+)', sql_query, re.IGNORECASE) + \
                  re.findall(r'JOIN\s+([\w]+)', sql_query, re.IGNORECASE)
    return set(table_names)

"""
def get_retrieved_table_pairs(results):
    retrieved_pairs = set()

    for hits in results:
        for hit in hits:
            metadata_json = hit.entity.get("metadata")
            metadata = json.loads(metadata_json) if isinstance(metadata_json, str) else metadata_json

            db = metadata.get("db")
            table = metadata.get("table")
            if db and table:
                retrieved_pairs.add((db.lower(), table.lower()))

    return retrieved_pairs
"""

def get_retrieved_table_pairs(results):
    """
    Convert FAISS retrieval results into a set of (db, table) pairs.
    """
    retrieved_pairs = set()

    for result in results:
        metadata = result.get("metadata", {})

        if isinstance(metadata, str):
            metadata = json.loads(metadata)

        db = metadata.get("db") or metadata.get("db_id") or metadata.get("database_name")
        table = metadata.get("table") or metadata.get("table_name")

        if db and table:
            retrieved_pairs.add((str(db).lower(), str(table).lower()))

    return retrieved_pairs

def is_retrieval_success(gold_table_pairs, retrieved_table_pairs):
    """
    Retrieval is successful if all gold tables are present in the retrieved context.
    """
    return gold_table_pairs.issubset(retrieved_table_pairs)