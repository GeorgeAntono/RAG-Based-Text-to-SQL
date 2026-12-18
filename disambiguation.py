"""Journal disambiguation functions from Thesis/error_repair/sql_extraction.py.
Only the functions used by the benchmark are retained. Debug printing and
stdout redirection are removed. Cache the parse of each static schema.
"""

import re
from functools import lru_cache
from typing import Set, Tuple


def extract_tables_columns_with_aliases(
    sql: str
) -> Tuple[Set[str], Set[Tuple[str, str]], Set[Tuple[str, str]]]:

    sql = sql.lower()
    alias_map = {}

    IDENT = r"[a-zA-Z_][a-zA-Z0-9_]*"

    skip_keywords = {
        "select", "from", "join", "left", "right", "inner", "outer", "full",
        "on", "where", "group", "by", "order", "limit", "offset",
        "and", "or", "not", "as", "desc", "asc",
        "avg", "min", "max", "sum", "count",
        "having", "in", "like", "between", "is", "null", "distinct",
        "case", "when", "then", "else", "end",
        "union", "intersect", "except",
    }

    db_tables_used = set()
    tables_used = set()

    table_matches = re.findall(
        rf"\b(from|join)\s+((?:{IDENT}\.)?{IDENT})\s*(?:as\s+)?({IDENT})?",
        sql
    )

    for _, table_ref, alias in table_matches:
        if "." in table_ref:
            db_name, table_name = table_ref.split(".", 1)
            db_tables_used.add((db_name, table_name))
        else:
            table_name = table_ref

        tables_used.add(table_name)

        if alias and alias != table_name and alias not in skip_keywords:
            alias_map[alias] = table_name

    qualified_refs = re.findall(
        rf"\b({IDENT})\.({IDENT})\b",
        sql
    )

    resolved_columns = set()

    for alias, col in qualified_refs:
        table = alias_map.get(alias, alias)

        # skip db.table references such as bakery_1.items
        if (alias, col) in db_tables_used:
            continue

        resolved_columns.add((table, col))

    all_tokens = re.findall(rf"\b({IDENT})\b", sql)

    unqualified_cols = {
        token
        for token in all_tokens
        if token not in skip_keywords
        and token not in tables_used
        and token not in alias_map
        and token not in alias_map.values()
        and token not in {db for db, _ in db_tables_used}
    }

    for col in unqualified_cols:
        for table in tables_used:
            resolved_columns.add((table, col))

    return tables_used, resolved_columns, db_tables_used


@lru_cache(maxsize=None)
def parse_columns_from_schema(schema_str: str) -> dict:
    db_columns = {}  # {table_name: set(column_names)}

    current_table = None
    for line in schema_str.splitlines():
        table_match = re.match(r"Table:\s+(\w+)", line)
        column_match = re.match(r"\s*-\s+(\w+):", line)

        if table_match:
            current_table = table_match.group(1).lower()
            db_columns[current_table] = set()
        elif column_match and current_table:
            column_name = column_match.group(1).lower()
            db_columns[current_table].add(column_name)

    return db_columns

def disambiguate_db_with_aliases(sql: str, db_documents: dict) -> str:
    tables_used, resolved_columns, db_tables_used = extract_tables_columns_with_aliases(sql)

    explicit_dbs = {db for db, _ in db_tables_used}

    if len(explicit_dbs) == 1:
        explicit_db = next(iter(explicit_dbs))

        if explicit_db in db_documents:
            return explicit_db


    best_score = -1
    best_db = None

    for db_name, db_info in db_documents.items():
        db_id = db_info.get("metadata", {}).get("db", db_name)
        schema_str = db_info.get("schema", "")
        table_metadata = db_info.get("metadata", {}).get("tables", {})
        parsed_columns = parse_columns_from_schema(schema_str)

        schema_tables = {table.lower() for table in table_metadata.keys()}
        tables_used_lower = {table.lower() for table in tables_used}
        table_overlap = tables_used_lower & schema_tables
        if not table_overlap:
            continue

        column_score = 0
        for table in table_overlap:
            db_columns = parsed_columns.get(table, set())

            matched = []
            for tbl, col in resolved_columns:
                if tbl.lower() == table:
                    col_lower = col.lower()
                    if col_lower in db_columns:
                        matched.append(1)

            column_score += sum(matched)

        if column_score == 0:
            total_score = len(table_overlap)  # light base score, enough to break ties
        else:
            total_score = len(table_overlap) + 10 * column_score

        if total_score > best_score:
            best_score = total_score
            best_db = db_id
    return best_db


def disambiguate_db_with_aliasesv2(
    sql: str,
    db_documents: dict,
    retrieved_dbs: list = None,
    banned_dbs: set = None
) -> str:
    tables_used, resolved_columns, db_tables_used = extract_tables_columns_with_aliases(sql)


    best_score = -1
    best_db = None

    for db_name, db_info in db_documents.items():
        db_id = db_info.get("metadata", {}).get("db", db_name)
        schema_str = db_info.get("schema", "")
        table_metadata = db_info.get("metadata", {}).get("tables", {})
        parsed_columns = parse_columns_from_schema(schema_str)

        schema_tables = {table.lower() for table in table_metadata.keys()}
        tables_used_lower = {table.lower() for table in tables_used}
        table_overlap = tables_used_lower & schema_tables

        if not table_overlap:
            continue

        column_score = 0

        for table in table_overlap:
            db_columns = parsed_columns.get(table, set())

            matched = []
            for tbl, col in resolved_columns:
                if tbl.lower() == table:
                    col_lower = col.lower()
                    if col_lower in db_columns:
                        matched.append(1)

            column_score += sum(matched)

        if column_score == 0:
            total_score = len(table_overlap)
        else:
            total_score = len(table_overlap) + 10 * column_score

        if total_score > best_score:
            best_score = total_score
            best_db = db_id

    # post-processing
    if best_db and banned_dbs and best_db in banned_dbs:
        if retrieved_dbs:
            for candidate_db in retrieved_dbs:
                if candidate_db not in banned_dbs:
                    return candidate_db
            return None  # if nothing is left
        else:
            return None

    return best_db
