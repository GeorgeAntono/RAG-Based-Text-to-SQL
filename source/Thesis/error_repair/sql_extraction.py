import re
from typing import Set,Tuple,Optional,Dict
import os
import sys

from document_loader.documentation_db_matching import preload_db_schemas


def suppress_prints():
    sys.stdout = open(os.devnull, 'w')

def enable_prints():
    sys.stdout = sys.__stdout__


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
    suppress_prints()
    try:
        tables_used, resolved_columns, db_tables_used = extract_tables_columns_with_aliases(sql)

        explicit_dbs = {db for db, _ in db_tables_used}

        if len(explicit_dbs) == 1:
            explicit_db = next(iter(explicit_dbs))

            if explicit_db in db_documents:
                return explicit_db

        print(f"Detected tables: {tables_used}")
        print(f"Resolved columns: {resolved_columns}")

        best_score = -1
        best_db = None

        for db_name, db_info in db_documents.items():
            db_id = db_info.get("metadata", {}).get("db", db_name)
            schema_str = db_info.get("schema", "")
            #print(f"\n[DEBUG] DB: {db_id}")
            #print(f"[DEBUG] Schema string preview:\n{schema_str[:350]}...")
            table_metadata = db_info.get("metadata", {}).get("tables", {})
            parsed_columns = parse_columns_from_schema(schema_str)

            schema_tables = {table.lower() for table in table_metadata.keys()}
            tables_used_lower = {table.lower() for table in tables_used}
            table_overlap = tables_used_lower & schema_tables
            #print(f"[DEBUG] Table overlap: {table_overlap}")
            #print(f"[DEBUG] Schema tables: {schema_tables}")
            #print(f"[DEBUG] Detected (lowercased) tables: {tables_used_lower}")
            if not table_overlap:
                continue

            column_score = 0
            for table in table_overlap:
                db_columns = parsed_columns.get(table, set())
                print(f"[DEBUG] Table: {table}")
                print(f"[DEBUG] Columns in DB: {db_columns}")
                print(f"[DEBUG] Resolved columns: {resolved_columns}")

                matched = []
                for tbl, col in resolved_columns:
                    if tbl.lower() == table:
                        col_lower = col.lower()
                        if col_lower in db_columns:
                            print(f"Found this column: {col_lower} in table {table}!")
                            matched.append(1)

                column_score += sum(matched)

            if column_score == 0:
                total_score = len(table_overlap)  # light base score, enough to break ties
            else:
                total_score = len(table_overlap) + 10 * column_score
            print(f"> DB: {db_id} | Tables matched: {table_overlap} | Score: {total_score}")

            if total_score > best_score:
                best_score = total_score
                best_db = db_id
        return best_db
    finally:
        enable_prints()

def extract_sql_table_references(sql: str) -> Dict[str, set]:
    """
    Extract table references from SQL.

    Returns:
    {
        "tables": {"singer", "song"},
        "db_table_refs": {("concert_singer", "singer"), ("singer", "song")},
        "explicit_dbs": {"concert_singer", "singer"}
    }
    """
    sql = sql.lower()

    ident = r"[a-zA-Z_][a-zA-Z0-9_]*"

    tables = set()
    db_table_refs = set()

    # FROM/JOIN db.table AS alias OR FROM/JOIN table AS alias
    from_join_matches = re.findall(
        rf"\b(from|join)\s+((?:{ident}\.)?{ident})\s*(?:as\s+)?({ident})?",
        sql,
        flags=re.IGNORECASE,
    )

    for _, table_ref, _alias in from_join_matches:
        table_ref = table_ref.lower()

        if "." in table_ref:
            db_name, table_name = table_ref.split(".", 1)
            db_table_refs.add((db_name, table_name))
            tables.add(table_name)
        else:
            tables.add(table_ref)

    explicit_dbs = {db for db, _ in db_table_refs}

    return {
        "tables": tables,
        "db_table_refs": db_table_refs,
        "explicit_dbs": explicit_dbs,
    }

def build_table_to_dbs(db_documents: dict) -> Dict[str, Set[str]]:
    """
    Builds mapping:
    {
        "singer": {"concert_singer", "singer"},
        "song": {"singer"}
    }
    """
    table_to_dbs = {}

    for db_name, db_info in db_documents.items():
        metadata = db_info.get("metadata", {})
        db_id = metadata.get("db", db_name).lower()
        tables = metadata.get("tables", {})

        for table_name in tables.keys():
            table_lower = table_name.lower()
            table_to_dbs.setdefault(table_lower, set()).add(db_id)

    return table_to_dbs

def detect_cross_db_mixing(
    generated_sql: str,
    db_documents: dict,
    retrieved_table_pairs: Set[Tuple[str, str]] = None,
) -> dict:
    """
    Detects whether generated SQL mixes schema elements from multiple databases.
    """

    refs = extract_sql_table_references(generated_sql)

    tables_used = refs["tables"]
    explicit_dbs = refs["explicit_dbs"]
    db_table_refs = refs["db_table_refs"]

    table_to_dbs = build_table_to_dbs(db_documents)

    evidence = {
        "tables_used": sorted(tables_used),
        "explicit_dbs": sorted(explicit_dbs),
        "db_table_refs": sorted(db_table_refs),
        "candidate_dbs_by_table": {},
        "databases_used": set(),
        "is_cross_db_mixing": False,
        "reason": None,
    }

    # Case 1: SQL explicitly references multiple DBs
    if len(explicit_dbs) > 1:
        evidence["databases_used"] = set(explicit_dbs)
        evidence["is_cross_db_mixing"] = True
        evidence["reason"] = "explicit_multiple_db_prefixes"
        evidence["databases_used"] = sorted(evidence["databases_used"])
        return evidence

    # Case 2: Resolve table names to possible database owners
    databases_used = set()

    for table in tables_used:
        candidate_dbs = table_to_dbs.get(table, set())

        # Optional: restrict to retrieved DBs if retrieval context is provided
        if retrieved_table_pairs:
            retrieved_dbs = {db for db, _ in retrieved_table_pairs}
            candidate_dbs = candidate_dbs & retrieved_dbs

        evidence["candidate_dbs_by_table"][table] = sorted(candidate_dbs)

        if len(candidate_dbs) == 1:
            databases_used |= candidate_dbs

    evidence["databases_used"] = databases_used

    # Case 3: SQL uses tables that uniquely map to different DBs
    if len(databases_used) > 1:
        evidence["is_cross_db_mixing"] = True
        evidence["reason"] = "tables_resolve_to_multiple_databases"

    evidence["databases_used"] = sorted(evidence["databases_used"])

    return evidence

def detect_cross_db_mixing_oracle_free(
    generated_sql: str,
    db_documents: dict,
    retrieved_table_pairs: Set[Tuple[str, str]] = None,
) -> dict:
    refs = extract_sql_table_references(generated_sql)

    tables_used = refs["tables"]
    explicit_dbs = refs["explicit_dbs"]
    db_table_refs = refs["db_table_refs"]

    table_to_dbs = build_table_to_dbs(db_documents)

    evidence = {
        "tables_used": sorted(tables_used),
        "explicit_dbs": sorted(explicit_dbs),
        "db_table_refs": sorted(db_table_refs),
        "candidate_dbs_by_table": {},
        "common_candidate_dbs": [],
        "is_cross_db_mixing": False,
        "reason": None,
    }

    # Explicit db prefixes: db1.table + db2.table
    if len(explicit_dbs) > 1:
        evidence["is_cross_db_mixing"] = True
        evidence["reason"] = "explicit_multiple_db_prefixes"
        return evidence

    retrieved_dbs = None
    if retrieved_table_pairs:
        retrieved_dbs = {db.lower() for db, _ in retrieved_table_pairs}

    candidate_sets = []

    for table in tables_used:
        candidate_dbs = {
            db.lower()
            for db in table_to_dbs.get(table.lower(), set())
        }

        if retrieved_dbs is not None:
            candidate_dbs = candidate_dbs & retrieved_dbs

        evidence["candidate_dbs_by_table"][table] = sorted(candidate_dbs)

        if candidate_dbs:
            candidate_sets.append(candidate_dbs)

    # Unknown tables cannot prove cross-db mixing
    if not candidate_sets:
        evidence["reason"] = "no_resolvable_tables"
        return evidence

    common_dbs = set.intersection(*candidate_sets)

    evidence["common_candidate_dbs"] = sorted(common_dbs)

    # If no single DB can explain all referenced tables, then cross-db mixing
    if not common_dbs:
        evidence["is_cross_db_mixing"] = True
        evidence["reason"] = "no_single_database_contains_all_tables"
    else:
        evidence["reason"] = "single_database_can_explain_all_tables"

    return evidence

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
            print(f"[DEBUG] Table: {table}")
            print(f"[DEBUG] Columns in DB: {db_columns}")
            print(f"[DEBUG] Resolved columns: {resolved_columns}")

            matched = []
            for tbl, col in resolved_columns:
                if tbl.lower() == table:
                    col_lower = col.lower()
                    if col_lower in db_columns:
                        print(f"Found this column: {col_lower} in table {table}!")
                        matched.append(1)

            column_score += sum(matched)

        if column_score == 0:
            total_score = len(table_overlap)
        else:
            total_score = len(table_overlap) + 10 * column_score
        print(f"> DB: {db_id} | Tables matched: {table_overlap} | Score: {total_score}")

        if total_score > best_score:
            best_score = total_score
            best_db = db_id

    # post-processing
    if best_db and banned_dbs and best_db in banned_dbs:
        print(f"Predicted DB '{best_db}' is banned. Picking first available from retrieved window.")
        if retrieved_dbs:
            for candidate_db in retrieved_dbs:
                if candidate_db not in banned_dbs:
                    print(f"Fallback selected DB: {candidate_db}")
                    return candidate_db
            print("No non-banned databases left in retrieval. Returning None.")
            return None  # if nothing is left
        else:
            print("No retrieval window provided. Returning None.")
            return None

    return best_db

if __name__ == "__main__":
    # RARE EDGE CASE
    sql = "SELECT driver FROM driver"
    db_documents = preload_db_schemas()

    predicted_db = disambiguate_db_with_aliases(sql, db_documents)
    print(f"\n Predicted DB: {predicted_db}")
    assert predicted_db == "car_racing", "Test failed! Expected car_racing."


    sql = "SELECT T1.Stadium FROM institution_sports as T1 INNER JOIN Championship as T2 ON T1.Institution_ID=T2.Institution_ID ORDER BY T1.Capacity DESC"

    predicted_db = disambiguate_db_with_aliases(sql, db_documents)
    print(f"\n Predicted DB: {predicted_db}")
    assert predicted_db == "institution_sports", "Test failed! Expected institution_sports."

    sql = "SELECT T1.distance FROM Direct_distance AS T1 INNER JOIN City AS T2 ON T1.city1_code = T2.city_code INNER JOIN City AS T3 ON T1.city2_code = T3.city_code WHERE (T2.city_name = 'Boston' AND T3.city_name = 'Newark') OR (T2.city_name = 'Newark' AND T3.city_name = 'Boston');"

    predicted_db = disambiguate_db_with_aliases(sql, db_documents)
    print(f"\n Predicted DB: {predicted_db}")
    assert predicted_db == "address_1", "Test failed! Expected address_1."

    sql = "SELECT T1.city_code FROM City AS T1 JOIN Direct_distance AS T2 ON T1.city_code = T2.city1_code WHERE T2.distance > (SELECT AVG(distance) FROM Direct_distance WHERE distance IS NOT NULL) UNION SELECT T1.city_code FROM City AS T1 JOIN Direct_distance AS T2 ON T1.city_code = T2.city2_code WHERE T2.distance > (SELECT AVG(distance) FROM Direct_distance WHERE distance IS NOT NULL);"
    predicted_db = disambiguate_db_with_aliases(sql, db_documents)
    print(f"\n Predicted DB: {predicted_db}")
    assert predicted_db == "address_1", "Test failed! Expected address_1."

    sql = "SELECT T1.distance FROM Direct_distance AS T1 WHERE (T1.city1_code = (SELECT T2.city_code FROM Student AS T2 WHERE T2.Fname = 'Linda' AND T2.LName = 'Smith') AND T1.city2_code = (SELECT T3.city_code FROM Student AS T3 WHERE T3.Fname = 'Tracy' AND T3.LName = 'Kim')) OR (T1.city1_code = (SELECT T2.city_code FROM Student AS T2 WHERE T2.Fname = 'Tracy' AND T2.LName = 'Kim') AND T1.city2_code = (SELECT T3.city_code FROM Student AS T3 WHERE T3.Fname = 'Linda' AND T3.LName = 'Smith'))"
    predicted_db = disambiguate_db_with_aliases(sql, db_documents)
    print(f"\n Predicted DB: {predicted_db}")
    assert predicted_db == "address_1", "Test failed! Expected address_1."
