"""Local, detection-only checks based on MapleDoctor's SQLite error taxonomy."""

import os
import re
import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from sqlglot import exp, parse
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
from sqlglot.optimizer.scope import build_scope


Diagnostic = tuple[str, str]
LEGACY_NON_RETRIEVAL_LABELS = {"semantic_error", "semantic error", "syntax_error", "syntax error"}


def find_database(dataset: str, split: str, db_id: str) -> Path | None:
    root = os.getenv(f"{split}_{dataset}_DB_ROOT_PATH")
    if root and db_id not in {"", ".", ".."} and Path(db_id).name == db_id:
        path = (Path(root) / db_id / f"{db_id}.sqlite").resolve()
        if path.is_file():
            return path
    return None


def retrieval_succeeded(value) -> bool:
    return str(value).strip().casefold() in {"true", "1", "1.0"}


def sqlite_diagnostic(message: str) -> Diagnostic | None:
    error = message.casefold().strip()
    if re.match(r"(?:no such (?:table|column|database)|ambiguous column name)\b", error):
        return "schema_error", message
    if re.match(r"\d+(?:st|nd|rd|th) order by term does not match", error):
        return "schema_error", message
    if (
        error == "incomplete input"
        or error.startswith(("unrecognized token:", "no such function:",
                             "wrong number of arguments to function", "misuse of aggregate",
                             "misuse of window function"))
        or re.match(r"(?:near .+: )?syntax error\b", error)
        or "clause should come after union" in error
        or "do not have the same number of result columns" in error
    ):
        return "syntax_error", message
    return None


def parse_query(sql: str) -> exp.Query | None:
    try:
        statements = [statement for statement in parse(sql, read="sqlite") if statement]
    except SqlglotError:
        return None
    if len(statements) == 1 and isinstance(statements[0], exp.Query):
        return statements[0]
    return None


def probe(db: sqlite3.Connection, sql: str, values: tuple = ()) -> bool | None:
    try:
        return db.execute(sql, values).fetchone() is not None
    except sqlite3.Error:
        return None


def quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def base_columns(query: exp.Query) -> dict:
    scope = build_scope(normalize_identifiers(query.copy(), dialect="sqlite"))
    if not scope:
        return {}
    try:
        sources = scope.selected_sources
    except SqlglotError:
        return {}
    return {
        name: source.name
        for name, (_, source) in sources.items()
        if isinstance(source, exp.Table) and isinstance(source.this, exp.Identifier)
        and source.db in {"", "main"}
    }


def column_table(column: exp.Column, tables: dict, query: exp.Query) -> str | None:
    if column.table:
        return tables.get(column.table.casefold())
    if len(tables) == 1 and not query.args.get("joins"):
        return next(iter(tables.values()))
    return None


def logic_error(db: sqlite3.Connection, query: exp.Query) -> str | None:
    for comparison in query.find_all(exp.EQ):
        subquery = comparison.expression
        if not isinstance(subquery, exp.Subquery) or subquery.this.args.get("order"):
            continue
        sql = subquery.this.sql(dialect="sqlite")
        if probe(db, f"SELECT DISTINCT * FROM ({sql}) LIMIT 1 OFFSET 1"):
            return "Scalar equality discards distinct values from a multi-row subquery"

    order = query.args.get("order")
    limit = query.args.get("limit")
    if isinstance(query, exp.Select) and order and limit and limit.expression.is_int and (
        int(limit.expression.this) > 0
    ) and not any(query.args.get(key) for key in ("distinct", "group", "having", "offset", "joins")) and not (
        any(item.find(exp.AggFunc, exp.Window) for item in query.selects)
    ):
        first = order.expressions[0]
        column = first.this
        if isinstance(column, exp.Column) and first.args.get("nulls_first") and not first.args.get("desc"):
            aliases = {item.alias.casefold() for item in query.selects if item.alias}
            if (column.table or column.name.casefold() not in aliases) and column_table(
                column, base_columns(query), query
            ):
                # Project the sort key with the same FROM and WHERE to see which rows are eligible.
                keys = query.select(column.copy(), append=False)
                keys.set("order", None)
                keys.set("limit", None)
                sql = keys.sql(dialect="sqlite")
                name = quote(column.name)
                if probe(db, f"SELECT 1 FROM ({sql}) WHERE {name} IS NULL LIMIT 1") and probe(
                    db, f"SELECT 1 FROM ({sql}) WHERE {name} IS NOT NULL LIMIT 1"
                ):
                    return "Ascending top-N sort puts NULL before eligible non-NULL values"
    return None


def conjuncts(predicate: exp.Expression):
    if isinstance(predicate, exp.Paren):
        yield from conjuncts(predicate.this)
    elif isinstance(predicate, exp.And):
        yield from conjuncts(predicate.this)
        yield from conjuncts(predicate.expression)
    else:
        yield predicate


def convention_error(db: sqlite3.Connection, query: exp.Query) -> str | None:
    tables = base_columns(query)
    where = query.args.get("where")
    for predicate in conjuncts(where.this) if where else ():
        if not isinstance(predicate, exp.EQ):
            continue
        column, literal = predicate.this, predicate.expression
        if isinstance(literal, exp.Column):
            column, literal = literal, column
        if not isinstance(column, exp.Column) or not isinstance(literal, exp.Literal) or not literal.is_string:
            continue
        table = column_table(column, tables, query)
        if table:
            field = quote(column.name)
            source = f"main.{quote(table)}"
            if probe(db, f"SELECT 1 FROM {source} WHERE {field} = ? LIMIT 1", (literal.this,)) is False and probe(
                db, f"SELECT 1 FROM {source} WHERE {field} COLLATE NOCASE = ? LIMIT 1", (literal.this,)
            ):
                return f"Case of filter value does not match the stored values in {table}.{column.name}"

    for join in query.args.get("joins", []):
        on = join.args.get("on")
        if join.side or not isinstance(on, exp.EQ) or not all(
            isinstance(node, exp.Column) for node in (on.this, on.expression)
        ):
            continue
        left, right = on.this, on.expression
        left_table = column_table(left, tables, query)
        right_table = column_table(right, tables, query)
        if not left_table or not right_table or left_table == right_table:
            continue
        if any(
            probe(db, 'SELECT 1 FROM pragma_foreign_key_list(?) WHERE lower("table") = lower(?)', pair)
            for pair in ((left_table, right_table), (right_table, left_table))
        ):
            continue
        left_source, right_source = f"main.{quote(left_table)}", f"main.{quote(right_table)}"
        left_field, right_field = quote(left.name), quote(right.name)
        if (
            probe(db, f"SELECT 1 FROM {left_source} WHERE {left_field} IS NOT NULL LIMIT 1")
            and probe(db, f"SELECT 1 FROM {right_source} WHERE {right_field} IS NOT NULL LIMIT 1")
            and probe(db, f"SELECT 1 FROM {left_source} AS l JOIN {right_source} AS r "
                          f"ON l.{left_field} = r.{right_field} LIMIT 1") is False
        ):
            return f"Join compares disjoint value domains in {left_table}.{left.name} and {right_table}.{right.name}"
    return None


@lru_cache(maxsize=2048)
def classify_sql_failure(sql: str, error: str, retrieval_succeeded: bool, db_path: Path | None) -> Diagnostic:
    message = error.strip().splitlines()[0] if error.strip() else ""
    diagnostic = sqlite_diagnostic(message)
    if diagnostic:
        return diagnostic
    result_mismatch = bool(re.match(r"result mismatch\s*(?::|$)", message, re.IGNORECASE))
    semantic = ("semantic_error", "Successful retrieval and recorded result mismatch")
    if result_mismatch and not retrieval_succeeded:
        return "unclassified_error", "Result mismatch without a successful retrieval flag"

    query = parse_query(sql)
    if result_mismatch and (query is None or db_path is None):
        return semantic
    if query is None:
        return "unclassified_error", message or "No parseable single SELECT available for inspection"
    if db_path is None:
        return "unclassified_error", "SQLite database unavailable for schema resolution"

    try:
        with closing(sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)) as db:
            db.execute("PRAGMA query_only = ON")
            db.execute("PRAGMA trusted_schema = OFF")
            db.set_progress_handler(lambda: 1, 200_000)
            db.execute(f"EXPLAIN {sql}")

            if result_mismatch:
                if logic := logic_error(db, query):
                    return "logic_error", logic
                if convention := convention_error(db, query):
                    return "convention_error", convention
                return semantic
    except sqlite3.Error as failure:
        if result_mismatch:
            return semantic
        return sqlite_diagnostic(str(failure)) or ("unclassified_error", str(failure))

    if message.casefold() == "generated sql is not a select query":
        return "unclassified_error", "Evaluator rejected a SELECT that SQLite can prepare"
    return "unclassified_error", message or "Query resolves; no result mismatch was recorded"
