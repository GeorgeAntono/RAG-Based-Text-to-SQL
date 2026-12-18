import sqlite3
from collections import Counter
from contextlib import closing
from typing import NamedTuple


def build_prompt(query, evidence, desc_str, fk_str):
    """
    Build the prompt template for the LLM.
    The context is the retrieval result from Milvus (converted to a string),
    and the question is the natural language query.
    """
    prompt = f"""
    [Objective]
    Your objective is to make sure a query follows the database admin instructions and use the correct conditions.
    Please use valid SQLite syntax. All SQL must be in the markdown code block and indicate script type in the code block.
    [Instruction]
    - When you need to find the highest or lowest values based on a certain condition, using ORDER BY + LIMIT 1 is prefered over using MAX/MIN within sub queries.
    - Do not select extra columns that are not explicitly requested in the query.
    - In sql, just select columns that are explicitly requested in the query.
    - Make sure you only output the information that is asked in the question. If the question asks for a specific column, make sure to only include that column in the SELECT clause, nothing more.
    - Predicted query should return all of the information asked in the question without any missing or extra information.
    - No matter of how many things the question asks, you should only return one SQL query as the answer having all the information asked in the question, seperated by a comma.
    - Using || ' ' ||  to concatenate is string is banned and using that is punishable by death. Never concatenate columns in the SELECT clause.
    - If you are joining multiple tables, make sure to use alias names for the tables and use the alias names to reference the columns in the query. Use T1, T2, T3, ... as alias names.
    - If you are doing a logical operation on a column, such as mathematical operations and sorting, make sure to filter null values within those columns.
    [Query]
    {query}
    [Evidence]
    {evidence}
    [Database info]
    {desc_str}
    [Foreign keys]
    {fk_str}
    """
    return prompt.strip()


class ExecutionMatchResult(NamedTuple):
    correct: int
    error: str
    status: str


def classify_sqlite_error(message: str) -> str:
    diagnostic = message.strip().lower()
    if diagnostic.startswith(("no such table:", "no such column:", "ambiguous column name:")):
        return "schema_resolution_error"
    if diagnostic.startswith("you can only execute one statement"):
        return "invalid_sql_output"
    if diagnostic.startswith((
        "near ",
        "syntax error",
        "unrecognized token",
        "incomplete input",
        "misuse of aggregate",
        "order by clause should come after",
        "limit clause should come after",
    )):
        return "syntax_error"
    return "sql_execution_error"


def evaluate_execution_match(
    db_path: str, generated_sql: str, gold_sql: str, timeout: int = 60
) -> ExecutionMatchResult:
    if not generated_sql.strip().lower().startswith(("select", "with")):
        return ExecutionMatchResult(0, "Generated SQL is not a SELECT query", "invalid_sql_output")

    try:
        conn = sqlite3.connect(db_path, timeout=timeout)
    except sqlite3.Error as error:
        return ExecutionMatchResult(0, str(error), "database_connection_error")

    with closing(conn):
        # Ignore row order while preserving column order and duplicate rows.
        try:
            gold_rows = Counter(conn.execute(gold_sql).fetchall())
        except sqlite3.Error as error:
            return ExecutionMatchResult(0, str(error), "reference_execution_error")

        try:
            generated_rows = Counter(conn.execute(generated_sql).fetchall())
        except sqlite3.Error as error:
            message = str(error)
            return ExecutionMatchResult(0, message, classify_sqlite_error(message))

    if gold_rows == generated_rows:
        return ExecutionMatchResult(1, "", "match")
    return ExecutionMatchResult(
        0,
        f"Result mismatch:\n"
        f"gold={list(gold_rows.elements())}\n"
        f"generated={list(generated_rows.elements())}",
        "result_mismatch",
    )


def execution_match(db_path: str, generated_sql: str, gold_sql: str, timeout: int = 60) -> tuple[int, str]:
    """Compare the query results and return the match flag and diagnostic text."""
    result = evaluate_execution_match(db_path, generated_sql, gold_sql, timeout)
    return result.correct, result.error
