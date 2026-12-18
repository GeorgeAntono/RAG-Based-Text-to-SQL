def build_gentle_self_correction_prompt(question: str, query: str, evidence: str, desc_str: str, fk_str: str) -> str:
    """
    Build a DIN-SQL-style self-correction prompt to evaluate and fix a SQL query.
    """
    prompt = f"""
[Objective]
Use the provided tables, columns, and foreign keys to evaluate and correct the given SQLite SQL QUERY.
Fix any errors you find. If the SQL is correct, return it unchanged.
Wrap the final SQL in a single markdown code block like ```sql ... ```.

[Instructions for Fixing SQL]
1. Avoid redundant columns in the SELECT clause — include only those mentioned in the question.
2. Verify JOINs are correct using foreign keys.
3. Ensure WHERE conditions follow the intent of the question.
4. GROUP BY and ORDER BY must only include valid and relevant columns.
5. All table and column names must exist and be spelled correctly.
6. Use `CAST` when necessary, and `CASE WHEN` for conditional logic.
7. Do NOT use `|| ' ' ||` for string concatenation.
8. If multiple tables are joined, use aliases T1, T2, etc., and reference columns accordingly.

[Question]
{question}

[SQL Query to Evaluate]
{query}

[Hint / Evidence]
{evidence}

[Database Info]
{desc_str}

[Foreign Keys]
{fk_str}

[Your Task]
Please return a corrected version of the SQL query following the instructions above.
    """
    return prompt.strip()


def build_generic_self_correction_prompt(question: str, query: str, evidence: str, desc_str: str, fk_str: str) -> str:
    """
    Build a DIN-SQL-style generic self-correction prompt to evaluate and fix a SQL query.
    """
    prompt = f"""
[Objective]
You are an expert SQL developer. The following SQL query is known to be buggy.
Your task is to identify and correct all errors in the query based on the provided question, evidence, database schema, and foreign key relationships.
Return the corrected SQL query wrapped in a markdown code block like ```sql ... ```.

[Instructions for Fixing SQL]
1. Remove redundant columns in the SELECT clause — include only those mentioned in the question.
2. Verify JOINs are correct using foreign keys.
3. Ensure WHERE conditions follow the intent of the question.
4. GROUP BY and ORDER BY must only include valid and relevant columns.
5. All table and column names must exist and be spelled correctly.
6. Use `CAST` when necessary, and `CASE WHEN` for conditional logic.
7. Do NOT use `|| ' ' ||` for string concatenation.
8. If multiple tables are joined, use aliases T1, T2, etc., and reference columns accordingly.

[Question]
{question}

[SQL Query to Evaluate]
{query}

[Hint / Evidence]
{evidence}

[Database Info]
{desc_str}

[Foreign Keys]
{fk_str}

[Your Task]
Please return a corrected version of the SQL query following the instructions above.
    """
    return prompt.strip()


def scriptsmith_explanation_prompt(query, sql, error, evidence, desc_str, fk_str):
    """
    Build a structured prompt for the LLM.
    """
    prompt = f"""
    For a given task, there is a generated SQL code that is incorrect. Can you explain what it is in the generated code?

    [Query]
    {query}
    
    [SQL Query to Evaluate]
    {sql}
    
    [Error]
    {error}

    [Evidence]
    {evidence}

    [Database info]
    {desc_str}

    [Foreign keys]
    {fk_str}
    """
    return prompt.strip()


def scriptsmith_fix_prompt(query, feedback, generated_sql, evidence, desc_str, fk_str):
    """
    Build a structured prompt for the LLM.
    """
    prompt = f"""
    [Objective]
    Your objective is to make sure a query follows the database admin instructions and use the correct conditions. Fix the generated SQL for the given query using the feedback provided.
    Please use valid SQLite syntax. All SQL must be in the markdown code block and indicate script type in the code block.
    [Instruction]
    - Ensure that you only query from a single database.
    - When you need to find the highest or lowest values based on a certain condition, using ORDER BY + LIMIT 1 is prefered over using MAX/MIN within sub queries.
    - Do not select extra columns that are not explicitly requested in the query.
    - In sql, just select columns that are explicitly requested in the query in the order that was asked.
    - Make sure you only output the information that is asked in the question. If the question asks for a specific column, make sure to only include that column in the SELECT clause, nothing more.
    - Predicted query should return all of the information asked in the question without any missing or extra information in the order that was asked.
    - No matter of how many things the question asks, you should only return one SQL query as the answer having all the information asked in the question, seperated by a comma.
    - Using || ' ' ||  to concatenate is string is banned and using that is punishable by death. Never concatenate columns in the SELECT clause.
    - If you are joining multiple tables, make sure to use alias names for the tables and use the alias names to reference the columns in the query. Use T1, T2, T3, ... as alias names.
    - If you are doing a logical operation on a column, such as mathematical operations and sorting, make sure to filter null values within those columns.

    [Query]
    {query}

    [Feedback]
    {feedback}

    [Generated SQL]
    {generated_sql}

    [Evidence]
    {evidence}

    [Database info]
    {desc_str}

    [Foreign keys]
    {fk_str}
    """
    return prompt.strip()


def build_prompt(query, evidence, desc_str, fk_str):
    """
    Build a structured prompt for the LLM.
    """
    prompt = f"""
    [Objective]
    Your objective is to make sure a query follows the database admin instructions and use the correct conditions.
    Please use valid SQLite syntax. All SQL must be in the markdown code block and indicate script type in the code block.
    [Instruction]
    - Ensure that you only query from a single database.
    - When you need to find the highest or lowest values based on a certain condition, using ORDER BY + LIMIT 1 is prefered over using MAX/MIN within sub queries.
    - Do not select extra columns that are not explicitly requested in the query in the query in the order that was asked.
    - In SQL, just select columns that are explicitly requested in the query.
    - Make sure you only output the information that is asked in the question. If the question asks for a specific column, make sure to only include that column in the SELECT clause, nothing more.
    - Predicted query should return all of the information asked in the question without any missing or extra information in the order that was asked.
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