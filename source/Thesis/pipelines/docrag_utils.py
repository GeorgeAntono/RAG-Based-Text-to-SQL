import json

from vector_store.query_faiss import search_preloaded_faiss_by_embedding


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

def query_documentation_by_embedding(query_embedding, top_k, index, metadata):
    """
    Retrieves documentation/database matches using FAISS.
    Keeps the DocRAG behavior:
    - collect database names
    - keep similarity scores
    - sort by similarity descending
    - return top_k database names
    """

    results = search_preloaded_faiss_by_embedding(
        query_embedding=query_embedding,
        top_k=top_k,
        index=index,
        metadata=metadata,
    )

    top_databases = []

    for result in results:
        result_metadata = result.get("metadata", {})

        if isinstance(result_metadata, str):
            result_metadata = json.loads(result_metadata)

        db_name = (
            result.get("database_name")
            or result.get("db_name")
            or result_metadata.get("database_name")
            or result_metadata.get("db_name")
            or result_metadata.get("db_id")
        )

        similarity = (
            result.get("similarity")
            or result.get("score")
            or result.get("distance")
        )

        if db_name is None:
            print(f"Skipping FAISS result without database name: {result}")
            continue

        print(f"DB name hit: {db_name}, FAISS SIMILARITY/SCORE: {similarity}")
        top_databases.append((db_name, similarity))

    top_databases = sorted(
        top_databases,
        key=lambda x: x[1] if x[1] is not None else float("-inf"),
        reverse=True,
    )[:top_k]

    return [db[0] for db in top_databases]

def extract_schema_info(db_documents, top_databases):
    """
    Extracts schema information from db_documents for the unique top retrieved databases.
    """
    matched_schemas = {}

    unique_dbs = list(dict.fromkeys(top_databases))

    for db_name in unique_dbs:
        if db_name in db_documents:
            matched_schemas[db_name] = db_documents[db_name]["schema"]
        else:
            print(f"Warning: retrieved database '{db_name}' not found in preloaded schemas.")

    return matched_schemas

def build_docrag_schema_strings(db_documents, matched_schemas):
    evidence = ""
    desc_str = "Table descriptions based on database schema:\n"
    fk_str = "Foreign key constraints:\n"

    for db_name, schema_text in matched_schemas.items():
        evidence += f"Database: {db_name}\n"
        desc_str += f"Schema for {db_name}:\n{schema_text}\n"

        metadata = db_documents.get(db_name, {}).get("metadata", {"tables": {}})

        for table, table_info in metadata.get("tables", {}).items():
            for fk in table_info.get("foreign_keys", []):
                source_col = fk.get("source_column") or fk.get("from_col")
                target_col = fk.get("target_column") or fk.get("to_col")
                target_table = fk.get("target_table") or fk.get("to_table")

                if source_col and target_col and target_table:
                    fk_str += (
                        f"Foreign Key from column '{source_col}' "
                        f"(Table: {table}) -> column '{target_col}' "
                        f"(Table: {target_table})\n"
                    )

    return evidence, desc_str, fk_str

def rrf_fusion(ranked_lists, constant: int = 60):
    fusion_scores = {}

    for ranked_list in ranked_lists:
        for rank, doc in enumerate(ranked_list, start=1):
            fusion_scores[doc] = fusion_scores.get(doc, 0) + 1.0 / (rank + constant)

    fused = sorted(
        fusion_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return [doc for doc, score in fused]

def rrf_fusion_dict(ranked_lists, constant: int = 60):
    fusion_scores = {}

    for ranked_list in ranked_lists:
        for rank, doc in enumerate(ranked_list, start=1):

            if isinstance(doc, dict):
                metadata = doc.get("metadata", {})

                db_name = (
                    metadata.get("db")
                    or metadata.get("database_name")
                )

            if not db_name:
                raise Exception(" DB name not found in during rrf_fusion.")

            fusion_scores[db_name] = (
                fusion_scores.get(db_name, 0)
                + 1.0 / (rank + constant)
            )

    fused = sorted(
        fusion_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return [db_name for db_name, score in fused]