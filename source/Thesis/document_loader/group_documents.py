def group_documents_by_db(documents) -> dict:
    db_dict = {}

    for doc in documents:
        db_name = doc.metadata.get("db", "unknown")

        if db_name not in db_dict:
            db_dict[db_name] = {
                "schema": "",
                "metadata": {
                    "tables": {},
                    "db": db_name
                }
            }

        db_dict[db_name]["schema"] += doc.page_content + "\n"

        table_name = doc.metadata.get("table", "unknown_table")

        db_dict[db_name]["metadata"]["tables"][table_name] = {
            "columns": doc.metadata.get("columns", []),
            "primary_keys": doc.metadata.get("primary_keys", []),
            "foreign_keys": doc.metadata.get("foreign_keys", [])
        }

    return db_dict