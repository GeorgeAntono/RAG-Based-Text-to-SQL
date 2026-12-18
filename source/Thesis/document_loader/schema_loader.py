from dataclasses import dataclass, field
from typing import Any, Dict, List
from document_loader.database_init_spider import Spider_Initalizer
from pathlib import Path
from document_loader.database_init_bird import Bird_Initializer
from config import DATASET

# Define a simple Document class to hold text and metadata.
@dataclass
class Document:
    page_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)

def load_schema_from_sqlite(sqlite_root: str) -> List[Document]:
    """
    Loads the schema from SQLite databases.
    Expects sqlite_root to be the path to a directory that contains subdirectories,
    each corresponding to a database. For each database, it initializes the schema using
    Initializer and returns a list of Documents representing each table.
    """

    documents = []
    root_path = Path(sqlite_root)

    # List all directories under the sqlite_root (each is a database)
    DBs_name = [p.name for p in root_path.iterdir() if p.is_dir()]
    print("Found databases:", DBs_name)

    for db_id in DBs_name:
        if db_id == "flight_2":
            continue
        if DATASET =="BIRD":
            initializer = Bird_Initializer(db_id)
        elif DATASET == "SPIDER":
            initializer = Spider_Initalizer(db_id, root_path)
        else:
            raise ValueError("Unknown dataset. Please choose from BIRD or SPIDER in .env.")
        schema, pkfk = initializer.do_init()
        #print(f"Database '{db_id}' initialized successfully.")
        #print(f"Schema: {schema}")
        #print(f"Primary and Foreign Keys: {pkfk}")

        # For each table in the schema, create a Document with description and metadata.
        for table, columns in schema.items():
            description = f"Database: {db_id}\nTable: {table}\nColumns:\n"
            for col, attr in columns.items():
                col_type = attr.get("type", "UNKNOWN")
                col_desc = attr.get("description", col)
                description += f" - {col}: {col_type} ({col_desc})\n"
            primary_keys = pkfk.get("pk_dict", {}).get(table, [])
            foreign_keys = pkfk.get("fk_dict", {}).get(table, [])
            metadata = {
                "db": db_id,
                "table": table,
                "columns": tuple(columns.keys()),
                "primary_keys": primary_keys,
                "foreign_keys": foreign_keys
            }
            documents.append(Document(page_content=description, metadata=metadata))
    return documents