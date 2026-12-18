from model_call.query_model import call_model
from typing import Dict
import config
from config import DOCUMENTATION_STORAGE, SPLIT, switch_split_and_reload, get_splits_to_run, \
    get_experiments_to_run, EXPERIMENTS
import csv
import time
from datetime import datetime
from pathlib import Path
from document_loader.schema_loader import load_schema_from_sqlite
from document_loader.group_documents import group_documents_by_db


def build_doc_prompt(metadata: str) -> str:
    """
    Build a prompt for generating a database documentation summary.
    This version specifically asks for a short explanation of each column.
    The output must be plain text (no markdown).
    """
    prompt = f"""
You are a database documentation assistant. I will provide you with structured metadata for a database. This metadata includes:

- The database name.
- A list of tables with their descriptions.
- For each table: column names, data types, and any sample values.
- Primary keys and foreign key relationships.

Your task is to generate a concise, clear, and human-readable summary of the database. The summary should:

1. Start with a brief overview of the database.

2. For each table:
   - Provide a short description of what the table represents.
   - For each column, give:
     • The column name
     • A short explanation of what that column represents or how it is used
     • Indicate if it is a primary key or foreign key
     • Include three sample values (if provided)
   - Highlight any unique or notable features of the table.

3. Clearly state the relationships between tables based on foreign keys and what they represent logically.

You must not use markdown. The output must be plain text.

Here is the metadata:
{metadata}
"""
    return prompt.strip()

def generate_documentation(metadata: str) -> str:
    """
    Uses the call_model function to generate documentation for the database.
    """
    prompt = build_doc_prompt(metadata)
    documentation = call_model(prompt)
    print(documentation)
    return documentation

def save_to_csv(db_documents: Dict[str, str], output_file: str):
    """
    Saves database documentation to a CSV file with one row per database.
    """
    file_exists = output_csv.exists()
    file_not_empty = file_exists and output_csv.stat().st_size > 0
    mode = "a" if file_not_empty else "w"
    with open(output_file, mode, newline="", encoding="utf-8") as file:
        fieldnames = ["Database Name", "Documentation"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        if not file_not_empty:
            writer.writeheader()
        for db_name, metadata_str in db_documents.items():
            print(f"Generating documentation for database: {db_name}")
            documentation = generate_documentation(metadata_str)
            writer.writerow({
                "Database Name": db_name,
                "Documentation": documentation,
            })




if __name__ == "__main__":
    for split in get_splits_to_run():
        for experiment_key in get_experiments_to_run():
            dataset = EXPERIMENTS[experiment_key]["dataset"]
            if experiment_key not in ("docrag"):
                raise Exception("You should change the experiment key in .env to match DOCRAG experiment.")
            print(f"▶ Running: DATASET={dataset}, SPLIT={split}, EXPERIMENT={experiment_key}")
            db_root_path = config.DB_ROOT_PATH
            # Load schema information from SQLite databases
            documents = load_schema_from_sqlite(db_root_path)

            # Group documents by database.
            db_documents = group_documents_by_db(documents)

            # Generate documentation for each database
            timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
            output_path = Path(DOCUMENTATION_STORAGE)
            csv_dir = Path(output_path / "docs_csv")
            csv_dir.mkdir(parents=True, exist_ok=True)
            output_csv = csv_dir / dataset / split / experiment_key / f"{timestamp}_documentation.csv"
            output_csv.parent.mkdir(parents=True, exist_ok=True)

            save_to_csv(db_documents, output_csv)

            print(f"Database documentation saved to {output_csv}.")

            switch_split_and_reload()



