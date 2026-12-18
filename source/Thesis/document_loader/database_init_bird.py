import os
import csv
import sqlite3
from pathlib import Path
from dotenv import load_dotenv
from typing import Tuple, List
import chardet

load_dotenv()

SPLIT = os.getenv("SPLIT")
print("SPLIT IS:", SPLIT)

if SPLIT == "DEV":
    db_root_path = os.getenv("DEV_BIRD_DB_ROOT_PATH")
elif SPLIT == "TEST":
    db_root_path = os.getenv("TEST_BIRD_DB_ROOT_PATH")
else:
    raise ValueError("SPLIT must be DEV or TEST.")

if not db_root_path:
    raise ValueError("BIRD DB root path is not set in your .env file.")

db_root_path = Path(db_root_path)



def get_foreign_keys(database_path, pk_dict):
    with sqlite3.connect(database_path, isolation_level=None) as conn:
        cursor = conn.cursor()

        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        )
        tables = cursor.fetchall()

        foreign_keys = {}

        for table in tables:
            table_name = table[0]
            cursor.execute(f"PRAGMA foreign_key_list(`{table_name}`);")
            fk_info = cursor.fetchall()
            foreign_keys[table_name] = fk_info

    res = {}
    for table in foreign_keys:
        res[table] = []
        for fk in foreign_keys[table]:
            if fk[4] is None:
                to_table = fk[2]
                to_col = None
                if len(pk_dict.get(to_table, [])) == 1:
                    to_col = pk_dict[to_table][0]
                elif len(pk_dict.get(to_table, [])) > 1:
                    for pk_col in pk_dict[to_table]:
                        if pk_col.lower() == fk[3].lower():
                            to_col = pk_col
                            break
            else:
                to_col = fk[4]

            if fk[3] and fk[2] and to_col:
                fk_item = {
                    "from_col": fk[3],
                    "to_table": fk[2],
                    "to_col": to_col
                }
                res[table].append(fk_item)

    return res


def get_primary_keys(database_path):
    with sqlite3.connect(database_path, isolation_level=None) as conn:
        cursor = conn.cursor()

        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        )
        tables = cursor.fetchall()

        primary_keys = {}
        for table in tables:
            table_name = table[0]
            cursor.execute(f"PRAGMA table_info(`{table_name}`);")
            columns_info = cursor.fetchall()
            pk_columns = [col[1] for col in columns_info if col[5] != 0]
            primary_keys[table_name] = pk_columns

    return primary_keys


def get_pkfk_info(db_path: Path):
    pk_dict = get_primary_keys(db_path)
    fk_dict = get_foreign_keys(db_path, pk_dict)
    return {
        "pk_dict": pk_dict,
        "fk_dict": fk_dict,
    }

def get_schema(db_id: str) -> dict:
    db_path = db_root_path / db_id / f"{db_id}.sqlite"

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, isolation_level=None) as conn:
        cursor = conn.cursor()

        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        )
        tables = cursor.fetchall()

        schema = {}
        for table in tables:
            table_name = table[0]
            cursor.execute(f"PRAGMA table_info('{table_name}')")
            columns = cursor.fetchall()

            schema[table_name] = {
                column[1]: {"type": column[2].split("(")[0].upper()}
                for column in columns
            }

    return schema


class Bird_Initializer:
    def __init__(self, db_id: str) -> None:
        self.db_id = db_id

    def do_init(self) -> Tuple[dict, dict]:
        self.schema = self._init_schema()
        self.pkfk = self._init_pkfk()
        self.csv_info = self._read_csv_info()
        self._add_description()
        return self.schema, self.pkfk

    def _init_schema(self) -> dict:
        return get_schema(self.db_id)

    def _init_pkfk(self) -> dict:
        db_path = db_root_path / self.db_id / f"{self.db_id}.sqlite"
        return get_pkfk_info(db_path)

    def _detect_encoding(self, file_path: Path) -> str:
        with open(file_path, "rb") as f:
            raw_data = f.read()
            result = chardet.detect(raw_data)
            return result["encoding"] or "utf-8"

    def _find_csv_for_table(self, table: str) -> Path:
        desc_dir = db_root_path / self.db_id / "database_description"
        exact_csv = desc_dir / f"{table}.csv"

        if exact_csv.exists():
            return exact_csv

        if not desc_dir.exists():
            raise FileNotFoundError(
                f"database_description folder not found for db '{self.db_id}': {desc_dir}"
            )

        for file_path in desc_dir.iterdir():
            if file_path.is_file() and file_path.suffix.lower() == ".csv":
                if file_path.stem.lower() == table.lower():
                    return file_path

        raise FileNotFoundError(
            f"No CSV description file found for table '{table}' in '{desc_dir}'"
        )

    def _read_csv_info(self) -> dict:
        schema_des = {
            "database_name": self.db_id,
            "tables": {}
        }

        for table in self.schema.keys():
            csv_file = self._find_csv_for_table(table)
            encoding = self._detect_encoding(csv_file)

            with open(csv_file, newline="", encoding=encoding) as csvfile:
                reader = csv.DictReader(csvfile)

                table_info = {
                    "table_name": table,
                    "columns": {}
                }

                for row in reader:
                    original_column_name = (row.get("original_column_name") or "").replace("\n", " ").strip()
                    detailed_column_name = (row.get("column_name") or "").replace("\n", " ").strip()
                    column_description = (row.get("column_description") or "").replace("\n", " ").strip()
                    data_format = (row.get("data_format") or "").replace("\n", " ").strip()
                    value_description = (row.get("value_description") or "").replace("\n", " ").strip()

                    if original_column_name == "":
                        continue

                    table_info["columns"][original_column_name] = {
                        "detailed_column_name": detailed_column_name,
                        "column_description": column_description,
                        "data_format": data_format,
                        "value_description": value_description
                    }

                schema_des["tables"][table] = table_info

        return schema_des

    def _add_description(self) -> None:
        for table in self.schema.keys():
            for col in self.schema[table].keys():
                csv_col_info = self.csv_info.get("tables", {}).get(table, {}).get("columns", {}).get(col)

                if not csv_col_info:
                    self.schema[table][col]["description"] = col
                    continue

                description = csv_col_info.get("column_description", "").strip()
                detailed_column_name = csv_col_info.get("detailed_column_name", "").strip()
                value_description = csv_col_info.get("value_description", "").strip()

                final_description = description or detailed_column_name or col

                # Optional: append value description if present
                if value_description:
                    final_description = f"{final_description}. Values: {value_description}"

                self.schema[table][col]["description"] = final_description