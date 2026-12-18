#!/usr/bin/env python

import json
import sqlite3
from pathlib import Path
from typing import Tuple, Optional


# This implementation is from MapleRepair
def get_foreign_keys(database_path: Path, pk_dict: dict):
    """
    Dataset independent.
    Extracts foreign keys from a SQLite database.
    """
    database_path = Path(database_path)

    with sqlite3.connect(database_path, isolation_level=None) as conn:
        cursor = conn.cursor()

        cursor.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%';"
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
            to_col = None

            if fk[4] is None:
                to_table = fk[2]

                if len(pk_dict[to_table]) == 1:
                    to_col = pk_dict[to_table][0]

                elif len(pk_dict[to_table]) > 1:
                    for pk_col in pk_dict[to_table]:
                        if pk_col.lower() == fk[3].lower():
                            to_col = pk_col
                            break
            else:
                to_col = fk[4]

            fk_item = {
                "from_col": fk[3],
                "to_table": fk[2],
                "to_col": to_col,
            }

            assert fk[3] and fk[2] and to_col

            res[table].append(fk_item)

    return res


def get_primary_keys(database_path: Path):
    """
    Dataset independent.
    Extracts primary keys from a SQLite database.
    """
    database_path = Path(database_path)

    with sqlite3.connect(database_path, isolation_level=None) as conn:
        cursor = conn.cursor()

        cursor.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%';"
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
    """
    Dataset independent.
    Extracts primary-key and foreign-key information.
    """
    db_path = Path(db_path)

    pk_dict = get_primary_keys(db_path)
    fk_dict = get_foreign_keys(db_path, pk_dict)

    return {
        "pk_dict": pk_dict,
        "fk_dict": fk_dict,
    }


def get_schema_from_db_path(db_path: Path) -> dict:
    """
    Opens a specific SQLite file and extracts the schema.
    """
    db_path = Path(db_path)

    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found at: {db_path}")

    with sqlite3.connect(db_path, isolation_level=None) as conn:
        cursor = conn.cursor()

        cursor.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        )
        tables = cursor.fetchall()

        schema = {}

        for table in tables:
            table_name = table[0]
            cursor.execute(f"PRAGMA table_info(`{table_name}`);")
            columns = cursor.fetchall()

            schema[table_name] = {
                column[1]: {
                    "type": column[2].split("(")[0].upper()
                }
                for column in columns
            }

    return schema


class Spider_Initalizer:
    def __init__(self, db_name: str, db_root_path: Path) -> None:
        self.db_id = db_name
        self.db_root_path = Path(db_root_path)
        self.db_path = self.db_root_path / self.db_id / f"{self.db_id}.sqlite"

        if not self.db_path.exists():
            raise FileNotFoundError(f"SQLite database not found at: {self.db_path}")

        schema_path = self.db_root_path.parent / "tables.json"

        if not schema_path.exists():
            raise FileNotFoundError(f"tables.json not found at {schema_path}")

        with open(schema_path, "r", encoding="utf-8") as f:
            self.table_json = json.load(f)

        if isinstance(self.table_json, list):
            found = False

            for single_table_info in self.table_json:
                if single_table_info.get("db_id") == self.db_id:
                    self.table_json = single_table_info
                    found = True
                    break

            if not found:
                self.table_json = self.table_json[0]

    def _init_schema(self) -> dict:
        return get_schema_from_db_path(self.db_path)

    def _init_pkfk(self) -> dict:
        return get_pkfk_info(self.db_path)

    def parse_table_json(self) -> dict:
        """
        Parse additional description info from tables.json.

        Expects self.table_json to have keys:
        - table_names_original
        - column_names_original
        - column_names
        """
        parsed = {}

        for table_id, table in enumerate(self.table_json["table_names_original"]):
            parsed[table] = {}

            for idx, (col_table_id, col_name) in enumerate(
                self.table_json["column_names_original"]
            ):
                if col_table_id == table_id:
                    parsed[table][col_name] = {
                        "description": self.table_json["column_names"][idx][1]
                    }

        return parsed

    def _add_description(self) -> None:
        """
        Adds sample values as column descriptions.
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            for table in self.schema:
                for col in self.schema[table]:
                    sample_desc = ""

                    try:
                        query = (
                            f"SELECT DISTINCT `{col}` "
                            f"FROM `{table}` "
                            f"WHERE `{col}` IS NOT NULL "
                            f"LIMIT 3"
                        )
                        cursor.execute(query)
                        values = cursor.fetchall()

                        sample_values = [
                            str(v[0])
                            for v in values
                            if v[0] is not None
                        ]

                        if sample_values:
                            sample_desc = ", ".join(sample_values)

                    except Exception:
                        sample_desc = ""

                    self.schema[table][col]["description"] = sample_desc

    def do_init(self) -> Tuple[dict, dict]:
        self.schema = self._init_schema()
        self.pkfk = self._init_pkfk()
        self._add_description()

        return self.schema, self.pkfk

#test function
def database_initialise(db_root_path: Path):
    db_root_path = Path(db_root_path)

    DBs_name = [p.name for p in db_root_path.iterdir() if p.is_dir()]
    print("Found databases:", DBs_name)

    for db_id in DBs_name:
        initializer = Spider_Initalizer(db_id, db_root_path)
        schema, pkfk = initializer.do_init()

        print(f"Database '{db_id}' initialized successfully.")
        print(f"Schema: {schema}")
        print(f"Primary and Foreign Keys: {pkfk}")


if __name__ == "__main__":
    from dotenv import load_dotenv
    import os

    load_dotenv()

    split = os.getenv("SPLIT")

    if split == "DEV":
        root = os.getenv("DEV_SPIDER_DB_ROOT_PATH")
    elif split == "TEST":
        root = os.getenv("TEST_SPIDER_DB_ROOT_PATH")
    else:
        raise ValueError(f"Invalid SPLIT value: {split}")

    database_initialise(Path(root))