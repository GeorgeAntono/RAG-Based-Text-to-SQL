import ast
import json
from pathlib import Path
import sqlparse
import pandas as pd
from dotenv import load_dotenv
import os
import re
from datetime import datetime

load_dotenv()

OUTPUT_PATH = os.getenv("OUTPUT_PATH")

TIMESTAMP_PATTERN = r"^\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}"

def short_path(path: Path, n=4):
    return Path(*path.parts[-n:]).as_posix()

def find_csv_files(rag_type):
    path = Path(OUTPUT_PATH)
    if rag_type in ("Naive RAG"):
        root = path / "naiverag"

    elif rag_type in ("DOCRAG"):
        root = path / "docrag_united_directories" / "docrag"

    elif rag_type in ("DOCRAG with Entity Augmentation"):
        root = path / "docrag_united_directories" / "docaug_entity"
    elif rag_type in ("DOCRAG with Context Augmentation"):
        root = path / "docrag_united_directories" / "docaug_desc"
    elif rag_type in ("DOCRAG with Context and Entity Augmentation"):
        root = path / "docrag_united_directories" / "docaug_context_entity"
    elif rag_type in ("Entity Level RAG Fusion"):
        root = path / "docrag_united_directories" / "ragfusion_entity"

    return sorted(root.rglob("*.csv"))

def safe_parse(value):
    if pd.isna(value):
        return None

    if isinstance(value, (list, dict, set)):
        return value

    value = str(value).strip()

    if value in {"", "set()"}:
        return []

    try:
        return json.loads(value)
    except Exception:
        pass

    try:
        return ast.literal_eval(value)
    except Exception:
        return value


def format_sql(sql):
    if pd.isna(sql):
        return ""
    return sqlparse.format(str(sql), reindent=True, keyword_case="upper")


def parse_retrieved(row, column="retrieved_top5"):
    parsed = safe_parse(row.get(column))
    if not isinstance(parsed, list):
        return pd.DataFrame()

    gold_pairs = safe_parse(row.get("gold_table_pairs")) or []
    gold_pairs = {tuple(pair) for pair in gold_pairs}

    records = []
    for item in parsed:
        pair = tuple(item.get("pair", []))
        records.append({
            "rank": item.get("rank"),
            "db": item.get("db"),
            "table": item.get("table"),
            "score": item.get("score"),
            "pair": str(pair),
            "is_gold": pair in gold_pairs,
        })

    return pd.DataFrame(records)

def split_prompt_sections(prompt):
    if pd.isna(prompt):
        return {}

    prompt = str(prompt)

    pattern = r"\[(Objective|Instruction|Query|Evidence|Database info|Foreign keys)\]"
    parts = re.split(pattern, prompt)

    sections = {}

    # parts[0] is text before first section
    for i in range(1, len(parts), 2):
        section_name = parts[i]
        section_text = parts[i + 1].strip() if i + 1 < len(parts) else ""
        sections[section_name] = section_text

    return sections

DEV = [
    'battle_death', 'car_1', 'concert_singer', 'course_teach',
    'cre_Doc_Template_Mgt', 'dog_kennels', 'employee_hire_evaluation',
    'flight_2', 'museum_visit', 'network_1', 'orchestra', 'pets_1',
    'poker_player', 'real_estate_properties', 'singer',
    'student_transcripts_tracking', 'tvshow', 'voter_1',
    'world_1', 'wta_1'
]

TEST = [
    'aan_1', 'address_1', 'advertising_agencies', 'bakery_1',
    'bbc_channels', 'bike_racing', 'boat_1', 'car_racing',
    'car_road_race', 'cre_Doc_Workflow', 'e_commerce',
    'government_shift', 'institution_sports', 'movie_2',
    'online_exams', 'region_building', 'restaurant_bills',
    'tv_shows', 'university_rank', 'video_game'
]


def get_split(db_id):
    if db_id in DEV:
        return "DEV"
    elif db_id in TEST:
        return "TEST"
    return "UNKNOWN"

def parse_docrag_retrieved(row, col="retrieved_topN"):
    raw = row.get(col, "[]")

    try:
        items = safe_parse(raw)
    except Exception:
        return pd.DataFrame()

    if not isinstance(items, list):
        return pd.DataFrame()

    df = pd.DataFrame(items)

    if df.empty:
        return df

    gold_db = str(row.get("db_id", "")).strip().lower()

    if "normalized_db_id" in df.columns:
        df["is_gold"] = df["normalized_db_id"].astype(str).str.lower() == gold_db
    elif "db_id" in df.columns:
        df["is_gold"] = df["db_id"].astype(str).str.lower() == gold_db
    else:
        df["is_gold"] = False

    return df


def sort_files_by_date(directory: str) -> list:
    """
    Sorts files in the given directory based on their date in the filename.

    Expected filename format: YYYY-MM-DD-HH-MM-SS (e.g., "2025-02-19-16-03-13")

    Args:
        directory (str): Path to the directory containing files.

    Returns:
        list: A list of sorted filenames from oldest to newest.
    """

    import re
    from datetime import datetime

    def extract_datetime(filename):
        """
        Extracts the datetime from a filename with the format 'YYYY-MM-DD-HH-MM-SS'
        at the beginning, even if the filename contains additional text.
        """
        match = re.match(r"(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})", filename)
        if match:
            try:
                return datetime.strptime(match.group(1), "%Y-%m-%d-%H-%M-%S")
            except ValueError:
                return None
        return None  # Ignore files that do not match the expected pattern

    # List all files and extract valid datetime values
    files = os.listdir(directory)
    dated_files = [(file, extract_datetime(file)) for file in files]

    # Filter out invalid files and sort by date
    sorted_files = sorted(
        [file for file, date in dated_files if date is not None],
        key=lambda x: extract_datetime(x),
        reverse=True
    )

    return sorted_files


def extract_datetime(name):
    """
    Extracts the datetime from a filename or directory name with the format 'YYYY-MM-DD-HH-MM-SS'.
    """
    match = re.match(r"(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})", name)
    if match:
        try:
            return datetime.strptime(match.group(1), "%Y-%m-%d-%H-%M-%S")
        except ValueError:
            return None
    return None  # Ignore names that do not match the expected pattern


def sort_files_and_dirs_by_date(directory: Path) -> list:
    """
    Sorts both files and directories in the given directory based on their date in the name.

    Expected name format: YYYY-MM-DD-HH-MM-SS (e.g., "2025-02-19-16-03-13_somefile.csv" or directory "2025-02-19-16-03-13_folder")

    Args:
        directory (path): Path to the directory containing files and folders.

    Returns:
        list: A list of sorted filenames and folder names from newest to oldest.
    """

    path = Path(directory)

    # Get all files and directories
    all_items = [item.name for item in path.iterdir()]

    # Extract dates and filter valid ones
    dated_items = [(item, extract_datetime(item)) for item in all_items]
    sorted_items = sorted(
        [item for item, date in dated_items if date is not None],
        key=lambda x: extract_datetime(x),
        reverse=True
    )

    return sorted_items


# Example usage
#directory_path = OUTPUT_PATH
#sorted_filenames = sort_files_by_date(directory_path)
#print(sorted_filenames[0])

def validate_timestamped_csvs(root: Path):
    """
    Ensure all CSV files follow the required timestamp naming format.

    Expected format:
    YYYY-MM-DD-HH-MM-SS_description.csv

    Example:
    2025-05-26-14-32-01_results.csv
    """

    invalid_files = []

    for path in root.rglob("*.csv"):
        if not re.match(TIMESTAMP_PATTERN, path.name):
            invalid_files.append(path.name)

    if invalid_files:
        raise ValueError(
            "\n".join([
                "Invalid repair CSV filename format detected.",
                "",
                "Expected filename format:",
                "YYYY-MM-DD-HH-MM-SS_description.csv",
                "",
                "Example:",
                "2025-05-26-14-32-01_results.csv",
                "",
                "Invalid files:",
                *invalid_files
            ])
        )