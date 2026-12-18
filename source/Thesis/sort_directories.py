import os
from datetime import datetime
import re
from pathlib import Path

#from dotenv import load_dotenv
#load_dotenv()

#RESULTS_PATH = os.getenv("RESULTS_PATH")
#OUTPUT_PATH = os.getenv("OUTPUT_PATH")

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
