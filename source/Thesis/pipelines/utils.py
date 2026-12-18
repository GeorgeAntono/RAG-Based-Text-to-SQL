import csv

def get_last_processed_index(csv_file):
    """Find the last processed index from the CSV file."""
    try:
        with open(csv_file, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            last_row = None
            for row in reader:
                last_row = row
            return int(last_row["idx"]) if last_row else -1
    except FileNotFoundError:
        return -1  # No file found, start from the beginning
    except Exception as e:
        print(f"Error reading last index: {e}")
        return -1

def load_filtered_taxonomy(filepath):
    """
    Load the taxonomy errors from the CSV file but exclude F1-F4 errors.
    """
    filtered_data = []
    with open(filepath, newline='', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            error_type = row.get('error_type', '').strip()
            if error_type not in {"F1", "F2", "F3", "F4"}:
                filtered_data.append(row)
    return filtered_data

def load_csv_rows(csv_path):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows
