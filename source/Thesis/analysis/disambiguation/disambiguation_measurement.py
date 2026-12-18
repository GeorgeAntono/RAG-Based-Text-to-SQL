import csv
from pathlib import Path
from document_loader.documentation_db_matching import preload_db_schemas
from error_repair.sql_extraction import disambiguate_db_with_aliasesv2, disambiguate_db_with_aliases
from config import OUTPUT_PATH, SPLIT
import ast


import sys
import os
from contextlib import contextmanager

@contextmanager
def suppress_stdout():
    with open(os.devnull, 'w') as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout

def test_disambiguation_on_annotated():
    input_folder = Path(OUTPUT_PATH) / "annotated_experiments"
    split = SPLIT.upper()
    prefix = "dev" if split == "DEV" else "test"

    correct = 0
    total = 0

    db_documents = preload_db_schemas()

    print("\n Starting disambiguation test across annotated SQL errors...\n")
    wrong_prediction = {}
    counter = 1
    for i in range(1, 6):
        file_name = f"{prefix}{i}annotated.csv"
        file_path = input_folder / file_name

        if not file_path.exists():
            print(f"⚠️  Skipping: {file_name} not found.")
            continue

        print(f"🔍 Processing file: {file_name}")
        problematic_idx_test = [515, 516, 517, 518, 519, 520, 521, 522, 523, 524, 537, 538, 539, 540, 541, 542, 545, 546, 925, 926, 927]
        problematic_idx_unrecoverable_test = [
            519, 520, 925, 926, 927
        ]
        problematic_idx_dev = [1000, 1001]
        problematic_idx_unrecoverable_dev = [1000, 1001]

        with open(file_path, newline='', encoding='utf-8') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                top_databases = set()
                if int(row.get("idx", "").strip()) in problematic_idx_unrecoverable_dev:
                    idx = row.get("idx", "").strip()
                    question = row.get("question", "").strip()
                    sql = row.get("reference_sql", "").strip()
                    generated_sql = row.get("generated_sql").strip()
                    db_id = row.get("db_id", "").strip().lower()
                    top_databases_raw = row.get("top_databases")
                    top_databases_list = ast.literal_eval(top_databases_raw)
                    assert isinstance(top_databases_list, list), "Top databases is not a list after parsing."
                    for db in top_databases_list:
                        top_databases.add(db)

                    if not sql or not db_id:
                        continue

                    predicted_db = disambiguate_db_with_aliasesv2(sql, db_documents, top_databases)



                    if predicted_db.lower() == db_id.lower():
                        correct += 1
                    else:
                        print(f"❌ Mismatch (idx {idx})")
                        print(f"   Predicted: {predicted_db} | Actual: {db_id}")
                        print(f"   SQL: {sql}\n")
                        key_name = file_name + str(counter)
                        counter += 1
                        wrong_prediction[key_name] = [idx, predicted_db, db_id, sql]
                    total += 1

    print(f"\n✅ Disambiguation Test Completed for {SPLIT}")
    print(f"   Total: {total} | Correct: {correct}")
    if total > 0:
        print(f"   Accuracy: {correct / total:.2%}")
    else:
        print("⚠️ No valid rows processed.")
    print(wrong_prediction)
    # for keys, items in wrong_prediction.items():
    # print(items[0])

def test_disambiguation_on_all_generated():
    input_folder = Path(OUTPUT_PATH) / "annotated_experiments"
    split = SPLIT.upper()
    prefix = "dev" if split == "DEV" else "test"

    correct = 0
    total = 0

    db_documents = preload_db_schemas()

    print("\n Starting disambiguation test across annotated SQL errors (generated SQL)...\n")
    wrong_prediction = {}
    disambiguation_failures = []
    counter = 1

    for i in range(1, 6):
        file_name = f"{prefix}{i}annotated.csv"
        file_path = input_folder / file_name

        if not file_path.exists():
            print(f"⚠️  Skipping: {file_name} not found.")
            continue

        print(f"🔍 Processing file: {file_name}")

        with open(file_path, newline='', encoding='utf-8') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                idx = row.get("idx", "").strip()
                #sql = row.get("reference_sql", "").strip() # GOLD SQL uncomment this to see how this benchmark fares with reference sqls
                #sql = row.get("generated_sql").strip() # GENERATED SQL
                sql = row.get("generated_sql", "").strip()
                db_id = row.get("db_id", "").strip().lower()
                error_type = row.get("error_type", "").lower().strip()

                # Ignoring F1 or O1 errors which take the form of H errors.
                if file_name == "dev4annotated.csv" and int(idx) == 456:
                    continue
                if file_name == "test4annotated.csv" and int(idx) in (487, 488):
                    continue
                if file_name == "test5annotated.csv" and int(idx) in (5, 487):
                    continue

                top_databases_raw = row.get("top_databases")
                try:
                    top_databases_list = ast.literal_eval(top_databases_raw)
                except Exception as e:
                    disambiguation_failures.append((idx, "top_db_parse_error", str(e)))
                    continue

                if not isinstance(top_databases_list, list):
                    disambiguation_failures.append((idx, "top_db_not_list", top_databases_raw))
                    continue

                top_databases = set(top_databases_list)
                top_databases = list(top_databases)
                if not sql:
                    disambiguation_failures.append((idx, "empty_sql", "", file_name))
                    continue

                try:
                    if error_type.startswith("h"):
                        #predicted_db = disambiguate_db_with_aliasesv2(sql, db_documents, top_databases)
                        continue
                    else:
                        with suppress_stdout():
                            #predicted_db = disambiguate_db_with_aliasesv2(sql, db_documents, top_databases)
                            predicted_db = disambiguate_db_with_aliases(sql, db_documents)

                    if predicted_db is None:
                        disambiguation_failures.append((idx, "predicted_none", sql, file_name))
                        total += 1
                        continue

                    if predicted_db.lower() == db_id.lower():
                        correct += 1
                    else:
                        print(f"❌ Mismatch (idx {idx})")
                        print(f"   Predicted: {predicted_db} | Actual: {db_id}")
                        print(f"   SQL: {sql}\n")
                        key_name = file_name + str(counter)
                        counter += 1
                        wrong_prediction[key_name] = [idx, predicted_db, db_id, sql]

                except Exception as e:
                    disambiguation_failures.append((idx, "exception", str(e), file_name))
                    total += 1
                    continue

                total += 1

    print(f"\n✅ Disambiguation Test Completed for {SPLIT}")
    print(f"  Correct: {correct} | Total: {total}")
    if total > 0:
        print(f"   Accuracy: {correct / total:.2%}")
    else:
        print("⚠️ No valid rows processed.")

    if disambiguation_failures:
        print("\n⚠️ Disambiguation Failures (Skipped rows):")
        for fail in disambiguation_failures:
            print(f" - IDX {fail[0]} | Reason: {fail[1]} | Info: {fail[2]} | File name: {fail[3]}")
    else:
        print("✅ No disambiguation failures.")

    print(f"\nTotal number of None predicted databases for {SPLIT}: {len(disambiguation_failures)}")

    print("\nWrong Database Predictions:")
    for key, val in wrong_prediction.items():
        print(f"{key}: {val}")


def test_disambiguation_on_all_generated_h():
    input_folder = Path(OUTPUT_PATH) / "annotated_experiments"
    split = SPLIT.upper()
    prefix = "dev" if split == "DEV" else "test"

    correct = 0
    total = 0

    db_documents = preload_db_schemas()

    print("\n Starting disambiguation test across annotated SQL errors (generated SQL)...\n")
    wrong_prediction = {}
    disambiguation_failures = []
    counter = 1

    for i in range(1, 6):
        file_name = f"{prefix}{i}annotated.csv"
        file_path = input_folder / file_name

        if not file_path.exists():
            print(f"⚠️  Skipping: {file_name} not found.")
            continue

        print(f"🔍 Processing file: {file_name}")

        with open(file_path, newline='', encoding='utf-8') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                top_databases = set()
                idx = row.get("idx", "").strip()
                sql = row.get("generated_sql", "").strip()
                db_id = row.get("db_id", "").strip().lower()
                error_type = row.get("error_type", "").lower().strip()

                top_databases_raw = row.get("top_databases")
                try:
                    top_databases_list = ast.literal_eval(top_databases_raw)
                except Exception as e:
                    disambiguation_failures.append((idx, "top_db_parse_error", str(e)))
                    continue

                if not isinstance(top_databases_list, list):
                    disambiguation_failures.append((idx, "top_db_not_list", top_databases_raw))
                    continue

                top_databases = set(top_databases_list)
                top_databases = list(top_databases)
                if not sql:
                    disambiguation_failures.append((idx, "empty_sql", "", file_name))
                    continue

                try:
                    if error_type.startswith("h"):
                        with suppress_stdout():
                            predicted_db = disambiguate_db_with_aliasesv2(sql, db_documents, top_databases)
                    else:
                        continue

                    if predicted_db is None:
                        disambiguation_failures.append((idx, "predicted_none", sql, file_name))
                        continue

                    if predicted_db.lower() == db_id.lower():
                        correct += 1
                    else:
                        print(f"❌ Mismatch (idx {idx})")
                        print(f"   Predicted: {predicted_db} | Actual: {db_id}")
                        print(f"   SQL: {sql}\n")
                        key_name = file_name + str(counter)
                        counter += 1
                        wrong_prediction[key_name] = [idx, predicted_db, db_id, sql]

                except Exception as e:
                    disambiguation_failures.append((idx, "exception", str(e), file_name))
                    continue

                total += 1

    print(f"\n✅ Disambiguation Test Completed for {SPLIT}")
    print(f"  Correct: {correct} | Total: {total}")
    if total > 0:
        print(f"   Accuracy: {correct / total:.2%}")
    else:
        print("⚠️ No valid rows processed.")

    if disambiguation_failures:
        print("\n⚠️ Disambiguation Failures (Skipped rows):")
        for fail in disambiguation_failures:
            print(f" - IDX {fail[0]} | Reason: {fail[1]} | Info: {fail[2]} | File name: {fail[3]}")
    else:
        print("✅ No disambiguation failures.")

    print("\nTotal number of None predicted databases:", len(disambiguation_failures))

    print("\nWrong Database Predictions:")
    for key, val in wrong_prediction.items():
        print(f"{key}: {val}")

if __name__ == "__main__":
    #test_disambiguation_on_annotated()
    test_disambiguation_on_all_generated()
    #test_disambiguation_on_all_generated_h() # You can run this to see the H errors disambiguated.
    # Their accuracy of course is close to 1% because their golden database is not correct.
