from pathlib import Path
import pandas as pd
import sqlite3
import sys

root = Path(__file__).resolve().parent

required = {
    "generate_data.py": None,
    "mock_llm.py": None,
    "requirements.txt": None,
    "README.md": None,
    "data/clean/subscribers.csv": 2400,
    "data/clean/recharges.csv": 12985,
    "data/clean/plans.csv": None,
    "data/tataplay.db": None,
    "sql/queries.sql": None,
    "outputs/churn_model.joblib": None,
    "outputs/test_scores.csv": 480,
    "outputs/segments.csv": 2400,
    "outputs/retention_priority.csv": 15,
    "outputs/ticket_classification.csv": 146,
    "outputs/ticket_extractions.jsonl": 150,
    "outputs/rag_eval.csv": 16,
    "outputs/retention_briefs.jsonl": 15,
}

errors = []

for filename, expected_rows in required.items():
    path = root / filename

    if not path.exists():
        errors.append(f"MISSING: {filename}")
        continue

    if expected_rows is None:
        print(f"OK: {filename}")
        continue

    if path.suffix == ".jsonl":
        rows = sum(1 for line in path.open(encoding="utf-8") if line.strip())
    else:
        rows = len(pd.read_csv(path))

    if rows != expected_rows:
        errors.append(
            f"ROW COUNT ERROR: {filename}: expected {expected_rows}, got {rows}"
        )
    else:
        print(f"OK: {filename} ({rows} rows)")

db_path = root / "data" / "tataplay.db"

if db_path.exists():
    with sqlite3.connect(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }

    expected_tables = {"subscribers", "recharges", "plans"}
    missing_tables = expected_tables - tables

    if missing_tables:
        errors.append(f"Missing database tables: {sorted(missing_tables)}")
    else:
        print("OK: SQLite tables")

if errors:
    print("\nSUBMISSION CHECK FAILED")
    for error in errors:
        print("-", error)
    sys.exit(1)

print("\nALL REQUIRED FILES AND ROW COUNTS VERIFIED.")
