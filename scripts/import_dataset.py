"""Import cleaned_transactions.csv into FinSight AI's SQLite database.

Usage (from the FinSight-AI directory):
    python scripts/import_dataset.py
    python scripts/import_dataset.py path/to/custom.csv

Safe to run multiple times — existing matching rows are skipped automatically.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Allow running this CLI script even in environments without Streamlit installed.
if "streamlit" not in sys.modules:
    _st_stub = types.ModuleType("streamlit")
    _st_stub.__spec__ = object()
    sys.modules["streamlit"] = _st_stub

from database import get_financial_summary, get_table_counts  # noqa: E402
from utils.csv_importer import import_transactions_to_db, parse_transactions_csv_text  # noqa: E402
from utils.helpers import DATA_DIR, DB_PATH  # noqa: E402

DEFAULT_CSV_PATH = DATA_DIR / "cleaned_transactions.csv"


def main() -> int:
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV_PATH
    if not csv_path.exists():
        print(f"Error: CSV file not found at {csv_path}")
        return 1

    csv_text = csv_path.read_text(encoding="utf-8")
    records, parse_errors = parse_transactions_csv_text(csv_text)

    if parse_errors:
        print(f"Parse warnings/errors ({len(parse_errors)}):")
        for err in parse_errors[:10]:
            print(f"  - {err}")

    if not records:
        print("No valid transactions found to import.")
        return 1

    result = import_transactions_to_db(records, skip_duplicates=True, db_path=DB_PATH)
    counts = get_table_counts(DB_PATH)
    summary = get_financial_summary(db_path=DB_PATH)

    print(f"Source CSV:         {csv_path}")
    print(f"SQLite Database:    {DB_PATH}")
    print(f"Inserted:           {result['inserted']}")
    print(f"Skipped duplicates: {result['skipped_duplicates']}")
    print(f"Failed:             {result['failed']}")
    print(f"Total DB rows:      {counts['transactions']}")
    print(
        f"DB Summary:         Income {summary['total_income']:,.2f} | "
        f"Expenses {summary['total_expenses']:,.2f} | "
        f"Balance {summary['balance']:,.2f}"
    )

    if result["errors"]:
        print("Import errors:")
        for err in result["errors"][:10]:
            print(f"  - {err}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
