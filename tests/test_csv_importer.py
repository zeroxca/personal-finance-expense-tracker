"""Unit tests for shared CSV parsing, category mapping, and idempotent importing.

Run from the FinSight-AI directory with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path

if "streamlit" not in sys.modules:
    _st_stub = types.ModuleType("streamlit")
    _st_stub.__spec__ = object()
    sys.modules["streamlit"] = _st_stub

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import database as db  # noqa: E402
from utils.csv_importer import (  # noqa: E402
    import_transactions_to_db,
    normalize_category,
    parse_transactions_csv_text,
)


class TestCSVImporter(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "import_test.db"
        db.init_db(self.db_path)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_category_mapping(self) -> None:
        self.assertEqual(normalize_category("Food"), "Food")
        self.assertEqual(normalize_category("Other"), "Other")
        self.assertEqual(normalize_category("Apparel"), "Shopping")
        self.assertEqual(normalize_category("Household"), "Household")
        self.assertEqual(normalize_category("Social Life"), "Entertainment")
        self.assertEqual(normalize_category("Self-development"), "Education")
        self.assertEqual(normalize_category("Allowance"), "Allowance")
        self.assertEqual(normalize_category("Petty cash"), "Others")
        self.assertEqual(normalize_category("UnknownXYZ"), "Others")

    def test_prefers_amount_inr_for_usd_rows_and_preserves_same_file_duplicates(self) -> None:
        csv_text = (
            "transaction_date,account,category,description,amount_original,currency,amount_inr,transaction_type\n"
            "2021-12-08 14:15:00,Cash,Food,5 star,15.0,USD,1120.72,Expense\n"
            "2021-12-09 12:00:00,Cash,Food,Tea,20.0,INR,20.0,Expense\n"
            "2021-12-09 12:00:00,Cash,Food,Tea,20.0,INR,20.0,Expense\n"
        )
        records, errors = parse_transactions_csv_text(csv_text)
        self.assertEqual(errors, [])
        self.assertEqual(len(records), 3)
        self.assertEqual(records[0]["amount"], 15.0)
        self.assertEqual(records[0]["currency"], "USD")
        self.assertEqual(records[0]["amount_inr"], 1120.72)
        self.assertEqual(records[0]["transaction_date"], "2021-12-08")

        first = import_transactions_to_db(records, skip_duplicates=True, db_path=self.db_path)
        self.assertEqual(first["inserted"], 3)
        self.assertEqual(first["skipped_duplicates"], 0)

        # Second identical import skips all 3 rows cleanly
        second = import_transactions_to_db(records, skip_duplicates=True, db_path=self.db_path)
        self.assertEqual(second["inserted"], 0)
        self.assertEqual(second["skipped_duplicates"], 3)

    def test_real_cleaned_dataset_imports_exact_totals_idempotently(self) -> None:
        csv_path = ROOT_DIR / "data" / "cleaned_transactions.csv"
        self.assertTrue(csv_path.exists(), "cleaned_transactions.csv must exist in data/")

        records, errors = parse_transactions_csv_text(csv_path.read_text(encoding="utf-8"))
        self.assertEqual(errors, [])
        self.assertEqual(len(records), 277)

        res1 = import_transactions_to_db(records, skip_duplicates=True, db_path=self.db_path)
        self.assertEqual(res1["inserted"], 277)
        self.assertEqual(res1["failed"], 0)

        summary = db.get_financial_summary(db_path=self.db_path)
        self.assertEqual(summary["total_income"], 54754.0)
        self.assertEqual(summary["total_expenses"], 59024.0)
        self.assertEqual(summary["balance"], -4270.0)

        res2 = import_transactions_to_db(records, skip_duplicates=True, db_path=self.db_path)
        self.assertEqual(res2["inserted"], 0)
        self.assertEqual(res2["skipped_duplicates"], 277)


if __name__ == "__main__":
    unittest.main()
