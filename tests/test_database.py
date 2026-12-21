"""Unit tests for FinSight AI's SQLite database layer and validators.

Run from the FinSight-AI directory with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path

# Allow running database tests even before Streamlit is installed in the env.
if "streamlit" not in sys.modules:
    _st_stub = types.ModuleType("streamlit")
    _st_stub.__spec__ = object()
    sys.modules["streamlit"] = _st_stub

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import database as db  # noqa: E402


class TestDatabaseLayer(unittest.TestCase):
    """Tests run against an isolated temporary SQLite file per test case."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test_finsight.db"
        db.init_db(self.db_path)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_init_db_seeds_default_settings_idempotently(self) -> None:
        settings = db.get_all_settings(self.db_path)
        self.assertEqual(settings["currency"], "INR")
        self.assertEqual(settings["budget_warning_threshold"], "80")

        db.set_setting("currency", "USD", db_path=self.db_path)
        # Re-running init_db must NOT overwrite user changes.
        db.init_db(self.db_path)
        self.assertEqual(db.get_setting("currency", db_path=self.db_path), "USD")

    def test_transaction_crud_and_filtering(self) -> None:
        salary_id = db.add_transaction(
            "income", "Salary", "Monthly stipend", 25000, "2026-11-01", db_path=self.db_path
        )
        food_id = db.add_transaction(
            "expense", "Food", "Lunch at canteen", 180.50, "2026-11-03", db_path=self.db_path
        )
        rent_id = db.add_transaction(
            "expense", "Rent", "Hostel rent", 6500, "2026-11-05", db_path=self.db_path
        )

        # Read & order (newest date first)
        all_rows = db.get_transactions(db_path=self.db_path)
        self.assertEqual([r["id"] for r in all_rows], [rent_id, food_id, salary_id])

        # Filters
        expenses = db.get_transactions(tx_type="expense", db_path=self.db_path)
        self.assertEqual(len(expenses), 2)
        food_only = db.get_transactions(category="Food", db_path=self.db_path)
        self.assertEqual(len(food_only), 1)
        range_rows = db.get_transactions(
            start_date="2026-11-02", end_date="2026-11-04", db_path=self.db_path
        )
        self.assertEqual([r["id"] for r in range_rows], [food_id])

        # Update
        updated = db.update_transaction(
            food_id, "expense", "Food", "Lunch + coffee", 240.0, "2026-11-03", db_path=self.db_path
        )
        self.assertTrue(updated)
        row = db.get_transaction_by_id(food_id, db_path=self.db_path)
        self.assertIsNotNone(row)
        self.assertEqual(row["description"], "Lunch + coffee")
        self.assertEqual(row["amount"], 240.0)

        # Summary calculations
        summary = db.get_financial_summary(month="2026-11", db_path=self.db_path)
        self.assertEqual(summary["total_income"], 25000.0)
        self.assertEqual(summary["total_expenses"], 6740.0)
        self.assertEqual(summary["balance"], 18260.0)
        self.assertAlmostEqual(summary["savings_rate"], 73.04, places=2)

        # Search & Sort
        search_rows = db.get_transactions(search_query="coffee", db_path=self.db_path)
        self.assertEqual(len(search_rows), 1)
        self.assertEqual(search_rows[0]["id"], food_id)

        sorted_amt = db.get_transactions(sort_by="amount_asc", db_path=self.db_path)
        self.assertEqual([r["id"] for r in sorted_amt], [food_id, rent_id, salary_id])

        # Delete
        self.assertTrue(db.delete_transaction(rent_id, db_path=self.db_path))
        self.assertFalse(db.delete_transaction(rent_id, db_path=self.db_path))
        self.assertEqual(db.get_table_counts(self.db_path)["transactions"], 2)

    def test_validation_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            db.add_transaction("transfer", "Food", "Bad type", 100, "2026-11-01", self.db_path)
        with self.assertRaises(ValueError):
            db.add_transaction("expense", "Food", "Zero", 0, "2026-11-01", self.db_path)
        with self.assertRaises(ValueError):
            db.add_transaction("expense", "Food", "Negative", -50, "2026-11-01", self.db_path)
        with self.assertRaises(ValueError):
            db.add_transaction("expense", "UnknownCat", "Bad cat", 50, "2026-11-01", self.db_path)
        with self.assertRaises(ValueError):
            db.add_transaction("expense", "Food", "   ", 50, "2026-11-01", self.db_path)
        with self.assertRaises(ValueError):
            db.add_transaction("expense", "Food", "Bad date", 50, "01-11-2026", self.db_path)

    def test_parameterized_queries_prevent_sql_injection(self) -> None:
        payload = "Coffee'); DROP TABLE transactions; --"
        tx_id = db.add_transaction(
            "expense", "Food", payload, 120, "2026-11-10", db_path=self.db_path
        )
        row = db.get_transaction_by_id(tx_id, db_path=self.db_path)
        self.assertEqual(row["description"], payload)
        self.assertEqual(db.get_table_counts(self.db_path)["transactions"], 1)

    def test_empty_db_summary_is_zero(self) -> None:
        summary = db.get_financial_summary(db_path=self.db_path)
        self.assertEqual(
            summary,
            {"total_income": 0.0, "total_expenses": 0.0, "balance": 0.0, "savings_rate": 0.0},
        )

    def test_budget_upsert_and_delete(self) -> None:
        b1 = db.upsert_budget("2026-11", "Overall", 15000, 80, db_path=self.db_path)
        b2 = db.upsert_budget("2026-11", "Food", 4000, 75, db_path=self.db_path)
        # Updating same month+category replaces limit without creating a duplicate row
        b2_again = db.upsert_budget("2026-11", "Food", 4500, 85, db_path=self.db_path)
        self.assertEqual(b2, b2_again)

        budgets = db.get_budgets(month="2026-11", db_path=self.db_path)
        self.assertEqual(len(budgets), 2)
        self.assertEqual(budgets[0]["id"], b1)  # 'Overall' ordered first
        self.assertEqual(budgets[1]["limit_amount"], 4500.0)
        self.assertEqual(budgets[1]["alert_threshold"], 85)

        with self.assertRaises(ValueError):
            db.upsert_budget("2026-13", "Food", 1000, 80, db_path=self.db_path)
        with self.assertRaises(ValueError):
            db.upsert_budget("2026-11", "Food", 1000, 120, db_path=self.db_path)

        self.assertTrue(db.delete_budget(b2, db_path=self.db_path))
        self.assertEqual(len(db.get_budgets(month="2026-11", db_path=self.db_path)), 1)

    def test_category_feedback_storage(self) -> None:
        fid = db.save_category_feedback("Swiggy order", "Shopping", "Food", db_path=self.db_path)
        items = db.get_category_feedback(db_path=self.db_path)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["id"], fid)
        self.assertEqual(items[0]["corrected_category"], "Food")


if __name__ == "__main__":
    unittest.main()
