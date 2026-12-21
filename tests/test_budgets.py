"""Unit tests for budget status evaluation and analytics helpers.

Run from the FinSight-AI directory with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

if "streamlit" not in sys.modules:
    _st_stub = types.ModuleType("streamlit")
    _st_stub.__spec__ = object()
    sys.modules["streamlit"] = _st_stub

if "plotly" not in sys.modules:
    _plotly = types.ModuleType("plotly")
    _go = types.ModuleType("plotly.graph_objects")
    _go.Figure = object
    _plotly.graph_objects = _go
    sys.modules["plotly"] = _plotly
    sys.modules["plotly.graph_objects"] = _go

if "pandas" not in sys.modules:
    sys.modules["pandas"] = types.ModuleType("pandas")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pages.analytics import _compute_mom_expense_change  # noqa: E402
from pages.budgets import evaluate_budget_status  # noqa: E402


class TestBudgetsAndAnalytics(unittest.TestCase):
    def setUp(self) -> None:
        self.transactions = [
            {"type": "income", "category": "Salary", "amount": 30000, "transaction_date": "2026-12-01"},
            {"type": "expense", "category": "Food", "amount": 3200, "transaction_date": "2026-12-03"},
            {"type": "expense", "category": "Rent", "amount": 9000, "transaction_date": "2026-12-04"},
            {"type": "expense", "category": "Shopping", "amount": 5500, "transaction_date": "2026-12-06"},
            # Different month should NOT affect 2026-12 budgets
            {"type": "expense", "category": "Food", "amount": 9999, "transaction_date": "2026-11-10"},
        ]

    def test_budget_on_track(self) -> None:
        budget = {"id": 1, "month": "2026-12", "category": "Rent", "limit_amount": 15000, "alert_threshold": 80}
        res = evaluate_budget_status(budget, self.transactions)
        self.assertEqual(res["spent"], 9000.0)
        self.assertEqual(res["remaining"], 6000.0)
        self.assertEqual(res["utilization_pct"], 60.0)
        self.assertEqual(res["status"], "ok")

    def test_budget_warning_threshold(self) -> None:
        budget = {"id": 2, "month": "2026-12", "category": "Food", "limit_amount": 4000, "alert_threshold": 75}
        res = evaluate_budget_status(budget, self.transactions)
        self.assertEqual(res["spent"], 3200.0)
        self.assertEqual(res["utilization_pct"], 80.0)
        self.assertEqual(res["status"], "warning")

    def test_budget_critical_90_percent_threshold(self) -> None:
        budget = {"id": 5, "month": "2026-12", "category": "Food", "limit_amount": 3500, "alert_threshold": 75}
        res = evaluate_budget_status(budget, self.transactions)
        self.assertEqual(res["spent"], 3200.0)
        self.assertEqual(res["utilization_pct"], 91.4)
        self.assertEqual(res["status"], "critical")

    def test_budget_exceeded(self) -> None:
        budget = {"id": 3, "month": "2026-12", "category": "Shopping", "limit_amount": 5000, "alert_threshold": 80}
        res = evaluate_budget_status(budget, self.transactions)
        self.assertEqual(res["spent"], 5500.0)
        self.assertEqual(res["remaining"], -500.0)
        self.assertEqual(res["utilization_pct"], 110.0)
        self.assertEqual(res["status"], "exceeded")

    def test_overall_budget_excludes_income_and_other_months(self) -> None:
        budget = {"id": 4, "month": "2026-12", "category": "Overall", "limit_amount": 20000, "alert_threshold": 85}
        res = evaluate_budget_status(budget, self.transactions)
        self.assertEqual(res["spent"], 17700.0)
        self.assertEqual(res["remaining"], 2300.0)
        self.assertEqual(res["status"], "warning")  # 88.5% >= 85%

    def test_mom_expense_change(self) -> None:
        self.assertEqual(_compute_mom_expense_change([]), ("—", "Requires 2+ months of data"))
        val, meta = _compute_mom_expense_change(
            [
                {"month": "2026-10", "expenses": 10000.0},
                {"month": "2026-11", "expenses": 8000.0},
            ]
        )
        self.assertEqual(val, "-20.0%")
        self.assertEqual(meta, "2026-11 vs 2026-10")


if __name__ == "__main__":
    unittest.main()
