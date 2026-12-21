"""Unit tests for pure-Python financial chart aggregation helpers.

Run from the FinSight-AI directory with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

# Allow running aggregation tests even before Streamlit or Plotly are installed.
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

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.charts import (  # noqa: E402
    aggregate_category_spending,
    aggregate_monthly_cashflow,
    aggregate_weekly_spending,
    get_available_months,
)


class TestChartAggregations(unittest.TestCase):
    def setUp(self) -> None:
        self.sample_rows = [
            {"type": "income", "category": "Salary", "amount": 30000, "transaction_date": "2026-10-01"},
            {"type": "expense", "category": "Rent", "amount": 8000, "transaction_date": "2026-10-03"},
            {"type": "expense", "category": "Food", "amount": 2000, "transaction_date": "2026-10-10"},
            {"type": "income", "category": "Freelance", "amount": 10000, "transaction_date": "2026-11-02"},
            {"type": "expense", "category": "Food", "amount": 3000, "transaction_date": "2026-11-05"},
            {"type": "expense", "category": "Bills", "amount": 1000, "transaction_date": "2026-11-08"},
        ]

    def test_get_available_months_newest_first(self) -> None:
        self.assertEqual(get_available_months(self.sample_rows), ["2026-11", "2026-10"])
        self.assertEqual(get_available_months([]), [])

    def test_aggregate_monthly_cashflow(self) -> None:
        monthly = aggregate_monthly_cashflow(self.sample_rows)
        self.assertEqual(
            monthly,
            [
                {"month": "2026-10", "income": 30000.0, "expenses": 10000.0, "net": 20000.0},
                {"month": "2026-11", "income": 10000.0, "expenses": 4000.0, "net": 6000.0},
            ],
        )

    def test_aggregate_category_spending_all_and_single_month(self) -> None:
        all_cats = aggregate_category_spending(self.sample_rows)
        self.assertEqual(all_cats[0]["category"], "Rent")
        self.assertEqual(all_cats[0]["amount"], 8000.0)
        self.assertEqual(all_cats[1]["category"], "Food")
        self.assertEqual(all_cats[1]["amount"], 5000.0)
        self.assertAlmostEqual(sum(c["share_pct"] for c in all_cats), 100.0, delta=0.2)

        nov_cats = aggregate_category_spending(self.sample_rows, month="2026-11")
        self.assertEqual(
            nov_cats,
            [
                {"category": "Food", "amount": 3000.0, "share_pct": 75.0},
                {"category": "Bills", "amount": 1000.0, "share_pct": 25.0},
            ],
        )

    def test_empty_inputs_return_empty_lists(self) -> None:
        self.assertEqual(aggregate_monthly_cashflow([]), [])
        self.assertEqual(aggregate_category_spending([]), [])

    def test_aggregate_weekly_spending(self) -> None:
        weekly = aggregate_weekly_spending(self.sample_rows)
        self.assertEqual(len(weekly), 7)
        self.assertEqual([w["day"] for w in weekly], ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        self.assertEqual(sum(w["amount"] for w in weekly), 14000.0)


if __name__ == "__main__":
    unittest.main()
