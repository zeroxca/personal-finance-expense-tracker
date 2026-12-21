"""Unit tests for the modular Gemini AI service (offline-safe).

Run from the FinSight-AI directory with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

if "streamlit" not in sys.modules:
    _st_stub = types.ModuleType("streamlit")
    _st_stub.__spec__ = object()
    _st_stub.secrets = {}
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

from utils.ai_service import (  # noqa: E402
    ask_financial_assistant,
    build_financial_context,
    build_system_prompt,
    get_gemini_api_key,
    is_genai_sdk_available,
)


class TestAIService(unittest.TestCase):
    def test_context_for_empty_db_has_no_fake_numbers(self) -> None:
        ctx = build_financial_context([], [], {"currency": "INR", "monthly_savings_goal": "0"})
        self.assertIn("No transactions recorded yet", ctx)
        self.assertIn("Currency: INR", ctx)

    def test_context_includes_live_summary_categories_and_budgets(self) -> None:
        transactions = [
            {"type": "income", "category": "Salary", "description": "Stipend", "amount": 20000, "transaction_date": "2026-11-01"},
            {"type": "expense", "category": "Food", "description": "Lunch", "amount": 4500, "transaction_date": "2026-11-03"},
            {"type": "expense", "category": "Rent", "description": "Hostel", "amount": 8000, "transaction_date": "2026-11-05"},
        ]
        budgets = [
            {"month": "2026-11", "category": "Food", "limit_amount": 4000, "alert_threshold": 80},
        ]
        settings = {"currency": "INR", "monthly_savings_goal": "5000"}

        ctx = build_financial_context(transactions, budgets, settings)
        self.assertIn("20,000.00", ctx)
        self.assertIn("12,500.00", ctx)
        self.assertIn("7,500.00", ctx)
        self.assertIn("EXCEEDED", ctx)
        self.assertIn("Hostel", ctx)

    def test_system_prompt_contains_grounding_and_safety_rules(self) -> None:
        prompt = build_system_prompt("Sample context")
        self.assertIn("Never invent or guess", prompt)
        self.assertIn("Never label unusual spending as fraudulent", prompt)
        self.assertIn("educational", prompt.lower())
        self.assertIn("Sample context", prompt)

    def test_missing_api_key_fails_gracefully(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(get_gemini_api_key())
            res = ask_financial_assistant("How did I spend?", "ctx")
            self.assertFalse(res["ok"])
            self.assertIn("GEMINI_API_KEY", res["error"])

    def test_env_key_is_detected(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-dummy-value"}, clear=True):
            self.assertEqual(get_gemini_api_key(), "test-dummy-value")

    def test_blank_question_rejected(self) -> None:
        res = ask_financial_assistant("   ", "ctx")
        self.assertFalse(res["ok"])

    def test_sdk_check_never_crashes_when_missing(self) -> None:
        result = is_genai_sdk_available()
        self.assertIsInstance(result, bool)


if __name__ == "__main__":
    unittest.main()
