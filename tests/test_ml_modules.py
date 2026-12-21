"""Unit tests for Phase 7 ML module readiness, feature extraction, and honesty rules.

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

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_models.anomaly_detector import (  # noqa: E402
    MIN_ANOMALY_SAMPLES,
    _build_review_note,
    detect_unusual_expenses,
    extract_expense_features,
)
from ml_models.categorizer import (  # noqa: E402
    MIN_TRAINING_SAMPLES,
    check_training_readiness,
    predict_category,
    prepare_training_examples,
)
from ml_models.expense_predictor import (  # noqa: E402
    MIN_PREDICTION_MONTHS,
    build_monthly_expense_series,
    get_next_month_str,
    predict_next_month_expense,
)


class TestMLModules(unittest.TestCase):
    def test_categorizer_refuses_insufficient_data_or_single_class(self) -> None:
        too_few = [
            {"type": "expense", "category": "Food", "description": f"Meal {i}"}
            for i in range(MIN_TRAINING_SAMPLES - 1)
        ]
        too_few.append({"type": "expense", "category": "Bills", "description": "Wifi"})
        self.assertFalse(check_training_readiness(too_few[:-1])["ready"])

        single_class = [
            {"type": "expense", "category": "Food", "description": f"Lunch {i}"}
            for i in range(MIN_TRAINING_SAMPLES + 2)
        ]
        res = check_training_readiness(single_class)
        self.assertFalse(res["ready"])
        self.assertIn("distinct categories", res["reason"])

        # Feedback rows count toward readiness and override/augment examples
        feedback = [{"description": "Power bill", "corrected_category": "Bills"}]
        texts, labels = prepare_training_examples(single_class, feedback)
        self.assertEqual(len(texts), len(single_class) + 1)
        self.assertIn("Bills", labels)
        self.assertTrue(check_training_readiness(single_class, feedback)["ready"])

    def test_categorizer_predict_empty_description_and_missing_model(self) -> None:
        self.assertFalse(predict_category("   ")["available"])
        missing_path = Path(ROOT_DIR) / "trained_models" / "__does_not_exist__.joblib"
        self.assertFalse(predict_category("Swiggy lunch", model_path=missing_path)["available"])

    def test_anomaly_detector_refuses_too_few_samples_and_uses_neutral_notes(self) -> None:
        few_expenses = [
            {"type": "expense", "category": "Food", "amount": 200, "transaction_date": "2026-12-01"}
            for _ in range(MIN_ANOMALY_SAMPLES - 1)
        ]
        result = detect_unusual_expenses(few_expenses, save_model=False)
        self.assertFalse(result["available"])
        self.assertEqual(result["flagged"], [])

        note = _build_review_note(900.0, "Food", {"Food": 200.0}, 200.0)
        self.assertNotIn("fraud", note.lower())
        self.assertIn("4.5x", note)

        feats, medians, overall = extract_expense_features(few_expenses)
        self.assertEqual(len(feats), len(few_expenses))
        self.assertEqual(len(feats[0]), 4)
        self.assertEqual(medians["Food"], 200.0)
        self.assertEqual(overall, 200.0)

    def test_expense_predictor_month_rollover_and_minimum_months(self) -> None:
        self.assertEqual(get_next_month_str("2026-12"), "2027-01")
        self.assertEqual(get_next_month_str("2026-03"), "2026-04")

        two_months = [
            {"type": "expense", "amount": 5000, "transaction_date": "2026-10-05"},
            {"type": "income", "amount": 20000, "transaction_date": "2026-10-01"},
            {"type": "expense", "amount": 6000, "transaction_date": "2026-11-05"},
        ]
        series = build_monthly_expense_series(two_months)
        self.assertEqual(
            series,
            [
                {"month": "2026-10", "actual": 5000.0},
                {"month": "2026-11", "actual": 6000.0},
            ],
        )

        res = predict_next_month_expense(two_months, save_model=False)
        self.assertFalse(res["available"])
        self.assertEqual(res["months_available"], MIN_PREDICTION_MONTHS - 1)


if __name__ == "__main__":
    unittest.main()
