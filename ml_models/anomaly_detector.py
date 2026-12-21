"""Unusual expense detector using Isolation Forest.

Identifies expense transactions that differ noticeably from the user's own
historical spending patterns (amount relative to category median, log amount,
day of week, and day of month).

Important: Unusual transactions are surfaced strictly as neutral review
warnings — never automatically labeled as fraudulent.
"""

from __future__ import annotations

import importlib.util
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any

from utils.helpers import MODELS_DIR

DEFAULT_MODEL_PATH = MODELS_DIR / "anomaly_detector.joblib"
MIN_ANOMALY_SAMPLES = 15


def ml_dependencies_available() -> bool:
    """Return True when numpy, scikit-learn, and joblib are installed."""
    return (
        importlib.util.find_spec("numpy") is not None
        and importlib.util.find_spec("sklearn") is not None
        and importlib.util.find_spec("joblib") is not None
    )


def _compute_category_medians(expenses: list[dict[str, Any]]) -> tuple[dict[str, float], float]:
    """Compute median amount per category plus overall fallback median."""
    all_amounts = [float(r["amount"]) for r in expenses if float(r["amount"]) > 0]
    overall_median = float(median(all_amounts)) if all_amounts else 1.0

    grouped: dict[str, list[float]] = defaultdict(list)
    for row in expenses:
        amt = float(row["amount"])
        if amt > 0:
            grouped[str(row["category"])].append(amt)

    cat_medians: dict[str, float] = {}
    for cat, amounts in grouped.items():
        cat_medians[cat] = float(median(amounts)) if len(amounts) >= 2 else overall_median
    return cat_medians, overall_median


def extract_expense_features(
    expenses: list[dict[str, Any]],
) -> tuple[list[list[float]], dict[str, float], float]:
    """Build numeric feature vectors for Isolation Forest from expense rows."""
    cat_medians, overall_median = _compute_category_medians(expenses)
    features: list[list[float]] = []

    for row in expenses:
        amount = float(row["amount"])
        baseline = cat_medians.get(str(row["category"]), overall_median) or 1.0
        ratio = amount / baseline

        try:
            dt = datetime.strptime(str(row["transaction_date"]), "%Y-%m-%d")
            day_of_week = float(dt.weekday())
            day_of_month = float(dt.day)
        except ValueError:
            day_of_week = 0.0
            day_of_month = 1.0

        features.append([math.log1p(max(amount, 0.0)), ratio, day_of_week, day_of_month])

    return features, cat_medians, overall_median


def _build_review_note(
    amount: float,
    category: str,
    cat_medians: dict[str, float],
    overall_median: float,
) -> str:
    """Create a neutral, non-accusatory explanation of why an entry stood out."""
    baseline = cat_medians.get(category, overall_median) or 1.0
    ratio = amount / baseline
    if ratio >= 1.5:
        return (
            f"{ratio:.1f}x higher than your typical {category} expense — "
            "worth reviewing to confirm it was expected."
        )
    if ratio <= 0.4:
        return (
            f"Notably lower than your typical {category} expense — "
            "differs from your usual pattern."
        )
    return "Timing or amount differs from your historical spending pattern — please review."


def detect_unusual_expenses(
    transactions: list[dict[str, Any]],
    contamination: float | str = 0.08,
    save_model: bool = True,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Run Isolation Forest over expense transactions and return review warnings."""
    expenses = [r for r in transactions if r.get("type") == "expense"]

    if len(expenses) < MIN_ANOMALY_SAMPLES:
        return {
            "available": False,
            "checked_count": len(expenses),
            "flagged": [],
            "reason": (
                f"Need at least {MIN_ANOMALY_SAMPLES} expense transactions for reliable "
                f"unusual-expense detection (currently {len(expenses)})."
            ),
        }

    if not ml_dependencies_available():
        return {
            "available": False,
            "checked_count": len(expenses),
            "flagged": [],
            "reason": "NumPy, scikit-learn, and joblib are required. Run: pip install -r requirements.txt",
        }

    import joblib
    import numpy as np
    from sklearn.ensemble import IsolationForest

    features, cat_medians, overall_median = extract_expense_features(expenses)
    X = np.array(features, dtype=float)

    model = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=42,
    )
    preds = model.fit_predict(X)
    scores = model.decision_function(X)

    if save_model:
        target = Path(model_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": model,
                "trained_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                "sample_count": len(expenses),
                "category_medians": cat_medians,
                "overall_median": overall_median,
            },
            target,
        )

    flagged: list[dict[str, Any]] = []
    for row, pred, score in zip(expenses, preds, scores):
        if int(pred) == -1:
            amt = float(row["amount"])
            cat = str(row["category"])
            flagged.append(
                {
                    "id": row.get("id"),
                    "transaction_date": row.get("transaction_date"),
                    "category": cat,
                    "description": row.get("description"),
                    "amount": round(amt, 2),
                    "anomaly_score": round(float(score), 4),
                    "review_note": _build_review_note(amt, cat, cat_medians, overall_median),
                }
            )

    flagged.sort(key=lambda item: item["anomaly_score"])
    return {
        "available": True,
        "checked_count": len(expenses),
        "flagged": flagged,
        "reason": None,
    }
