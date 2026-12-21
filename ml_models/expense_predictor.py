"""Monthly expense predictor using Linear Regression.

Analyzes historical monthly expense totals and estimates upcoming monthly
spending. Refuses to fabricate forecasts when fewer than 3 distinct months
of expense history exist (since a line through 2 points has zero degrees of
freedom to measure fit).
"""

from __future__ import annotations

import importlib.util
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from utils.helpers import MODELS_DIR

DEFAULT_MODEL_PATH = MODELS_DIR / "expense_predictor.joblib"
MIN_PREDICTION_MONTHS = 3


def ml_dependencies_available() -> bool:
    """Return True when numpy, scikit-learn, and joblib are installed."""
    return (
        importlib.util.find_spec("numpy") is not None
        and importlib.util.find_spec("sklearn") is not None
        and importlib.util.find_spec("joblib") is not None
    )


def get_next_month_str(month_str: str) -> str:
    """Advance a 'YYYY-MM' string by exactly one calendar month."""
    year, month = (int(part) for part in month_str.split("-"))
    if month == 12:
        return f"{year + 1:04d}-01"
    return f"{year:04d}-{month + 1:02d}"


def build_monthly_expense_series(transactions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate expense-only totals by YYYY-MM in ascending chronological order."""
    buckets: dict[str, float] = {}
    for row in transactions:
        if row.get("type") != "expense":
            continue
        tx_date = str(row.get("transaction_date", ""))
        if len(tx_date) < 7:
            continue
        month = tx_date[:7]
        buckets[month] = buckets.get(month, 0.0) + float(row["amount"])

    return [
        {"month": m, "actual": round(buckets[m], 2)}
        for m in sorted(buckets.keys())
    ]


def predict_next_month_expense(
    transactions: list[dict[str, Any]],
    save_model: bool = True,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Fit a Linear Regression trend on monthly expenses and forecast next month."""
    series = build_monthly_expense_series(transactions)

    if len(series) < MIN_PREDICTION_MONTHS:
        return {
            "available": False,
            "months_available": len(series),
            "historical": series,
            "next_month": None,
            "predicted_expense": None,
            "reason": (
                f"Need at least {MIN_PREDICTION_MONTHS} distinct months of recorded expenses "
                f"to produce an honest trend forecast (currently {len(series)})."
            ),
        }

    if not ml_dependencies_available():
        return {
            "available": False,
            "months_available": len(series),
            "historical": series,
            "next_month": None,
            "predicted_expense": None,
            "reason": "NumPy, scikit-learn, and joblib are required. Run: pip install -r requirements.txt",
        }

    import joblib
    import numpy as np
    from sklearn.linear_model import LinearRegression

    X = np.arange(len(series), dtype=float).reshape(-1, 1)
    y = np.array([item["actual"] for item in series], dtype=float)

    model = LinearRegression()
    model.fit(X, y)

    fitted = model.predict(X)
    next_index = np.array([[float(len(series))]])
    raw_prediction = float(model.predict(next_index)[0])
    predicted_expense = round(max(raw_prediction, 0.0), 2)
    r2_score = float(model.score(X, y)) if np.var(y) > 0 else 1.0
    slope = round(float(model.coef_[0]), 2)
    next_month = get_next_month_str(series[-1]["month"])

    historical_with_fit = [
        {
            "month": item["month"],
            "actual": item["actual"],
            "fitted": round(max(float(fit_val), 0.0), 2),
        }
        for item, fit_val in zip(series, fitted)
    ]

    if save_model:
        target = Path(model_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": model,
                "trained_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                "months_used": len(series),
                "last_month": series[-1]["month"],
                "r2_score": round(r2_score, 3),
            },
            target,
        )

    return {
        "available": True,
        "months_available": len(series),
        "historical": historical_with_fit,
        "next_month": next_month,
        "predicted_expense": predicted_expense,
        "slope_per_month": slope,
        "r2_score": round(r2_score, 3),
        "reason": None,
    }
