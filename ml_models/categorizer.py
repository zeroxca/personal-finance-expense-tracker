"""Smart expense categorizer using TF-IDF + Logistic Regression.

Trains strictly on the user's own SQLite expense transactions plus any
user-corrected feedback saved in ``category_feedback``. Refuses to fake
predictions when there is not enough labeled data.
"""

from __future__ import annotations

import importlib.util
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from utils.helpers import MODELS_DIR

DEFAULT_MODEL_PATH = MODELS_DIR / "expense_categorizer.joblib"
MIN_TRAINING_SAMPLES = 12
MIN_UNIQUE_CATEGORIES = 2


def ml_dependencies_available() -> bool:
    """Return True when scikit-learn and joblib are installed."""
    return (
        importlib.util.find_spec("sklearn") is not None
        and importlib.util.find_spec("joblib") is not None
    )


def prepare_training_examples(
    transactions: list[dict[str, Any]],
    feedback_rows: list[dict[str, Any]] | None = None,
) -> tuple[list[str], list[str]]:
    """Combine labeled expense transactions and user corrections into (X, y)."""
    texts: list[str] = []
    labels: list[str] = []

    for row in transactions:
        if row.get("type") != "expense":
            continue
        desc = str(row.get("description", "")).strip()
        cat = str(row.get("category", "")).strip()
        if desc and cat:
            texts.append(desc)
            labels.append(cat)

    if feedback_rows:
        for fb in feedback_rows:
            desc = str(fb.get("description", "")).strip()
            cat = str(fb.get("corrected_category", "")).strip()
            if desc and cat:
                texts.append(desc)
                labels.append(cat)

    return texts, labels


def check_training_readiness(
    transactions: list[dict[str, Any]],
    feedback_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Check honestly whether enough labeled data exists to train the classifier."""
    texts, labels = prepare_training_examples(transactions, feedback_rows)
    unique_categories = sorted(set(labels))
    count = len(texts)

    if count < MIN_TRAINING_SAMPLES:
        return {
            "ready": False,
            "sample_count": count,
            "category_count": len(unique_categories),
            "categories": unique_categories,
            "reason": (
                f"Need at least {MIN_TRAINING_SAMPLES} labeled expense examples "
                f"(currently {count}). Add more expenses or corrections to train."
            ),
        }

    if len(unique_categories) < MIN_UNIQUE_CATEGORIES:
        return {
            "ready": False,
            "sample_count": count,
            "category_count": len(unique_categories),
            "categories": unique_categories,
            "reason": (
                f"Need expenses across at least {MIN_UNIQUE_CATEGORIES} distinct categories "
                f"(currently {len(unique_categories)})."
            ),
        }

    return {
        "ready": True,
        "sample_count": count,
        "category_count": len(unique_categories),
        "categories": unique_categories,
        "reason": None,
    }


def train_categorizer(
    transactions: list[dict[str, Any]],
    feedback_rows: list[dict[str, Any]] | None = None,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Train a TF-IDF + LogisticRegression pipeline and persist with joblib."""
    if not ml_dependencies_available():
        return {
            "trained": False,
            "reason": "Scikit-learn and joblib are required. Run: pip install -r requirements.txt",
        }

    readiness = check_training_readiness(transactions, feedback_rows)
    if not readiness["ready"]:
        return {"trained": False, "reason": readiness["reason"], **readiness}

    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    texts, labels = prepare_training_examples(transactions, feedback_rows)

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=1,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    pipeline.fit(texts, labels)

    bundle = {
        "pipeline": pipeline,
        "trained_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "sample_count": len(texts),
        "categories": readiness["categories"],
    }

    target = Path(model_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, target)

    return {
        "trained": True,
        "model_path": str(target),
        "trained_at": bundle["trained_at"],
        "sample_count": bundle["sample_count"],
        "categories": bundle["categories"],
        "reason": None,
    }


def get_model_metadata(model_path: Path | str = DEFAULT_MODEL_PATH) -> dict[str, Any] | None:
    """Return metadata for a saved categorizer model, or None if unavailable."""
    target = Path(model_path)
    if not target.exists() or not ml_dependencies_available():
        return None
    import joblib

    bundle = joblib.load(target)
    return {
        "trained_at": bundle.get("trained_at"),
        "sample_count": bundle.get("sample_count", 0),
        "categories": bundle.get("categories", []),
    }


def predict_category(
    description: str,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Predict an expense category from a description using the saved ML model."""
    clean_desc = str(description).strip()
    if not clean_desc:
        return {
            "available": False,
            "reason": "Enter a transaction description before requesting a prediction.",
        }

    if not ml_dependencies_available():
        return {
            "available": False,
            "reason": "Scikit-learn and joblib are not installed yet.",
        }

    target = Path(model_path)
    if not target.exists():
        return {
            "available": False,
            "reason": (
                "No trained categorizer model found yet. Train it after recording "
                f"at least {MIN_TRAINING_SAMPLES} labeled expenses across "
                f"{MIN_UNIQUE_CATEGORIES}+ categories."
            ),
        }

    import joblib

    bundle = joblib.load(target)
    pipeline = bundle["pipeline"]
    proba = pipeline.predict_proba([clean_desc])[0]
    classes = list(pipeline.classes_)

    ranked = sorted(
        zip(classes, (float(p) for p in proba)),
        key=lambda item: -item[1],
    )
    top_category, top_conf = ranked[0]

    return {
        "available": True,
        "predicted_category": top_category,
        "confidence": round(top_conf * 100.0, 1),
        "top_alternatives": [
            {"category": cat, "confidence": round(conf * 100.0, 1)}
            for cat, conf in ranked[1:3]
        ],
        "trained_samples": bundle.get("sample_count", 0),
        "reason": None,
    }
