"""Shared CSV parsing, category mapping, and idempotent SQLite import helpers.

Used by both:
- CLI script: ``scripts/import_dataset.py``
- Streamlit UI: ``Import CSV`` tab in ``pages/transactions.py``

Keeping this logic in one module ensures both import paths apply the exact
same category mapping, INR normalization, validation, and duplicate checks.
"""

from __future__ import annotations

import csv
import io
from collections import Counter
from pathlib import Path
from typing import Any

from database import add_transaction, get_transactions, init_db
from utils.helpers import ALL_CATEGORIES, DB_PATH, validate_transaction_input

# Maps dataset-specific category names into FinSight AI's core 11 categories.
CATEGORY_MAPPING: dict[str, str] = {
    "Other": "Others",
    "Apparel": "Shopping",
    "Household": "Bills",
    "Social Life": "Entertainment",
    "Self-development": "Education",
    "Beauty": "Shopping",
    "Gift": "Others",
    "Allowance": "Others",
    "Petty cash": "Others",
}


def normalize_category(raw_category: str) -> str:
    """Map an external CSV category into FinSight AI's supported categories."""
    clean = str(raw_category).strip()
    if clean in ALL_CATEGORIES:
        return clean
    if clean in CATEGORY_MAPPING:
        return CATEGORY_MAPPING[clean]

    # Case-insensitive fallback check
    lower_map = {k.lower(): v for k, v in CATEGORY_MAPPING.items()}
    if clean.lower() in lower_map:
        return lower_map[clean.lower()]
    for cat in ALL_CATEGORIES:
        if cat.lower() == clean.lower():
            return cat

    return "Others"


def _signature(record: dict[str, Any]) -> tuple[str, str, str, float, str]:
    """Build a canonical duplicate-detection key for a transaction."""
    return (
        str(record["type"]).strip().lower(),
        str(record["category"]).strip(),
        str(record["description"]).strip(),
        round(float(record["amount"]), 2),
        str(record["transaction_date"]).strip()[:10],
    )


def parse_transactions_csv_text(
    csv_text: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse cleaned_transactions.csv (or standard FinSight CSV) into clean dicts.

    Always prefers ``amount_inr`` when present so foreign-currency entries
    (e.g., USD) are stored in consistent INR amounts.
    """
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
    if not reader.fieldnames:
        return [], ["CSV file has no header row."]

    field_set = {name.strip() for name in reader.fieldnames if name}
    required_any_type = "transaction_type" in field_set or "type" in field_set
    required_any_amount = "amount_inr" in field_set or "amount" in field_set
    missing = [
        col
        for col in ("transaction_date", "category", "description")
        if col not in field_set
    ]
    if not required_any_type:
        missing.append("transaction_type (or type)")
    if not required_any_amount:
        missing.append("amount_inr (or amount)")
    if missing:
        return [], [f"CSV is missing required columns: {', '.join(missing)}"]

    records: list[dict[str, Any]] = []
    errors: list[str] = []

    for row_num, raw_row in enumerate(reader, start=2):
        try:
            raw_type = raw_row.get("transaction_type") or raw_row.get("type") or ""
            raw_currency = (raw_row.get("currency") or "INR").strip().upper()
            raw_amount_orig = raw_row.get("amount_original") or raw_row.get("amount")
            raw_amount_inr = raw_row.get("amount_inr")
            if raw_amount_orig in (None, "") and raw_amount_inr not in (None, ""):
                raw_amount_orig = raw_amount_inr
            raw_date = str(raw_row.get("transaction_date", "")).strip()
            iso_date = raw_date[:10]
            raw_cat = str(raw_row.get("category", "")).strip()
            mapped_cat = normalize_category(raw_cat)
            raw_desc = str(raw_row.get("description", "")).strip() or "Unspecified"
            raw_account = str(raw_row.get("account", "")).strip() or "Bank Account"

            clean = validate_transaction_input(
                tx_type=raw_type,
                category=mapped_cat,
                description=raw_desc,
                amount=raw_amount_orig,
                transaction_date=iso_date,
                currency=raw_currency,
                amount_inr=raw_amount_inr if raw_amount_inr not in (None, "") else None,
                account=raw_account,
            )
            clean["source_category"] = raw_cat
            clean["missing_description_filled"] = not bool(
                str(raw_row.get("description", "")).strip()
            )
            records.append(clean)
        except Exception as exc:
            errors.append(f"Row {row_num}: {exc}")

    return records, errors


def import_transactions_to_db(
    records: list[dict[str, Any]],
    skip_duplicates: bool = True,
    db_path: Path | str = DB_PATH,
) -> dict[str, Any]:
    """Insert parsed transactions into SQLite safely using Counter-based deduping.

    Using a Counter (instead of a plain set) preserves legitimate identical rows
    within the *same* CSV upload while preventing duplicate insertion when the
    same file is imported a second time.
    """
    init_db(db_path)

    existing_counts: Counter[tuple[str, str, str, float, str]] = Counter()
    if skip_duplicates:
        for row in get_transactions(db_path=db_path):
            existing_counts[_signature(row)] += 1

    inserted = 0
    skipped = 0
    failed = 0
    errors: list[str] = []

    for idx, rec in enumerate(records, start=1):
        sig = _signature(rec)
        if skip_duplicates and existing_counts[sig] > 0:
            existing_counts[sig] -= 1
            skipped += 1
            continue

        try:
            add_transaction(
                tx_type=rec["type"],
                category=rec["category"],
                description=rec["description"],
                amount=rec["amount"],
                transaction_date=rec["transaction_date"],
                db_path=db_path,
                currency=rec.get("currency", "INR"),
                amount_inr=rec.get("amount_inr"),
                account=rec.get("account", "Bank Account"),
            )
            inserted += 1
        except Exception as exc:
            failed += 1
            errors.append(f"Record {idx}: {exc}")

    return {
        "inserted": inserted,
        "skipped_duplicates": skipped,
        "failed": failed,
        "errors": errors,
    }


def export_transactions_to_csv(rows: list[dict[str, Any]]) -> str:
    """Serialize SQLite transaction rows to a clean UTF-8 CSV string."""
    output = io.StringIO()
    fieldnames = [
        "id",
        "transaction_date",
        "transaction_type",
        "category",
        "description",
        "amount",
        "currency",
        "amount_inr",
        "account",
        "created_at",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                "id": row.get("id"),
                "transaction_date": row.get("transaction_date"),
                "transaction_type": str(row.get("type", "")).capitalize(),
                "category": row.get("category"),
                "description": row.get("description"),
                "amount": row.get("amount"),
                "currency": row.get("currency", "INR"),
                "amount_inr": row.get("amount_inr", row.get("amount")),
                "account": row.get("account", "Bank Account"),
                "created_at": row.get("created_at", ""),
            }
        )
    return output.getvalue()
