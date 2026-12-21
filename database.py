"""SQLite database layer for FinSight AI.

Provides schema initialization, parameterized CRUD operations, input validation
enforcement, and summary aggregations for:
- transactions
- budgets
- settings
- category_feedback (used in ML Phase 7 to store user corrections)

Every public function accepts an optional ``db_path`` argument so unit tests
can run against an isolated temporary SQLite database.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from utils.helpers import (
    ALL_CATEGORIES,
    DB_PATH,
    EXPENSE_CATEGORIES,
    validate_budget_input,
    validate_month_str,
    validate_transaction_input,
)

DEFAULT_SETTINGS: dict[str, str] = {
    "currency": "INR",
    "budget_warning_threshold": "80",
    "monthly_savings_goal": "0",
}


def _utc_now_iso() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@contextmanager
def get_connection(db_path: Path | str = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a configured SQLite connection that commits or rolls back safely."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _migrate_transactions_table(conn: sqlite3.Connection) -> None:
    """Safely add currency, amount_inr, and account columns without losing data."""
    existing_cols = {
        row["name"]
        for row in conn.execute("PRAGMA table_info(transactions)").fetchall()
    }
    if "currency" not in existing_cols:
        conn.execute(
            "ALTER TABLE transactions ADD COLUMN currency TEXT NOT NULL DEFAULT 'INR'"
        )
    if "amount_inr" not in existing_cols:
        conn.execute("ALTER TABLE transactions ADD COLUMN amount_inr REAL")
        conn.execute(
            "UPDATE transactions SET amount_inr = amount WHERE amount_inr IS NULL"
        )
    if "account" not in existing_cols:
        conn.execute(
            "ALTER TABLE transactions ADD COLUMN account TEXT NOT NULL DEFAULT 'Bank Account'"
        )


def init_db(db_path: Path | str = DB_PATH) -> None:
    """Create all FinSight AI tables, run safe migrations, and seed defaults."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                type TEXT NOT NULL CHECK (type IN ('income', 'expense')),
                category TEXT NOT NULL,
                description TEXT NOT NULL,
                amount REAL NOT NULL CHECK (amount > 0),
                currency TEXT NOT NULL DEFAULT 'INR',
                amount_inr REAL,
                account TEXT NOT NULL DEFAULT 'Bank Account',
                transaction_date TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_transactions_date
                ON transactions (transaction_date);

            CREATE INDEX IF NOT EXISTS idx_transactions_type_category
                ON transactions (type, category);

            CREATE TABLE IF NOT EXISTS budgets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                month TEXT NOT NULL,
                category TEXT NOT NULL,
                limit_amount REAL NOT NULL CHECK (limit_amount > 0),
                alert_threshold INTEGER NOT NULL DEFAULT 80
                    CHECK (alert_threshold BETWEEN 1 AND 100),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE (month, category)
            );

            CREATE INDEX IF NOT EXISTS idx_budgets_month
                ON budgets (month);

            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS category_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                description TEXT NOT NULL,
                predicted_category TEXT,
                corrected_category TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )

        # Migrate pre-existing databases safely without dropping any rows.
        _migrate_transactions_table(conn)

        now = _utc_now_iso()
        for key, value in DEFAULT_SETTINGS.items():
            conn.execute(
                """
                INSERT OR IGNORE INTO settings (key, value, updated_at)
                VALUES (?, ?, ?)
                """,
                (key, value, now),
            )


# ---------------------------------------------------------------------------
# Transactions CRUD
# ---------------------------------------------------------------------------


def add_transaction(
    tx_type: str,
    category: str,
    description: str,
    amount: float,
    transaction_date: str,
    db_path: Path | str = DB_PATH,
    currency: str = "INR",
    amount_inr: float | None = None,
    account: str = "Bank Account",
) -> int:
    """Validate and insert a new transaction, returning its row ID."""
    clean = validate_transaction_input(
        tx_type=tx_type,
        category=category,
        description=description,
        amount=amount,
        transaction_date=transaction_date,
        currency=currency,
        amount_inr=amount_inr,
        account=account,
    )
    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO transactions
                (type, category, description, amount, currency, amount_inr, account,
                 transaction_date, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clean["type"],
                clean["category"],
                clean["description"],
                clean["amount"],
                clean["currency"],
                clean["amount_inr"],
                clean["account"],
                clean["transaction_date"],
                now,
                now,
            ),
        )
        return int(cursor.lastrowid)


_SORT_CLAUSES: dict[str, str] = {
    "date_desc": "transaction_date DESC, id DESC",
    "date_asc": "transaction_date ASC, id ASC",
    "amount_desc": "COALESCE(amount_inr, amount) DESC, id DESC",
    "amount_asc": "COALESCE(amount_inr, amount) ASC, id ASC",
    "category_asc": "category ASC, transaction_date DESC, id DESC",
}


def get_transactions(
    tx_type: str | None = None,
    category: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    search_query: str | None = None,
    sort_by: str = "date_desc",
    limit: int | None = None,
    db_path: Path | str = DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch transactions matching optional filters, search, and sort order."""
    clauses: list[str] = []
    params: list[Any] = []

    if tx_type is not None:
        normalized_type = tx_type.strip().lower()
        if normalized_type not in ("income", "expense"):
            raise ValueError("Transaction type filter must be 'income' or 'expense'.")
        clauses.append("type = ?")
        params.append(normalized_type)

    if category is not None:
        clauses.append("category = ?")
        params.append(category.strip())

    if start_date is not None:
        clauses.append("transaction_date >= ?")
        params.append(start_date.strip())

    if end_date is not None:
        clauses.append("transaction_date <= ?")
        params.append(end_date.strip())

    if search_query is not None and search_query.strip():
        like_term = f"%{search_query.strip()}%"
        clauses.append("(description LIKE ? OR category LIKE ? OR account LIKE ?)")
        params.extend([like_term, like_term, like_term])

    order_clause = _SORT_CLAUSES.get(sort_by, _SORT_CLAUSES["date_desc"])
    query = "SELECT * FROM transactions"
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += f" ORDER BY {order_clause}"

    if limit is not None:
        if limit <= 0:
            raise ValueError("Limit must be a positive integer.")
        query += " LIMIT ?"
        params.append(int(limit))

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def get_transaction_by_id(
    transaction_id: int,
    db_path: Path | str = DB_PATH,
) -> dict[str, Any] | None:
    """Return a single transaction dict by ID, or None if not found."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM transactions WHERE id = ?",
            (int(transaction_id),),
        ).fetchone()
    return dict(row) if row is not None else None


def update_transaction(
    transaction_id: int,
    tx_type: str,
    category: str,
    description: str,
    amount: float,
    transaction_date: str,
    db_path: Path | str = DB_PATH,
    currency: str = "INR",
    amount_inr: float | None = None,
    account: str = "Bank Account",
) -> bool:
    """Validate and update an existing transaction. Returns True if a row changed."""
    clean = validate_transaction_input(
        tx_type=tx_type,
        category=category,
        description=description,
        amount=amount,
        transaction_date=transaction_date,
        currency=currency,
        amount_inr=amount_inr,
        account=account,
    )
    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE transactions
            SET type = ?, category = ?, description = ?, amount = ?,
                currency = ?, amount_inr = ?, account = ?,
                transaction_date = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                clean["type"],
                clean["category"],
                clean["description"],
                clean["amount"],
                clean["currency"],
                clean["amount_inr"],
                clean["account"],
                clean["transaction_date"],
                now,
                int(transaction_id),
            ),
        )
        return cursor.rowcount > 0


def delete_transaction(
    transaction_id: int,
    db_path: Path | str = DB_PATH,
) -> bool:
    """Delete a transaction by ID. Returns True if a row was deleted."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM transactions WHERE id = ?",
            (int(transaction_id),),
        )
        return cursor.rowcount > 0


def get_table_counts(db_path: Path | str = DB_PATH) -> dict[str, int]:
    """Return live row counts for core tables."""
    with get_connection(db_path) as conn:
        tx_count = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        budget_count = conn.execute("SELECT COUNT(*) FROM budgets").fetchone()[0]
        feedback_count = conn.execute("SELECT COUNT(*) FROM category_feedback").fetchone()[0]
    return {
        "transactions": int(tx_count),
        "budgets": int(budget_count),
        "category_feedback": int(feedback_count),
    }


def get_financial_summary(
    month: str | None = None,
    db_path: Path | str = DB_PATH,
) -> dict[str, float]:
    """Compute total income, expenses, balance, and savings rate from SQLite.

    When ``month`` (``YYYY-MM``) is provided, totals are restricted to that month.
    """
    params: list[Any] = []
    where_clause = ""
    if month is not None:
        clean_month = validate_month_str(month)
        where_clause = "WHERE transaction_date LIKE ?"
        params.append(f"{clean_month}-%")

    query = f"""
        SELECT
            COALESCE(SUM(CASE WHEN type = 'income' THEN COALESCE(amount_inr, amount) ELSE 0 END), 0.0) AS total_income,
            COALESCE(SUM(CASE WHEN type = 'expense' THEN COALESCE(amount_inr, amount) ELSE 0 END), 0.0) AS total_expenses
        FROM transactions
        {where_clause}
    """
    with get_connection(db_path) as conn:
        row = conn.execute(query, params).fetchone()

    total_income = float(row["total_income"])
    total_expenses = float(row["total_expenses"])
    balance = total_income - total_expenses
    savings_rate = (balance / total_income * 100.0) if total_income > 0 else 0.0

    return {
        "total_income": round(total_income, 2),
        "total_expenses": round(total_expenses, 2),
        "balance": round(balance, 2),
        "savings_rate": round(savings_rate, 2),
    }


# ---------------------------------------------------------------------------
# Budgets CRUD
# ---------------------------------------------------------------------------


def upsert_budget(
    month: str,
    category: str,
    limit_amount: float,
    alert_threshold: int = 80,
    db_path: Path | str = DB_PATH,
) -> int:
    """Create or update a monthly budget limit for 'Overall' or an expense category."""
    clean = validate_budget_input(
        month=month,
        category=category,
        limit_amount=limit_amount,
        alert_threshold=alert_threshold,
        allowed_categories=["Overall", *EXPENSE_CATEGORIES],
    )
    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO budgets (month, category, limit_amount, alert_threshold, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(month, category) DO UPDATE SET
                limit_amount = excluded.limit_amount,
                alert_threshold = excluded.alert_threshold,
                updated_at = excluded.updated_at
            """,
            (
                clean["month"],
                clean["category"],
                clean["limit_amount"],
                clean["alert_threshold"],
                now,
                now,
            ),
        )
        row = conn.execute(
            "SELECT id FROM budgets WHERE month = ? AND category = ?",
            (clean["month"], clean["category"]),
        ).fetchone()
        return int(row["id"])


def get_budgets(
    month: str | None = None,
    db_path: Path | str = DB_PATH,
) -> list[dict[str, Any]]:
    """Return budgets ordered by month descending, with 'Overall' first."""
    params: list[Any] = []
    where_clause = ""
    if month is not None:
        where_clause = "WHERE month = ?"
        params.append(validate_month_str(month))

    query = f"""
        SELECT * FROM budgets
        {where_clause}
        ORDER BY month DESC, CASE WHEN category = 'Overall' THEN 0 ELSE 1 END, category ASC
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def delete_budget(budget_id: int, db_path: Path | str = DB_PATH) -> bool:
    """Delete a budget entry by ID. Returns True if deleted."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM budgets WHERE id = ?",
            (int(budget_id),),
        )
        return cursor.rowcount > 0


# ---------------------------------------------------------------------------
# User Settings
# ---------------------------------------------------------------------------


def get_setting(
    key: str,
    default: str | None = None,
    db_path: Path | str = DB_PATH,
) -> str | None:
    """Retrieve a single setting value by key."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT value FROM settings WHERE key = ?",
            (key.strip(),),
        ).fetchone()
    if row is None:
        return default
    return str(row["value"])


def set_setting(
    key: str,
    value: str | int | float,
    db_path: Path | str = DB_PATH,
) -> None:
    """Insert or update a user preference in the settings table."""
    clean_key = key.strip()
    if not clean_key:
        raise ValueError("Setting key cannot be empty.")
    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO settings (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_at = excluded.updated_at
            """,
            (clean_key, str(value), now),
        )


def get_all_settings(db_path: Path | str = DB_PATH) -> dict[str, str]:
    """Return all stored settings merged on top of safe defaults."""
    merged = dict(DEFAULT_SETTINGS)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT key, value FROM settings").fetchall()
    for row in rows:
        merged[str(row["key"])] = str(row["value"])
    return merged


# ---------------------------------------------------------------------------
# ML Categorization Feedback (Phase 7)
# ---------------------------------------------------------------------------


def save_category_feedback(
    description: str,
    predicted_category: str | None,
    corrected_category: str,
    db_path: Path | str = DB_PATH,
) -> int:
    """Record a user-corrected category prediction for future model retraining."""
    clean_desc = description.strip()
    if not clean_desc:
        raise ValueError("Feedback description cannot be empty.")
    if corrected_category not in ALL_CATEGORIES:
        raise ValueError(f"Unknown category: {corrected_category}")

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO category_feedback
                (description, predicted_category, corrected_category, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (clean_desc, predicted_category, corrected_category, _utc_now_iso()),
        )
        return int(cursor.lastrowid)


def get_category_feedback(db_path: Path | str = DB_PATH) -> list[dict[str, Any]]:
    """Return stored user corrections ordered from oldest to newest."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM category_feedback ORDER BY id ASC"
        ).fetchall()
    return [dict(row) for row in rows]
