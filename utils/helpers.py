"""Shared constants, formatting, and reusable UI components for FinSight AI."""

from __future__ import annotations

from datetime import date, datetime
from html import escape
from pathlib import Path
from typing import Any, Iterable

import streamlit as st

# ---------------------------------------------------------------------------
# Application Metadata & Paths
# ---------------------------------------------------------------------------

APP_NAME = "FinSight AI"
APP_SUBTITLE = "Personal Finance & Expense Intelligence"
APP_VERSION = "0.2.0"

BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "assets"
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "trained_models"
DB_PATH = DATA_DIR / "finsight.db"
STYLES_PATH = ASSETS_DIR / "styles.css"
LOGO_PATH = ASSETS_DIR / "logo.svg"
ICON_PATH = ASSETS_DIR / "icon.svg"

# ---------------------------------------------------------------------------
# Financial Domain Constants
# ---------------------------------------------------------------------------

EXPENSE_CATEGORIES: list[str] = [
    "Food",
    "Shopping",
    "Transportation",
    "Education",
    "Entertainment",
    "Healthcare",
    "Bills",
    "Rent",
    "Travel",
    "Household",
    "Other",
    "Others",
]

INCOME_CATEGORIES: list[str] = [
    "Salary",
    "Freelance",
    "Business",
    "Investment Income",
    "Allowance",
    "Other",
    "Others",
]

ALL_CATEGORIES: list[str] = [
    "Food",
    "Shopping",
    "Transportation",
    "Education",
    "Entertainment",
    "Healthcare",
    "Bills",
    "Rent",
    "Travel",
    "Household",
    "Salary",
    "Freelance",
    "Business",
    "Investment Income",
    "Allowance",
    "Other",
    "Others",
]

PAYMENT_ACCOUNTS: list[str] = [
    "UPI",
    "Bank Account",
    "Cash",
    "Credit Card",
    "Debit Card",
    "CUB - online payment",
    "Other",
]

TRANSACTION_TYPES: tuple[str, ...] = ("income", "expense")

CURRENCY_SYMBOLS: dict[str, str] = {
    "INR": "₹",
    "USD": "$",
    "EUR": "€",
    "GBP": "£",
}

# Approximate reference conversion rates to INR when user enters non-INR amounts
# without specifying a custom INR equivalent.
CURRENCY_TO_INR: dict[str, float] = {
    "INR": 1.0,
    "USD": 84.0,
    "EUR": 91.0,
    "GBP": 106.0,
}

# ---------------------------------------------------------------------------
# Minimal Lucide-style SVG Icons (stroke-based, single color)
# ---------------------------------------------------------------------------

_ICON_PATHS: dict[str, str] = {
    "grid": (
        '<rect x="3" y="3" width="7" height="7" rx="1"/>'
        '<rect x="14" y="3" width="7" height="7" rx="1"/>'
        '<rect x="14" y="14" width="7" height="7" rx="1"/>'
        '<rect x="3" y="14" width="7" height="7" rx="1"/>'
    ),
    "receipt": (
        '<path d="M4 2v20l2-1 2 1 2-1 2 1 2-1 2 1 2-1 2 1V2l-2 1-2-1-2 1-2-1-2 1-2-1-2 1Z"/>'
        '<path d="M14 8H8"/><path d="M16 12H8"/><path d="M13 16H8"/>'
    ),
    "bar_chart": (
        '<path d="M3 3v18h18"/>'
        '<path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>'
    ),
    "wallet": (
        '<path d="M21 12V7H5a2 2 0 0 1 0-4h14v4"/>'
        '<path d="M3 5v14a2 2 0 0 0 2 2h16v-5"/>'
        '<path d="M18 12a2 2 0 0 0 0 4h4v-4Z"/>'
    ),
    "sparkles": (
        '<path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/>'
    ),
    "settings": (
        '<circle cx="12" cy="12" r="3"/>'
        '<path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M4.93 19.07l1.41-1.41m11.32-11.32 1.41-1.41"/>'
    ),
    "arrow_up_right": '<path d="M7 17 17 7"/><path d="M7 7h10v10"/>',
    "arrow_down_right": '<path d="m7 7 10 10"/><path d="M17 7v10H7"/>',
    "piggy_bank": (
        '<path d="M19 5c-1.5 0-2.8 1.4-3 2-3.5-1.5-11-.3-11 5 0 1.8 0 3 2 4.5V20h4v-2h3v2h4v-4c1-.5 1.7-1 2-2h2v-4h-2c0-1-.5-1.5-1-2V5Z"/>'
        '<path d="M2 9v1c0 1.1.9 2 2 2h1"/>'
    ),
    "trending_up": '<path d="m22 7-8.5 8.5-5-5L2 17"/><path d="M16 7h6v6"/>',
    "inbox": (
        '<polyline points="22 12 16 12 14 15 10 15 8 12 2 12"/>'
        '<path d="M5.45 5.11 2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.45-6.89A2 2 0 0 0 16.76 4H7.24a2 2 0 0 0-1.79 1.11z"/>'
    ),
    "database": (
        '<ellipse cx="12" cy="5" rx="9" ry="3"/>'
        '<path d="M3 5v14a9 3 0 0 0 18 0V5"/>'
        '<path d="M3 12a9 3 0 0 0 18 0"/>'
    ),
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "pie_chart": (
        '<path d="M21.21 15.89A10 10 0 1 1 8 2.83"/>'
        '<path d="M22 12A10 10 0 0 0 12 2v10z"/>'
    ),
}


def get_icon_svg(name: str, size: int = 18) -> str:
    """Return an inline Lucide-style SVG string for the given icon name."""
    inner = _ICON_PATHS.get(name, _ICON_PATHS["inbox"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        f"{inner}</svg>"
    )


# ---------------------------------------------------------------------------
# Formatting Helpers
# ---------------------------------------------------------------------------


def format_currency(amount: float, currency_code: str = "INR") -> str:
    """Format a numeric amount with the selected currency symbol."""
    symbol = CURRENCY_SYMBOLS.get(currency_code, "₹")
    if amount < 0:
        return f"-{symbol}{abs(amount):,.2f}"
    return f"{symbol}{amount:,.2f}"


# ---------------------------------------------------------------------------
# Input Validation Helpers (Shared by UI & Database Layers)
# ---------------------------------------------------------------------------


def validate_iso_date(value: str | date) -> str:
    """Validate and normalize a date to ISO ``YYYY-MM-DD`` format."""
    if isinstance(value, date):
        return value.isoformat()
    raw = str(value).strip()
    try:
        parsed = datetime.strptime(raw, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError("Date must be in YYYY-MM-DD format.") from exc
    return parsed.isoformat()


def validate_month_str(value: str) -> str:
    """Validate a month string in ``YYYY-MM`` format."""
    raw = str(value).strip()
    try:
        parsed = datetime.strptime(raw, "%Y-%m")
    except ValueError as exc:
        raise ValueError("Month must be in YYYY-MM format.") from exc
    return parsed.strftime("%Y-%m")


def validate_positive_amount(value: float | int | str, field_name: str = "Amount") -> float:
    """Parse and ensure a numeric monetary value is strictly positive."""
    try:
        amount = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a valid number.") from exc
    if amount <= 0:
        raise ValueError(f"{field_name} must be greater than zero.")
    return round(amount, 2)


def convert_to_inr(amount: float, currency_code: str = "INR") -> float:
    """Convert an amount in a supported currency to INR."""
    rate = CURRENCY_TO_INR.get(currency_code.strip().upper(), 1.0)
    return round(float(amount) * rate, 2)


def validate_transaction_input(
    tx_type: str,
    category: str,
    description: str,
    amount: float | int | str,
    transaction_date: str | date,
    currency: str = "INR",
    amount_inr: float | int | str | None = None,
    account: str = "Bank Account",
) -> dict[str, Any]:
    """Validate and normalize transaction fields before saving to SQLite."""
    clean_type = str(tx_type).strip().lower()
    if clean_type not in TRANSACTION_TYPES:
        raise ValueError("Transaction type must be 'income' or 'expense'.")

    clean_category = str(category).strip()
    if clean_category not in ALL_CATEGORIES:
        raise ValueError(f"Unsupported category: '{clean_category}'.")

    clean_description = str(description).strip()
    if not clean_description:
        raise ValueError("Description cannot be empty.")

    clean_amount = validate_positive_amount(amount, field_name="Transaction amount")
    clean_date = validate_iso_date(transaction_date)

    clean_currency = str(currency or "INR").strip().upper()
    if clean_currency not in CURRENCY_SYMBOLS:
        raise ValueError(f"Unsupported currency: '{clean_currency}'.")

    if amount_inr is not None:
        clean_amount_inr = validate_positive_amount(amount_inr, field_name="INR amount")
    else:
        clean_amount_inr = convert_to_inr(clean_amount, clean_currency)

    clean_account = str(account or "Bank Account").strip() or "Bank Account"

    return {
        "type": clean_type,
        "category": clean_category,
        "description": clean_description,
        "amount": clean_amount,
        "currency": clean_currency,
        "amount_inr": clean_amount_inr,
        "account": clean_account,
        "transaction_date": clean_date,
    }


def validate_budget_input(
    month: str,
    category: str,
    limit_amount: float | int | str,
    alert_threshold: int = 80,
    allowed_categories: list[str] | None = None,
) -> dict[str, Any]:
    """Validate and normalize monthly budget fields before saving to SQLite."""
    clean_month = validate_month_str(month)
    valid_cats = allowed_categories if allowed_categories is not None else ["Overall", *EXPENSE_CATEGORIES]

    clean_category = str(category).strip()
    if clean_category not in valid_cats:
        raise ValueError(f"Unsupported budget category: '{clean_category}'.")

    clean_limit = validate_positive_amount(limit_amount, field_name="Budget limit")

    try:
        threshold = int(alert_threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("Alert threshold must be a whole number percentage.") from exc
    if not (1 <= threshold <= 100):
        raise ValueError("Alert threshold must be between 1 and 100.")

    return {
        "month": clean_month,
        "category": clean_category,
        "limit_amount": clean_limit,
        "alert_threshold": threshold,
    }


# ---------------------------------------------------------------------------
# Styling & Reusable UI Components
# ---------------------------------------------------------------------------


def load_css(css_path: Path = STYLES_PATH) -> None:
    """Load and inject the custom FinSight AI stylesheet into Streamlit."""
    if not css_path.exists():
        st.warning(f"Stylesheet not found: {css_path}")
        return
    css_content = css_path.read_text(encoding="utf-8")
    st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)


def render_page_header(
    title: str,
    subtitle: str,
    icon_name: str = "grid",
    badge: str | None = None,
    badge_variant: str = "default",
) -> None:
    """Render a consistent, minimal page header with optional status badge."""
    badge_html = ""
    if badge:
        variant_class = ""
        if badge_variant == "green":
            variant_class = " fs-badge--green"
        elif badge_variant == "amber":
            variant_class = " fs-badge--amber"
        badge_html = f'<span class="fs-badge{variant_class}">{escape(badge)}</span>'

    html = (
        '<div class="fs-page-header">'
        '  <div class="fs-page-header-left">'
        f'    <div class="fs-page-icon">{get_icon_svg(icon_name, size=20)}</div>'
        '    <div>'
        f'      <h1 class="fs-page-title">{escape(title)}</h1>'
        f'      <p class="fs-page-subtitle">{escape(subtitle)}</p>'
        '    </div>'
        '  </div>'
        f'  <div>{badge_html}</div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_stat_card(
    label: str,
    value: str,
    meta: str,
    icon_name: str = "wallet",
) -> None:
    """Render a single clean white KPI card with subtle border."""
    html = (
        '<div class="fs-card">'
        f'  <div class="fs-card-label"><span>{escape(label)}</span>{get_icon_svg(icon_name, size=16)}</div>'
        f'  <div class="fs-card-value">{escape(value)}</div>'
        f'  <div class="fs-card-meta">{escape(meta)}</div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_empty_state(
    title: str,
    description: str,
    icon_name: str = "inbox",
    hint: str | None = None,
) -> None:
    """Render a clean dashed empty-state card (used when no data exists yet)."""
    hint_html = f'<span class="fs-empty-hint">{escape(hint)}</span>' if hint else ""
    html = (
        '<div class="fs-empty-state">'
        f'  <div class="fs-empty-icon">{get_icon_svg(icon_name, size=20)}</div>'
        f'  <p class="fs-empty-title">{escape(title)}</p>'
        f'  <p class="fs-empty-desc">{escape(description)}</p>'
        f'  {hint_html}'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_section_title(title: str) -> None:
    """Render a restrained section heading."""
    st.markdown(f'<h2 class="fs-section-title">{escape(title)}</h2>', unsafe_allow_html=True)


def render_info_rows(rows: Iterable[tuple[str, str, str, str]]) -> None:
    """Render a stacked card list of (title, description, badge_text, badge_variant) rows."""
    row_html_parts: list[str] = []
    for title, description, badge_text, badge_variant in rows:
        variant_class = ""
        if badge_variant == "green":
            variant_class = " fs-badge--green"
        elif badge_variant == "amber":
            variant_class = " fs-badge--amber"

        row_html_parts.append(
            '<div class="fs-list-row">'
            '  <div>'
            f'    <div class="fs-list-row-title">{escape(title)}</div>'
            f'    <div class="fs-list-row-desc">{escape(description)}</div>'
            '  </div>'
            f'  <span class="fs-badge{variant_class}">{escape(badge_text)}</span>'
            '</div>'
        )
    st.markdown(f'<div class="fs-list-card">{"".join(row_html_parts)}</div>', unsafe_allow_html=True)
