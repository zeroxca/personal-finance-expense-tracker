"""Settings page.

Persists user preferences (display currency, budget warning threshold, monthly
savings goal) inside SQLite and displays live environment & storage diagnostics.
"""

from __future__ import annotations

import importlib.util
import os
import sys

import streamlit as st

from database import get_all_settings, get_table_counts, init_db, set_setting
from utils.helpers import (
    APP_VERSION,
    CURRENCY_SYMBOLS,
    DB_PATH,
    MODELS_DIR,
    render_info_rows,
    render_page_header,
    render_section_title,
)


def _package_status(module_name: str) -> tuple[str, str]:
    installed = importlib.util.find_spec(module_name) is not None
    return ("Installed", "green") if installed else ("Not installed", "amber")


def render() -> None:
    """Render the Settings page with live persistence and diagnostics."""
    init_db()
    current_settings = get_all_settings()
    counts = get_table_counts()

    render_page_header(
        title="Settings",
        subtitle="Manage preferences stored in SQLite and inspect local system status.",
        icon_name="settings",
        badge=f"v{APP_VERSION}",
    )

    render_section_title("User Preferences (Saved in SQLite)")
    currency_keys = list(CURRENCY_SYMBOLS.keys())
    saved_currency = current_settings.get("currency", "INR")
    currency_index = currency_keys.index(saved_currency) if saved_currency in currency_keys else 0
    saved_threshold = int(float(current_settings.get("budget_warning_threshold", "80")))
    saved_goal = float(current_settings.get("monthly_savings_goal", "0"))

    with st.form("settings_form", clear_on_submit=False):
        col1, col2, col3 = st.columns(3, gap="medium")
        with col1:
            selected_currency = st.selectbox(
                "Display Currency",
                options=currency_keys,
                index=currency_index,
                format_func=lambda code: f"{code} ({CURRENCY_SYMBOLS[code]})",
            )
        with col2:
            warning_threshold = st.slider(
                "Budget Warning Threshold (%)",
                min_value=50,
                max_value=100,
                value=min(max(saved_threshold, 50), 100),
                help="Triggers amber alerts when category spending reaches this percentage.",
            )
        with col3:
            savings_goal = st.number_input(
                "Monthly Savings Goal",
                min_value=0.0,
                value=max(saved_goal, 0.0),
                step=500.0,
                format="%.2f",
                help="Target amount you aim to save each month (0 disables the target).",
            )

        submitted = st.form_submit_button("Save Preferences", type="primary")
        if submitted:
            set_setting("currency", selected_currency)
            set_setting("budget_warning_threshold", str(warning_threshold))
            set_setting("monthly_savings_goal", f"{savings_goal:.2f}")
            st.success("Preferences saved to SQLite.")
            st.rerun()

    render_section_title("System & Database Status (Live)")
    db_exists = DB_PATH.exists()
    db_size_kb = (DB_PATH.stat().st_size / 1024.0) if db_exists else 0.0
    model_files = list(MODELS_DIR.glob("*.joblib")) + list(MODELS_DIR.glob("*.pkl"))
    gemini_key_set = bool(os.getenv("GEMINI_API_KEY"))

    render_info_rows(
        [
            ("Python Runtime", f"Python {sys.version.split()[0]}", "Ready", "green"),
            (
                "SQLite Database",
                f"{DB_PATH} ({db_size_kb:.1f} KB)",
                "Connected" if db_exists else "Missing",
                "green" if db_exists else "amber",
            ),
            (
                "Stored Records",
                (
                    f"{counts['transactions']} transactions · "
                    f"{counts['budgets']} budgets · "
                    f"{counts['category_feedback']} ML feedback items"
                ),
                "Live counts",
                "green",
            ),
            (
                "Trained ML Models",
                f"Folder: {MODELS_DIR.name}/",
                f"{len(model_files)} saved" if model_files else "None trained yet (Phase 7)",
                "green" if model_files else "default",
            ),
            (
                "Gemini API Key",
                "Read from GEMINI_API_KEY environment variable (value never displayed).",
                "Configured" if gemini_key_set else "Not set (Phase 8)",
                "green" if gemini_key_set else "amber",
            ),
        ]
    )

    render_section_title("Core Library Checks")
    packages = [
        ("Streamlit", "streamlit", "Web interface & sidebar navigation"),
        ("Pandas", "pandas", "Tabular transaction analysis"),
        ("NumPy", "numpy", "Numerical computations"),
        ("Scikit-learn", "sklearn", "Categorization, anomalies & forecasting"),
        ("Plotly", "plotly", "Interactive financial charts"),
        ("Joblib", "joblib", "Saving & loading trained ML models"),
    ]
    rows = []
    for label, mod, desc in packages:
        status_text, variant = _package_status(mod)
        rows.append((label, desc, status_text, variant))
    render_info_rows(rows)
