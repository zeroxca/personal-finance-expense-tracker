"""FinSight AI — Application entry point and navigation shell.

Run locally from the FinSight-AI directory with:
    streamlit run main.py
"""

from __future__ import annotations

import streamlit as st

from database import get_table_counts, init_db
from pages import ai_assistant, analytics, budgets, dashboard, settings, transactions
from utils.helpers import (
    APP_NAME,
    APP_VERSION,
    DB_PATH,
    ICON_PATH,
    LOGO_PATH,
    load_css,
)


def configure_page() -> None:
    """Configure Streamlit page metadata, layout, and custom fintech theme."""
    st.set_page_config(
        page_title=APP_NAME,
        page_icon=str(ICON_PATH) if ICON_PATH.exists() else None,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    load_css()


def render_sidebar_branding() -> None:
    """Render the FinSight AI logo lockup and live SQLite status card."""
    if LOGO_PATH.exists() and ICON_PATH.exists():
        st.logo(str(LOGO_PATH), icon_image=str(ICON_PATH))

    db_ready = DB_PATH.exists()
    if db_ready:
        tx_count = get_table_counts()["transactions"]
        dot_class = "fs-status-dot fs-status-dot--ok"
        db_status = "SQLite connected"
        db_meta = f"{tx_count} transaction{'s' if tx_count != 1 else ''} saved"
    else:
        dot_class = "fs-status-dot"
        db_status = "Database unavailable"
        db_meta = f"FinSight AI v{APP_VERSION}"

    with st.sidebar:
        st.markdown(
            '<div class="fs-sidebar-footer">'
            '  <div class="fs-sidebar-footer-title">'
            f'    <span class="{dot_class}"></span>'
            f'    <span>{db_status}</span>'
            '  </div>'
            f'  <div>{db_meta} · v{APP_VERSION}</div>'
            '</div>',
            unsafe_allow_html=True,
        )


def main() -> None:
    """Initialize SQLite storage, build navigation, and run the active page."""
    configure_page()
    init_db()

    pages = [
        st.Page(
            dashboard.render,
            title="Overview",
            icon=":material/grid_view:",
            url_path="overview",
            default=True,
        ),
        st.Page(
            transactions.render,
            title="Transactions",
            icon=":material/receipt_long:",
            url_path="transactions",
        ),
        st.Page(
            analytics.render,
            title="Analytics",
            icon=":material/bar_chart:",
            url_path="analytics",
        ),
        st.Page(
            budgets.render,
            title="Budgets",
            icon=":material/account_balance_wallet:",
            url_path="budgets",
        ),
        st.Page(
            ai_assistant.render,
            title="AI Assistant",
            icon=":material/auto_awesome:",
            url_path="ai-assistant",
        ),
        st.Page(
            settings.render,
            title="Settings",
            icon=":material/settings:",
            url_path="settings",
        ),
    ]

    active_page = st.navigation(pages, position="sidebar")
    render_sidebar_branding()
    active_page.run()


if __name__ == "__main__":
    main()
