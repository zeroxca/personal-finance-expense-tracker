"""Overview dashboard page.

Clearly distinguishes all-time totals from selected-month statistics. Every
metric, chart, and recent transaction row is computed live from SQLite.
"""

from __future__ import annotations

from datetime import date
from html import escape
from typing import Any

import streamlit as st

from database import (
    get_all_settings,
    get_financial_summary,
    get_transactions,
    init_db,
)
from utils.charts import (
    aggregate_category_spending,
    aggregate_monthly_cashflow,
    build_category_donut_chart,
    build_monthly_expense_bar_chart,
    build_spending_trend_chart,
    get_available_months,
)
from utils.helpers import (
    format_currency,
    render_empty_state,
    render_page_header,
    render_section_title,
    render_stat_card,
)


def _render_recent_transactions_card(
    recent_rows: list[dict[str, Any]],
    currency_code: str,
) -> None:
    """Render a compact, fintech-style list of the latest transactions."""
    if not recent_rows:
        render_empty_state(
            title="No recent transactions",
            description="Your latest income and expense entries will appear here automatically.",
            icon_name="receipt",
        )
        return

    row_parts: list[str] = []
    for row in recent_rows:
        is_income = row["type"] == "income"
        sign = "+" if is_income else "-"
        amt_color = "#16A34A" if is_income else "#1E293B"
        val = row.get("amount_inr")
        amt_num = float(val) if val is not None else float(row["amount"])
        amt_text = f"{sign}{format_currency(amt_num, currency_code)}"
        desc = escape(str(row["description"]))
        cat = escape(str(row["category"]))
        acct = escape(str(row.get("account") or "Bank Account"))
        tx_date = escape(str(row["transaction_date"]))

        row_parts.append(
            '<div class="fs-list-row">'
            '  <div>'
            f'    <div class="fs-list-row-title">{desc}</div>'
            f'    <div class="fs-list-row-desc">{cat} · {acct} · {tx_date}</div>'
            '  </div>'
            f'  <span style="font-weight:600;color:{amt_color};white-space:nowrap;">{amt_text}</span>'
            '</div>'
        )
    st.markdown(f'<div class="fs-list-card">{"".join(row_parts)}</div>', unsafe_allow_html=True)


def _render_dashboard_filters(available_months: list[str]) -> tuple[str, str | None, str | None]:
    """Render Focus Month selector and optional date-range filter."""
    current_month = date.today().strftime("%Y-%m")
    default_month = current_month if current_month in available_months else available_months[0]
    default_idx = available_months.index(default_month)

    with st.container(border=True):
        c1, c2, c3 = st.columns([1.2, 1, 1], vertical_alignment="bottom")
        with c1:
            selected_month = st.selectbox(
                "Selected Month (for Monthly Stats & Category Breakdown)",
                options=available_months,
                index=default_idx,
                key="dashboard_focus_month",
            )
        with c2:
            use_range = st.checkbox("Filter charts by date range", value=False, key="dash_use_range")
        start_str: str | None = None
        end_str: str | None = None
        if use_range:
            d1, d2 = st.columns(2, gap="small")
            with d1:
                start_val = st.date_input("From", value=date(2021, 1, 1), key="dash_from")
            with d2:
                end_val = st.date_input("To", value=date.today(), key="dash_to")
            if start_val > end_val:
                st.error("'From' date cannot be after 'To' date.")
            else:
                start_str = start_val.isoformat()
                end_str = end_val.isoformat()
        with c3:
            st.caption("All-time cards always reflect your full SQLite ledger.")

    return selected_month, start_str, end_str


def render() -> None:
    """Render the live Overview dashboard page."""
    init_db()
    settings = get_all_settings()
    currency_code = settings.get("currency", "INR")
    savings_goal = float(settings.get("monthly_savings_goal", "0") or 0.0)

    all_transactions = get_transactions()
    has_data = len(all_transactions) > 0

    render_page_header(
        title="Overview",
        subtitle="Live snapshot of all-time balances, monthly savings, and spending trends.",
        icon_name="grid",
        badge=f"{len(all_transactions)} record{'s' if len(all_transactions) != 1 else ''}" if has_data else "No records yet",
        badge_variant="green" if has_data else "amber",
    )

    if not has_data:
        c1, c2, c3, c4 = st.columns(4, gap="medium")
        zero = format_currency(0.0, currency_code)
        with c1:
            render_stat_card("Total Income", zero, "No income recorded yet", "arrow_up_right")
        with c2:
            render_stat_card("Total Expenses", zero, "No expenses recorded yet", "arrow_down_right")
        with c3:
            render_stat_card("Available Balance", zero, "Total Income - Total Expenses", "wallet")
        with c4:
            render_stat_card("Savings Rate", "0.0%", "No income recorded yet", "piggy_bank")

        st.write("")
        render_empty_state(
            title="Your dashboard is ready for live data",
            description=(
                "Open Transactions from the sidebar and add your first income or expense. "
                "Every KPI card, chart, and trend line updates automatically from SQLite."
            ),
            icon_name="bar_chart",
            hint="Zero hardcoded sample numbers",
        )
        return

    available_months = get_available_months(all_transactions)
    focus_month, start_str, end_str = _render_dashboard_filters(available_months)

    # Filter chart/recent dataset if user enabled custom date range
    filtered_transactions = (
        get_transactions(start_date=start_str, end_date=end_str)
        if (start_str and end_str)
        else all_transactions
    )

    overall = get_financial_summary()
    monthly = get_financial_summary(month=focus_month)

    # Section 1: All-Time Totals (clearly labeled)
    render_section_title("All-Time Totals")
    a1, a2, a3 = st.columns(3, gap="medium")
    with a1:
        render_stat_card(
            "Total Income (All-Time)",
            format_currency(overall["total_income"], currency_code),
            "Across all recorded months",
            "arrow_up_right",
        )
    with a2:
        render_stat_card(
            "Total Expenses (All-Time)",
            format_currency(overall["total_expenses"], currency_code),
            "Across all recorded months",
            "arrow_down_right",
        )
    with a3:
        render_stat_card(
            "Available Balance",
            format_currency(overall["balance"], currency_code),
            "Total Income - Total Expenses",
            "wallet",
        )

    # Section 2: Selected Month Statistics (clearly separated)
    render_section_title(f"Selected Month ({focus_month})")
    if monthly["total_income"] > 0:
        rate_display = f"{monthly['savings_rate']:.1f}%"
        rate_meta = f"{focus_month} · (Monthly Savings ÷ Income) × 100"
    else:
        rate_display = "N/A"
        rate_meta = f"{focus_month} · No income recorded"

    if savings_goal > 0:
        goal_pct = monthly["balance"] / savings_goal * 100.0
        savings_meta = f"{goal_pct:.0f}% of {format_currency(savings_goal, currency_code)} goal"
    else:
        savings_meta = "Selected Month Income - Expenses"

    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        render_stat_card(
            f"Income ({focus_month})",
            format_currency(monthly["total_income"], currency_code),
            "Selected month inflow",
            "arrow_up_right",
        )
    with m2:
        render_stat_card(
            f"Expenses ({focus_month})",
            format_currency(monthly["total_expenses"], currency_code),
            "Selected month outflow",
            "arrow_down_right",
        )
    with m3:
        render_stat_card(
            "Monthly Savings",
            format_currency(monthly["balance"], currency_code),
            savings_meta,
            "piggy_bank",
        )
    with m4:
        render_stat_card(
            "Savings Rate",
            rate_display,
            rate_meta,
            "trending_up",
        )

    monthly_rows = aggregate_monthly_cashflow(filtered_transactions)
    category_rows = aggregate_category_spending(filtered_transactions, month=focus_month)

    # Row 1: Monthly Expense Overview + Category-wise Spending
    left_col, right_col = st.columns([1.4, 1], gap="medium")
    with left_col:
        render_section_title("Monthly Expense Overview")
        if any(r["expenses"] > 0 for r in monthly_rows):
            with st.container(border=True):
                fig = build_monthly_expense_bar_chart(monthly_rows, currency_code)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            render_empty_state(
                title="No expenses recorded in range",
                description="Monthly expense bars appear once expense records match your filter.",
                icon_name="bar_chart",
            )

    with right_col:
        render_section_title(f"Category-wise Spending ({focus_month})")
        if category_rows:
            with st.container(border=True):
                fig = build_category_donut_chart(category_rows, currency_code)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            render_empty_state(
                title=f"No expenses in {focus_month}",
                description="Select another focus month or record an expense to see category shares.",
                icon_name="pie_chart",
            )

    # Row 2: Monthly Spending Trends + Recent Transactions
    trend_col, recent_col = st.columns([1.25, 1], gap="medium")
    with trend_col:
        render_section_title("Monthly Spending Trends")
        if len(monthly_rows) >= 2 and any(r["expenses"] > 0 for r in monthly_rows):
            with st.container(border=True):
                fig = build_spending_trend_chart(monthly_rows, currency_code)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        elif any(r["expenses"] > 0 for r in monthly_rows):
            render_empty_state(
                title="Need at least 2 months for a trend line",
                description="Once expenses span two or more months, your spending trajectory will plot here.",
                icon_name="trending_up",
                hint="Currently 1 month recorded",
            )
        else:
            render_empty_state(
                title="No expense trend yet",
                description="Add expense entries across months to visualize your spending direction.",
                icon_name="trending_up",
            )

    with recent_col:
        render_section_title("Recent Transactions")
        _render_recent_transactions_card(filtered_transactions[:6], currency_code)
