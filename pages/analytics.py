"""Analytics page.

Interactive Plotly visualizations computed live from SQLite transaction data:
- Filters by Year, Month, and Category
- Monthly Income vs. Expenses & Savings Trends
- Weekly Spending Patterns (Mon–Sun)
- Category-wise Expenditure & Highest Spending Categories
- Average Transaction Value & Monthly Summary Table
- Machine Learning Insights (Linear Regression Forecast & Isolation Forest)
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database import get_all_settings, get_transactions, init_db
from ml_models.anomaly_detector import detect_unusual_expenses
from ml_models.expense_predictor import predict_next_month_expense
from utils.charts import (
    aggregate_category_spending,
    aggregate_monthly_cashflow,
    aggregate_weekly_spending,
    build_category_donut_chart,
    build_expense_forecast_chart,
    build_income_vs_expense_chart,
    build_monthly_expense_bar_chart,
    build_savings_trend_chart,
    build_spending_trend_chart,
    build_top_categories_bar_chart,
    build_weekly_spending_chart,
)
from utils.helpers import (
    CURRENCY_SYMBOLS,
    format_currency,
    render_empty_state,
    render_info_rows,
    render_page_header,
    render_section_title,
    render_stat_card,
)


def _compute_mom_expense_change(monthly_rows: list[dict]) -> tuple[str, str]:
    """Return formatted (delta_value, meta_text) for the latest two months."""
    if len(monthly_rows) < 2:
        return ("—", "Requires 2+ months of data")

    prev = float(monthly_rows[-2]["expenses"])
    curr = float(monthly_rows[-1]["expenses"])
    diff = curr - prev
    if prev == 0:
        return (f"{diff:+,.2f}", f"{monthly_rows[-1]['month']} vs {monthly_rows[-2]['month']}")

    pct = (diff / prev) * 100.0
    sign = "+" if pct > 0 else ""
    return (f"{sign}{pct:.1f}%", f"{monthly_rows[-1]['month']} vs {monthly_rows[-2]['month']}")


def _effective_inr(row: dict) -> float:
    val = row.get("amount_inr")
    return float(val) if val is not None else float(row["amount"])


def render() -> None:
    """Render the Analytics page with live Plotly charts and filters."""
    init_db()
    settings = get_all_settings()
    currency_code = settings.get("currency", "INR")
    symbol = CURRENCY_SYMBOLS.get(currency_code, "₹")

    all_transactions = get_transactions()
    render_page_header(
        title="Analytics",
        subtitle="Explore cashflow, weekly patterns, savings trends, and ML insights.",
        icon_name="bar_chart",
        badge=f"{len(all_transactions)} record{'s' if len(all_transactions) != 1 else ''}" if all_transactions else "No data yet",
        badge_variant="green" if all_transactions else "amber",
    )

    if not all_transactions:
        render_empty_state(
            title="No transaction data to analyze yet",
            description=(
                "Record income and expense transactions in the Transactions page. "
                "Every chart here recomputes automatically from SQLite."
            ),
            icon_name="bar_chart",
            hint="Zero hardcoded sample charts",
        )
        return

    # Year, Month, and Category filters
    available_years = sorted({str(r["transaction_date"])[:4] for r in all_transactions}, reverse=True)
    available_categories = sorted({str(r["category"]) for r in all_transactions})

    with st.container(border=True):
        f1, f2, f3 = st.columns(3, gap="small")
        with f1:
            selected_year = st.selectbox(
                "Year",
                options=["All Years", *available_years],
                key="analytics_year",
            )
        with f2:
            year_scoped = (
                all_transactions
                if selected_year == "All Years"
                else [r for r in all_transactions if str(r["transaction_date"]).startswith(f"{selected_year}-")]
            )
            month_options = sorted({str(r["transaction_date"])[:7] for r in year_scoped}, reverse=True)
            selected_month = st.selectbox(
                "Month",
                options=["All Months", *month_options],
                key="analytics_month",
            )
        with f3:
            selected_category = st.selectbox(
                "Category",
                options=["All Categories", *available_categories],
                key="analytics_category",
            )

    transactions = year_scoped
    if selected_month != "All Months":
        transactions = [r for r in transactions if str(r["transaction_date"]).startswith(f"{selected_month}-")]
    if selected_category != "All Categories":
        transactions = [r for r in transactions if r["category"] == selected_category]

    if not transactions:
        st.write("")
        render_empty_state(
            title="No transactions match the selected filters",
            description="Try widening the Year, Month, or Category filter above.",
            icon_name="inbox",
        )
        return

    monthly_rows = aggregate_monthly_cashflow(transactions)
    category_rows = aggregate_category_spending(transactions)
    weekly_rows = aggregate_weekly_spending(transactions)
    has_expenses = any(r["expenses"] > 0 for r in monthly_rows)

    expense_only = [r for r in transactions if r["type"] == "expense"]
    avg_tx_value = (
        sum(_effective_inr(r) for r in expense_only) / len(expense_only)
        if expense_only
        else 0.0
    )
    avg_monthly_expense = (
        sum(r["expenses"] for r in monthly_rows) / len(monthly_rows)
        if monthly_rows
        else 0.0
    )
    mom_val, mom_meta = _compute_mom_expense_change(monthly_rows)
    top_cat_name = category_rows[0]["category"] if category_rows else "—"
    top_cat_meta = (
        f"{format_currency(category_rows[0]['amount'], currency_code)} ({category_rows[0]['share_pct']:.1f}%)"
        if category_rows
        else "No expenses in selection"
    )
    total_income = sum(r["income"] for r in monthly_rows)
    total_expenses = sum(r["expenses"] for r in monthly_rows)
    overall_savings_rate = ((total_income - total_expenses) / total_income * 100.0) if total_income > 0 else 0.0

    k1, k2, k3, k4, k5 = st.columns(5, gap="small")
    with k1:
        render_stat_card(
            "Avg. Monthly Expense",
            format_currency(avg_monthly_expense, currency_code),
            f"Across {len(monthly_rows)} month{'s' if len(monthly_rows) != 1 else ''}",
            "bar_chart",
        )
    with k2:
        render_stat_card(
            "Avg. Transaction",
            format_currency(avg_tx_value, currency_code),
            f"Across {len(expense_only)} expense(s)",
            "receipt",
        )
    with k3:
        render_stat_card("MoM Expense Change", mom_val, mom_meta, "trending_up")
    with k4:
        render_stat_card("Top Category", top_cat_name, top_cat_meta, "pie_chart")
    with k5:
        render_stat_card(
            "Savings Rate",
            f"{overall_savings_rate:.1f}%" if total_income > 0 else "N/A",
            "Net savings ÷ income",
            "piggy_bank",
        )

    # Row 1: Income vs Expenses + Monthly Expense Comparison
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        render_section_title("Income vs. Expenses")
        with st.container(border=True):
            fig = build_income_vs_expense_chart(monthly_rows, currency_code)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with c2:
        render_section_title("Monthly Expense Comparison")
        if has_expenses:
            with st.container(border=True):
                fig = build_monthly_expense_bar_chart(monthly_rows, currency_code)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            render_empty_state(
                title="No expenses in selection",
                description="Add expense transactions or adjust filters to compare monthly spending.",
                icon_name="bar_chart",
            )

    # Row 2: Category Breakdown + Highest Spending Categories
    c3, c4 = st.columns(2, gap="medium")
    with c3:
        render_section_title("Category-wise Expenditure")
        if category_rows:
            with st.container(border=True):
                fig = build_category_donut_chart(category_rows, currency_code)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            render_empty_state(
                title="No expenses in selection",
                description="Select a different filter or record an expense to view category shares.",
                icon_name="pie_chart",
            )

    with c4:
        render_section_title("Highest Spending Categories")
        if category_rows:
            with st.container(border=True):
                fig = build_top_categories_bar_chart(category_rows, currency_code)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            render_empty_state(
                title="No categories to rank",
                description="Expense categories appear ranked from highest to lowest once recorded.",
                icon_name="bar_chart",
            )

    # Row 3: Weekly Spending Patterns + Savings Trends
    w_col, s_col = st.columns(2, gap="medium")
    with w_col:
        render_section_title("Weekly Spending Patterns (Mon–Sun)")
        if has_expenses:
            with st.container(border=True):
                fig = build_weekly_spending_chart(weekly_rows, currency_code)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            render_empty_state(
                title="No weekly pattern yet",
                description="Expense distribution across weekdays appears once expenses are logged.",
                icon_name="bar_chart",
            )

    with s_col:
        render_section_title("Monthly Savings Trends")
        if monthly_rows:
            with st.container(border=True):
                fig = build_savings_trend_chart(monthly_rows, currency_code)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            render_empty_state(
                title="No savings trend yet",
                description="Monthly net savings (income minus expenses) will plot here.",
                icon_name="trending_up",
            )

    # Row 4: Spending Trend Line
    render_section_title("Monthly Spending Trends")
    if len(monthly_rows) >= 2 and has_expenses:
        with st.container(border=True):
            fig = build_spending_trend_chart(monthly_rows, currency_code)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    else:
        render_empty_state(
            title="Trend line needs at least 2 months of expenses",
            description="Select All Months across multiple months to view the spending curve.",
            icon_name="trending_up",
            hint=f"Currently {len(monthly_rows)} month{'s' if len(monthly_rows) != 1 else ''} in view",
        )

    # Monthly cashflow breakdown table
    render_section_title("Monthly Summary Table")
    table_rows = []
    for r in reversed(monthly_rows):
        rate = (r["net"] / r["income"] * 100.0) if r["income"] > 0 else 0.0
        table_rows.append(
            {
                "Month": r["month"],
                "Income": r["income"],
                "Expenses": r["expenses"],
                "Net Savings": r["net"],
                "Savings Rate (%)": round(rate, 1),
            }
        )
    st.dataframe(
        pd.DataFrame(table_rows),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Month": st.column_config.TextColumn("Month"),
            "Income": st.column_config.NumberColumn(f"Income ({currency_code})", format=f"{symbol}%.2f"),
            "Expenses": st.column_config.NumberColumn(f"Expenses ({currency_code})", format=f"{symbol}%.2f"),
            "Net Savings": st.column_config.NumberColumn(f"Net Savings ({currency_code})", format=f"{symbol}%.2f"),
            "Savings Rate (%)": st.column_config.NumberColumn("Savings Rate", format="%.1f%%"),
        },
    )

    # Machine Learning Insights (uses full history when filtered down to a single month)
    ml_source = all_transactions if len(monthly_rows) < 3 else transactions
    render_section_title("Machine Learning Insights")
    tab_forecast, tab_anomaly = st.tabs([
        "Expense Forecast (Linear Regression)",
        "Unusual Expense Review (Isolation Forest)",
    ])

    with tab_forecast:
        forecast = predict_next_month_expense(ml_source)
        if not forecast["available"]:
            render_empty_state(
                title="Not enough historical data for a forecast yet",
                description=forecast["reason"],
                icon_name="trending_up",
                hint=f"{forecast['months_available']} / 3 months recorded",
            )
        else:
            slope = float(forecast["slope_per_month"])
            direction = "increasing" if slope > 0 else ("decreasing" if slope < 0 else "flat")
            f1, f2, f3 = st.columns(3, gap="medium")
            with f1:
                render_stat_card(
                    f"Estimated {forecast['next_month']}",
                    format_currency(forecast["predicted_expense"], currency_code),
                    f"Trained on {forecast['months_available']} months",
                    "trending_up",
                )
            with f2:
                render_stat_card(
                    "Monthly Trend Slope",
                    f"{'+' if slope > 0 else ''}{format_currency(slope, currency_code)}/mo",
                    f"Spending is {direction}",
                    "bar_chart",
                )
            with f3:
                r2 = float(forecast["r2_score"])
                fit_note = "Strong linear fit" if r2 >= 0.7 else ("Moderate fit" if r2 >= 0.4 else "High variance / noisy")
                render_stat_card("Model Fit (R²)", f"{r2:.2f}", fit_note, "shield")

            st.write("")
            with st.container(border=True):
                fig = build_expense_forecast_chart(
                    historical=forecast["historical"],
                    next_month=forecast["next_month"],
                    predicted_expense=forecast["predicted_expense"],
                    currency_code=currency_code,
                )
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.caption(
                "Note: Linear Regression estimates a baseline trend from past monthly totals. "
                "Actual spending can vary due to one-off bills, exams, or travel."
            )

    with tab_anomaly:
        anomaly_result = detect_unusual_expenses(all_transactions)
        if not anomaly_result["available"]:
            render_empty_state(
                title="Unusual-expense detector needs more history",
                description=anomaly_result["reason"],
                icon_name="shield",
                hint=f"{anomaly_result['checked_count']} / 15 expense records",
            )
        elif not anomaly_result["flagged"]:
            st.success(
                f"Reviewed {anomaly_result['checked_count']} expense transactions. "
                "No transactions differed strongly from your historical pattern."
            )
        else:
            st.warning(
                f"Flagged {len(anomaly_result['flagged'])} of {anomaly_result['checked_count']} "
                "expenses for review. These differ from your usual spending pattern — "
                "they are **not** automatically labeled as fraudulent."
            )
            review_rows = [
                (
                    f"#{item['id']} · {item['description']} ({format_currency(item['amount'], currency_code)})",
                    f"{item['transaction_date']} · {item['category']} — {item['review_note']}",
                    "Review",
                    "amber",
                )
                for item in anomaly_result["flagged"]
            ]
            render_info_rows(review_rows)
