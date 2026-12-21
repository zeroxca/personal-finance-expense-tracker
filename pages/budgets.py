"""Budget management page.

Allows users to:
- Create, edit, and delete monthly Overall and category-wise spending limits.
- Track live utilization and remaining funds computed from SQLite expenses.
- Receive multi-tier warnings at 75%, 90%, and when exceeded (>100%).
"""

from __future__ import annotations

from datetime import date
from html import escape
from typing import Any

import streamlit as st

from database import (
    delete_budget,
    get_all_settings,
    get_budgets,
    get_transactions,
    init_db,
    upsert_budget,
)
from utils.helpers import (
    EXPENSE_CATEGORIES,
    format_currency,
    render_empty_state,
    render_page_header,
    render_section_title,
    render_stat_card,
)


def evaluate_budget_status(
    budget: dict[str, Any],
    transactions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute spent, remaining, utilization %, and multi-tier alert status.

    Status tiers:
    - ``"exceeded"``: spent > limit_amount (> 100%)
    - ``"critical"``: utilization_pct >= 90% (and <= 100%)
    - ``"warning"``:  utilization_pct >= min(75, alert_threshold) (and < 90%)
    - ``"ok"``:       below warning threshold
    """
    month = str(budget["month"])
    category = str(budget["category"])
    limit_amount = float(budget["limit_amount"])
    threshold = int(budget["alert_threshold"])

    spent = 0.0
    for tx in transactions:
        if tx["type"] != "expense":
            continue
        if not str(tx["transaction_date"]).startswith(f"{month}-"):
            continue
        if category == "Overall" or tx["category"] == category:
            val = tx.get("amount_inr")
            spent += float(val) if val is not None else float(tx["amount"])

    spent = round(spent, 2)
    remaining = round(limit_amount - spent, 2)
    utilization_pct = round((spent / limit_amount * 100.0), 1) if limit_amount > 0 else 0.0

    warn_at = min(75, threshold)
    if spent > limit_amount:
        status = "exceeded"
    elif utilization_pct >= 90.0:
        status = "critical"
    elif utilization_pct >= warn_at:
        status = "warning"
    else:
        status = "ok"

    return {
        "id": int(budget["id"]),
        "month": month,
        "category": category,
        "limit_amount": limit_amount,
        "alert_threshold": threshold,
        "spent": spent,
        "remaining": remaining,
        "utilization_pct": utilization_pct,
        "status": status,
    }


def _render_budget_card(item: dict[str, Any], currency_code: str) -> None:
    """Render one clean budget utilization card with status badge and progress bar."""
    status = item["status"]
    if status == "exceeded":
        badge_class = "fs-badge fs-badge--red"
        badge_label = f"Exceeded ({item['utilization_pct']:.0f}%)"
        fill_class = "fs-progress-fill fs-progress-fill--exceeded"
        rem_text = f"Over by {format_currency(abs(item['remaining']), currency_code)}"
    elif status == "critical":
        badge_class = "fs-badge fs-badge--red"
        badge_label = f"90%+ Used ({item['utilization_pct']:.0f}%)"
        fill_class = "fs-progress-fill fs-progress-fill--exceeded"
        rem_text = f"{format_currency(item['remaining'], currency_code)} remaining"
    elif status == "warning":
        badge_class = "fs-badge fs-badge--amber"
        badge_label = f"75%+ Used ({item['utilization_pct']:.0f}%)"
        fill_class = "fs-progress-fill fs-progress-fill--warning"
        rem_text = f"{format_currency(item['remaining'], currency_code)} remaining"
    else:
        badge_class = "fs-badge fs-badge--green"
        badge_label = "On track"
        fill_class = "fs-progress-fill fs-progress-fill--ok"
        rem_text = f"{format_currency(item['remaining'], currency_code)} remaining"

    bar_width = min(max(item["utilization_pct"], 0.0), 100.0)
    spent_text = format_currency(item["spent"], currency_code)
    limit_text = format_currency(item["limit_amount"], currency_code)
    title = escape(f"{item['category']} Budget")
    meta = escape(f"{item['month']} · Warnings at 75% / 90% / 100%")

    html = (
        '<div class="fs-budget-card">'
        '  <div class="fs-budget-header">'
        f'    <div><span class="fs-budget-title">{title}</span> '
        f'      <span style="font-size:0.78rem;color:#64748B;">{meta}</span></div>'
        f'    <span class="{badge_class}">{escape(badge_label)}</span>'
        '  </div>'
        '  <div class="fs-budget-stats">'
        f'    <span>Spent <strong>{escape(spent_text)}</strong> of {escape(limit_text)} ({item["utilization_pct"]:.1f}%)</span>'
        f'    <span>{escape(rem_text)}</span>'
        '  </div>'
        '  <div class="fs-progress-track">'
        f'    <div class="{fill_class}" style="width:{bar_width:.1f}%;"></div>'
        '  </div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render() -> None:
    """Render the Budget Management page."""
    init_db()
    settings = get_all_settings()
    currency_code = settings.get("currency", "INR")
    default_threshold = int(float(settings.get("budget_warning_threshold", "75") or 75))

    all_budgets = get_budgets()
    all_transactions = get_transactions(tx_type="expense")

    current_month = date.today().strftime("%Y-%m")
    existing_months = sorted({b["month"] for b in all_budgets}, reverse=True)
    month_options = sorted({current_month, *existing_months}, reverse=True)

    render_page_header(
        title="Budgets",
        subtitle="Create, edit, and monitor monthly spending limits with 75%, 90%, and exceeded alerts.",
        icon_name="wallet",
        badge=f"{len(all_budgets)} limit{'s' if len(all_budgets) != 1 else ''}" if all_budgets else "No limits yet",
        badge_variant="green" if all_budgets else "amber",
    )

    flash_msg = st.session_state.pop("budget_flash_msg", None)
    if flash_msg:
        st.success(flash_msg)

    # Create / update budget form
    render_section_title("Create Monthly Budget")
    with st.form("upsert_budget_form", clear_on_submit=False):
        c1, c2, c3, c4 = st.columns([1, 1.2, 1.2, 1], gap="small")
        with c1:
            budget_month = st.text_input(
                "Month (YYYY-MM)",
                value=current_month,
                max_chars=7,
                help="Format: YYYY-MM (e.g., 2022-01).",
            )
        with c2:
            budget_category = st.selectbox(
                "Category",
                options=["Overall", *EXPENSE_CATEGORIES],
                help="'Overall' tracks all expense categories combined for the month.",
            )
        with c3:
            limit_amount = st.number_input(
                f"Monthly Limit ({currency_code})",
                min_value=0.0,
                value=0.0,
                step=500.0,
                format="%.2f",
            )
        with c4:
            threshold = st.slider(
                "Early Alert (%)",
                min_value=50,
                max_value=100,
                value=min(max(default_threshold, 50), 100),
            )

        submitted = st.form_submit_button("Save Budget", type="primary")
        if submitted:
            try:
                upsert_budget(
                    month=budget_month,
                    category=budget_category,
                    limit_amount=limit_amount,
                    alert_threshold=threshold,
                )
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.session_state["budget_flash_msg"] = (
                    f"Saved {budget_category} budget for {budget_month.strip()}."
                )
                st.rerun()

    if not all_budgets:
        st.write("")
        render_empty_state(
            title="No budgets configured yet",
            description=(
                "Use the form above to add an Overall monthly budget or category limits "
                "(e.g., Food, Rent, Shopping). Utilization updates automatically as you log expenses."
            ),
            icon_name="wallet",
            hint="Backed by SQLite `budgets` table",
        )
        return

    # Filter view by month
    render_section_title("Budget Utilization")
    sel_col, _ = st.columns([1, 2.5])
    with sel_col:
        view_month = st.selectbox(
            "View Month",
            options=month_options,
            index=0,
            key="budget_view_month",
        )

    month_budgets = [b for b in all_budgets if b["month"] == view_month]
    if not month_budgets:
        render_empty_state(
            title=f"No budgets set for {view_month}",
            description="Create a limit for this month using the form above, or switch to another month.",
            icon_name="wallet",
        )
        return

    evaluated = [evaluate_budget_status(b, all_transactions) for b in month_budgets]
    warning_count = sum(1 for e in evaluated if e["status"] == "warning")
    critical_count = sum(1 for e in evaluated if e["status"] == "critical")
    exceeded_count = sum(1 for e in evaluated if e["status"] == "exceeded")

    overall_item = next((e for e in evaluated if e["category"] == "Overall"), None)
    if overall_item is not None:
        headline_label = "Total Monthly Budget (Overall)"
        headline_limit = overall_item["limit_amount"]
        headline_spent = overall_item["spent"]
        headline_remaining = overall_item["remaining"]
    else:
        headline_label = "Total Monthly Budget"
        headline_limit = sum(e["limit_amount"] for e in evaluated)
        headline_spent = sum(e["spent"] for e in evaluated)
        headline_remaining = headline_limit - headline_spent

    overall_util = (headline_spent / headline_limit * 100.0) if headline_limit > 0 else 0.0

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_stat_card(headline_label, format_currency(headline_limit, currency_code), view_month, "wallet")
    with k2:
        render_stat_card("Amount Spent", format_currency(headline_spent, currency_code), f"{overall_util:.1f}% utilized", "arrow_down_right")
    with k3:
        render_stat_card("Remaining Budget", format_currency(headline_remaining, currency_code), "Limit minus spent", "piggy_bank")
    with k4:
        alert_summary = f"{exceeded_count} exceeded · {critical_count} at 90%+ · {warning_count} at 75%+"
        render_stat_card("Active Alerts", str(exceeded_count + critical_count + warning_count), alert_summary, "shield")

    if exceeded_count > 0:
        exceeded_names = ", ".join(e["category"] for e in evaluated if e["status"] == "exceeded")
        st.error(f"Budget exceeded (>100%): {exceeded_names}")
    if critical_count > 0:
        critical_names = ", ".join(e["category"] for e in evaluated if e["status"] == "critical")
        st.warning(f"High utilization (90%+ used): {critical_names}")
    if warning_count > 0:
        warning_names = ", ".join(e["category"] for e in evaluated if e["status"] == "warning")
        st.warning(f"Approaching budget limit (75%+ used): {warning_names}")

    st.write("")
    for item in evaluated:
        _render_budget_card(item, currency_code)

    # Edit or Delete Budget
    render_section_title("Edit or Delete Budget")
    with st.container(border=True):
        by_id = {e["id"]: e for e in evaluated}
        selected_id = st.selectbox(
            "Select a budget",
            options=list(by_id.keys()),
            format_func=lambda bid: (
                f"{by_id[bid]['month']} · {by_id[bid]['category']} "
                f"({format_currency(by_id[bid]['limit_amount'], currency_code)})"
            ),
            key="manage_budget_select",
        )
        selected_budget = by_id[selected_id]

        with st.form(f"edit_budget_form_{selected_id}"):
            e1, e2 = st.columns(2, gap="small")
            with e1:
                new_limit = st.number_input(
                    f"Updated Limit ({currency_code})",
                    min_value=0.0,
                    value=float(selected_budget["limit_amount"]),
                    step=500.0,
                    format="%.2f",
                )
            with e2:
                new_threshold = st.slider(
                    "Early Alert (%)",
                    min_value=50,
                    max_value=100,
                    value=int(selected_budget["alert_threshold"]),
                )
            if st.form_submit_button("Update Budget", type="primary"):
                try:
                    upsert_budget(
                        month=selected_budget["month"],
                        category=selected_budget["category"],
                        limit_amount=new_limit,
                        alert_threshold=new_threshold,
                    )
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    st.session_state["budget_flash_msg"] = (
                        f"Updated {selected_budget['category']} budget for {selected_budget['month']}."
                    )
                    st.rerun()

        st.divider()
        d1, d2 = st.columns([2, 1], vertical_alignment="center")
        with d1:
            confirm = st.checkbox(
                f"Confirm deleting {selected_budget['category']} budget for {selected_budget['month']}",
                key=f"confirm_del_budget_{selected_id}",
            )
        with d2:
            if st.button("Delete Budget", disabled=not confirm, use_container_width=True):
                if delete_budget(selected_id):
                    st.session_state["budget_flash_msg"] = "Budget deleted."
                    st.rerun()
                st.error("Budget could not be deleted.")
