"""Reusable data aggregation helpers and Plotly chart builders for FinSight AI.

Separating pure-Python aggregation functions from Plotly figure builders keeps
the financial math easy to understand and unit-test independently of the UI.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any

import plotly.graph_objects as go

from utils.helpers import CURRENCY_SYMBOLS

# Cohesive, restrained fintech palette (matches assets/styles.css)
NAVY = "#1E293B"
NAVY_SOFT = "#334155"
GREEN = "#16A34A"
GREEN_SOFT = "#4ADE80"
MUTED = "#64748B"
GRID_COLOR = "#E2E8F0"
SURFACE = "#FFFFFF"
CATEGORY_PALETTE = [
    "#1E293B",
    "#16A34A",
    "#334155",
    "#0F766E",
    "#475569",
    "#15803D",
    "#64748B",
    "#22C55E",
    "#94A3B8",
]
FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"


# ---------------------------------------------------------------------------
# Pure-Python Aggregation Helpers (Used by Dashboard, Analytics & Tests)
# ---------------------------------------------------------------------------


def get_available_months(transactions: list[dict[str, Any]]) -> list[str]:
    """Return distinct YYYY-MM months present in transactions, newest first."""
    months = {
        str(row["transaction_date"])[:7]
        for row in transactions
        if len(str(row.get("transaction_date", ""))) >= 7
    }
    return sorted(months, reverse=True)


def _effective_inr_amount(row: dict[str, Any]) -> float:
    """Return normalized INR amount when present, falling back to amount."""
    val = row.get("amount_inr")
    return float(val) if val is not None else float(row["amount"])


def aggregate_monthly_cashflow(transactions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group transactions by YYYY-MM into sorted monthly income/expense/net rows."""
    buckets: dict[str, dict[str, float]] = defaultdict(
        lambda: {"income": 0.0, "expenses": 0.0}
    )
    for row in transactions:
        tx_date = str(row.get("transaction_date", ""))
        if len(tx_date) < 7:
            continue
        month = tx_date[:7]
        amount = _effective_inr_amount(row)
        if row["type"] == "income":
            buckets[month]["income"] += amount
        elif row["type"] == "expense":
            buckets[month]["expenses"] += amount

    result: list[dict[str, Any]] = []
    for month in sorted(buckets.keys()):
        income = round(buckets[month]["income"], 2)
        expenses = round(buckets[month]["expenses"], 2)
        result.append(
            {
                "month": month,
                "income": income,
                "expenses": expenses,
                "net": round(income - expenses, 2),
            }
        )
    return result


def aggregate_category_spending(
    transactions: list[dict[str, Any]],
    month: str | None = None,
) -> list[dict[str, Any]]:
    """Aggregate expense amounts by category, sorted highest spend first."""
    totals: dict[str, float] = defaultdict(float)
    for row in transactions:
        if row["type"] != "expense":
            continue
        if month is not None and not str(row["transaction_date"]).startswith(f"{month}-"):
            continue
        totals[str(row["category"])] += _effective_inr_amount(row)

    grand_total = sum(totals.values())
    result: list[dict[str, Any]] = []
    for category, amount in sorted(totals.items(), key=lambda item: (-item[1], item[0])):
        share_pct = (amount / grand_total * 100.0) if grand_total > 0 else 0.0
        result.append(
            {
                "category": category,
                "amount": round(amount, 2),
                "share_pct": round(share_pct, 1),
            }
        )
    return result


_WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def aggregate_weekly_spending(
    transactions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate expense totals and transaction counts by day of week (Mon–Sun)."""
    totals: dict[int, float] = defaultdict(float)
    counts: dict[int, int] = defaultdict(int)
    for row in transactions:
        if row.get("type") != "expense":
            continue
        try:
            dt = datetime.strptime(str(row["transaction_date"])[:10], "%Y-%m-%d")
        except ValueError:
            continue
        wd = dt.weekday()
        totals[wd] += _effective_inr_amount(row)
        counts[wd] += 1

    return [
        {
            "day": _WEEKDAYS[i],
            "amount": round(totals[i], 2),
            "count": counts[i],
        }
        for i in range(7)
    ]


# ---------------------------------------------------------------------------
# Plotly Layout Helper
# ---------------------------------------------------------------------------


def _apply_base_layout(fig: go.Figure, height: int = 300) -> go.Figure:
    """Apply consistent FinSight AI typography, margins, and subtle gridlines."""
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=20, b=16),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT_FAMILY, color=NAVY, size=12),
        hoverlabel=dict(
            bgcolor=NAVY,
            bordercolor=NAVY,
            font=dict(family=FONT_FAMILY, color="#FFFFFF", size=12),
        ),
        xaxis=dict(
            showgrid=False,
            linecolor=GRID_COLOR,
            tickfont=dict(color=MUTED, size=11),
            type="category",
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor=GRID_COLOR,
            gridwidth=1,
            zeroline=True,
            zerolinecolor=GRID_COLOR,
            tickfont=dict(color=MUTED, size=11),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=11, color=MUTED),
        ),
    )
    return fig


def _currency_symbol(currency_code: str) -> str:
    return CURRENCY_SYMBOLS.get(currency_code, "₹")


# ---------------------------------------------------------------------------
# Reusable Chart Builders
# ---------------------------------------------------------------------------


def build_monthly_expense_bar_chart(
    monthly_rows: list[dict[str, Any]],
    currency_code: str = "INR",
) -> go.Figure:
    """Vertical bar chart showing total expenses per month."""
    symbol = _currency_symbol(currency_code)
    months = [r["month"] for r in monthly_rows]
    expenses = [r["expenses"] for r in monthly_rows]

    fig = go.Figure(
        data=[
            go.Bar(
                x=months,
                y=expenses,
                name="Expenses",
                marker=dict(color=NAVY, cornerradius=6),
                hovertemplate=f"<b>%{{x}}</b><br>Expenses: {symbol}%{{y:,.2f}}<extra></extra>",
            )
        ]
    )
    _apply_base_layout(fig, height=300)
    fig.update_yaxes(tickprefix=symbol)
    fig.update_layout(showlegend=False)
    return fig


def build_income_vs_expense_chart(
    monthly_rows: list[dict[str, Any]],
    currency_code: str = "INR",
) -> go.Figure:
    """Grouped bar chart comparing monthly income (green) vs. expenses (navy)."""
    symbol = _currency_symbol(currency_code)
    months = [r["month"] for r in monthly_rows]

    fig = go.Figure(
        data=[
            go.Bar(
                x=months,
                y=[r["income"] for r in monthly_rows],
                name="Income",
                marker=dict(color=GREEN, cornerradius=5),
                hovertemplate=f"<b>%{{x}}</b><br>Income: {symbol}%{{y:,.2f}}<extra></extra>",
            ),
            go.Bar(
                x=months,
                y=[r["expenses"] for r in monthly_rows],
                name="Expenses",
                marker=dict(color=NAVY, cornerradius=5),
                hovertemplate=f"<b>%{{x}}</b><br>Expenses: {symbol}%{{y:,.2f}}<extra></extra>",
            ),
        ]
    )
    _apply_base_layout(fig, height=310)
    fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.08)
    fig.update_yaxes(tickprefix=symbol)
    return fig


def build_category_donut_chart(
    category_rows: list[dict[str, Any]],
    currency_code: str = "INR",
) -> go.Figure:
    """Clean donut chart showing share of expenses by category."""
    symbol = _currency_symbol(currency_code)
    labels = [r["category"] for r in category_rows]
    values = [r["amount"] for r in category_rows]
    total_spent = sum(values)
    colors = [CATEGORY_PALETTE[i % len(CATEGORY_PALETTE)] for i in range(len(labels))]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.62,
                marker=dict(colors=colors, line=dict(color=SURFACE, width=2)),
                textinfo="percent",
                textfont=dict(size=11, color="#FFFFFF"),
                hovertemplate=(
                    f"<b>%{{label}}</b><br>"
                    f"Spent: {symbol}%{{value:,.2f}} (%{{percent}})<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        height=300,
        margin=dict(l=12, r=12, t=12, b=16),
        paper_bgcolor=SURFACE,
        font=dict(family=FONT_FAMILY, color=NAVY, size=12),
        hoverlabel=dict(
            bgcolor=NAVY,
            bordercolor=NAVY,
            font=dict(family=FONT_FAMILY, color="#FFFFFF", size=12),
        ),
        legend=dict(
            orientation="v",
            yanchor="middle",
            y=0.5,
            xanchor="left",
            x=1.02,
            font=dict(size=11, color=MUTED),
        ),
        annotations=[
            dict(
                text=f"<b>{symbol}{total_spent:,.0f}</b><br><span style='font-size:11px;color:{MUTED}'>Total</span>",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=14, color=NAVY, family=FONT_FAMILY),
            )
        ],
    )
    return fig


def build_spending_trend_chart(
    monthly_rows: list[dict[str, Any]],
    currency_code: str = "INR",
) -> go.Figure:
    """Line + subtle area chart showing monthly expense trend over time."""
    symbol = _currency_symbol(currency_code)
    months = [r["month"] for r in monthly_rows]
    expenses = [r["expenses"] for r in monthly_rows]

    fig = go.Figure(
        data=[
            go.Scatter(
                x=months,
                y=expenses,
                mode="lines+markers",
                name="Expenses",
                line=dict(color=GREEN, width=2.5, shape="spline", smoothing=0.6),
                marker=dict(size=7, color=SURFACE, line=dict(color=GREEN, width=2)),
                fill="tozeroy",
                fillcolor="rgba(22, 163, 74, 0.08)",
                hovertemplate=f"<b>%{{x}}</b><br>Expenses: {symbol}%{{y:,.2f}}<extra></extra>",
            )
        ]
    )
    _apply_base_layout(fig, height=290)
    fig.update_yaxes(tickprefix=symbol)
    fig.update_layout(showlegend=False)
    return fig


def build_top_categories_bar_chart(
    category_rows: list[dict[str, Any]],
    currency_code: str = "INR",
    top_n: int = 8,
) -> go.Figure:
    """Horizontal bar chart ranking highest spending categories."""
    symbol = _currency_symbol(currency_code)
    sliced = list(reversed(category_rows[:top_n]))

    fig = go.Figure(
        data=[
            go.Bar(
                x=[r["amount"] for r in sliced],
                y=[r["category"] for r in sliced],
                orientation="h",
                marker=dict(color=NAVY, cornerradius=5),
                text=[f"{r['share_pct']:.1f}%" for r in sliced],
                textposition="outside",
                textfont=dict(size=11, color=MUTED),
                hovertemplate=f"<b>%{{y}}</b><br>Spent: {symbol}%{{x:,.2f}}<extra></extra>",
            )
        ]
    )
    _apply_base_layout(fig, height=300)
    fig.update_xaxes(showgrid=True, gridcolor=GRID_COLOR, tickprefix=symbol, type="linear")
    fig.update_yaxes(showgrid=False, type="category")
    fig.update_layout(showlegend=False, margin=dict(l=12, r=42, t=16, b=16))
    return fig


def build_expense_forecast_chart(
    historical: list[dict[str, Any]],
    next_month: str,
    predicted_expense: float,
    currency_code: str = "INR",
) -> go.Figure:
    """Plot actual monthly expenses alongside regression trend and next-month forecast."""
    symbol = _currency_symbol(currency_code)
    hist_months = [r["month"] for r in historical]
    hist_actual = [r["actual"] for r in historical]
    hist_fitted = [r["fitted"] for r in historical]

    trend_months = [*hist_months, next_month]
    trend_values = [*hist_fitted, predicted_expense]

    fig = go.Figure(
        data=[
            go.Scatter(
                x=hist_months,
                y=hist_actual,
                mode="lines+markers",
                name="Actual Expenses",
                line=dict(color=NAVY, width=2.5),
                marker=dict(size=7, color=NAVY),
                hovertemplate=f"<b>%{{x}}</b><br>Actual: {symbol}%{{y:,.2f}}<extra></extra>",
            ),
            go.Scatter(
                x=trend_months,
                y=trend_values,
                mode="lines",
                name="Linear Trend",
                line=dict(color=GREEN, width=2, dash="dash"),
                hovertemplate=f"<b>%{{x}}</b><br>Trend: {symbol}%{{y:,.2f}}<extra></extra>",
            ),
            go.Scatter(
                x=[next_month],
                y=[predicted_expense],
                mode="markers",
                name="Next Month Forecast",
                marker=dict(size=11, color=GREEN, symbol="diamond", line=dict(color=SURFACE, width=2)),
                hovertemplate=f"<b>%{{x}} (Forecast)</b><br>Estimated: {symbol}%{{y:,.2f}}<extra></extra>",
            ),
        ]
    )
    _apply_base_layout(fig, height=310)
    fig.update_yaxes(tickprefix=symbol)
    return fig


def build_weekly_spending_chart(
    weekly_rows: list[dict[str, Any]],
    currency_code: str = "INR",
) -> go.Figure:
    """Bar chart showing expense distribution across days of the week (Mon–Sun)."""
    symbol = _currency_symbol(currency_code)
    fig = go.Figure(
        data=[
            go.Bar(
                x=[r["day"] for r in weekly_rows],
                y=[r["amount"] for r in weekly_rows],
                name="Spending",
                marker=dict(color=NAVY_SOFT, cornerradius=6),
                customdata=[r["count"] for r in weekly_rows],
                hovertemplate=(
                    f"<b>%{{x}}</b><br>Spent: {symbol}%{{y:,.2f}}"
                    "<br>Transactions: %{customdata}<extra></extra>"
                ),
            )
        ]
    )
    _apply_base_layout(fig, height=290)
    fig.update_yaxes(tickprefix=symbol)
    fig.update_layout(showlegend=False)
    return fig


def build_savings_trend_chart(
    monthly_rows: list[dict[str, Any]],
    currency_code: str = "INR",
) -> go.Figure:
    """Bar chart showing monthly net savings (positive in green, deficit in slate)."""
    symbol = _currency_symbol(currency_code)
    colors = [GREEN if r["net"] >= 0 else "#DC2626" for r in monthly_rows]
    fig = go.Figure(
        data=[
            go.Bar(
                x=[r["month"] for r in monthly_rows],
                y=[r["net"] for r in monthly_rows],
                name="Net Savings",
                marker=dict(color=colors, cornerradius=5),
                hovertemplate=f"<b>%{{x}}</b><br>Net Savings: {symbol}%{{y:,.2f}}<extra></extra>",
            )
        ]
    )
    _apply_base_layout(fig, height=290)
    fig.update_yaxes(tickprefix=symbol, zerolinecolor=NAVY_SOFT, zerolinewidth=1)
    fig.update_layout(showlegend=False)
    return fig
