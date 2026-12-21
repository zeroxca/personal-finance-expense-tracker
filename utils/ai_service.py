"""Modular Gemini API integration service for FinSight AI.

Keeps all LLM configuration, prompt grounding, and error handling outside the
Streamlit UI layer so the AI Assistant remains easy to maintain and test.

Security rules:
- API keys are NEVER hardcoded.
- Keys are loaded only from ``GEMINI_API_KEY`` environment variable or
  ``.streamlit/secrets.toml``.
- Responses are grounded strictly in SQLite financial summaries.
"""

from __future__ import annotations

import importlib.util
import os
from typing import Any

from utils.charts import aggregate_category_spending, aggregate_monthly_cashflow
from utils.helpers import format_currency

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


def is_genai_sdk_available() -> bool:
    """Return True if the official ``google-genai`` SDK is installed."""
    try:
        return (
            importlib.util.find_spec("google") is not None
            and importlib.util.find_spec("google.genai") is not None
        )
    except ModuleNotFoundError:
        return False


def get_gemini_api_key() -> str | None:
    """Read GEMINI_API_KEY from env vars first, then Streamlit secrets."""
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key

    try:
        import streamlit as st

        secret_val = st.secrets.get("GEMINI_API_KEY")
        if secret_val and str(secret_val).strip():
            return str(secret_val).strip()
    except Exception:
        # Missing secrets.toml or Streamlit context — fail quietly to None.
        return None

    return None


def build_financial_context(
    transactions: list[dict[str, Any]],
    budgets: list[dict[str, Any]],
    settings: dict[str, str],
) -> str:
    """Summarize actual SQLite records into compact grounded text for Gemini."""
    currency_code = settings.get("currency", "INR")
    savings_goal = float(settings.get("monthly_savings_goal", "0") or 0.0)

    if not transactions:
        lines = [
            f"Currency: {currency_code}",
            f"Monthly savings goal: {format_currency(savings_goal, currency_code)}" if savings_goal > 0 else "Monthly savings goal: Not set",
            "Transactions: No transactions recorded yet.",
        ]
        if budgets:
            lines.append(f"Configured budgets: {len(budgets)} (no spending recorded yet).")
        return "\n".join(lines)

    monthly_rows = aggregate_monthly_cashflow(transactions)
    total_income = sum(r["income"] for r in monthly_rows)
    total_expenses = sum(r["expenses"] for r in monthly_rows)
    balance = total_income - total_expenses
    overall_savings_rate = (balance / total_income * 100.0) if total_income > 0 else 0.0

    lines: list[str] = [
        f"Currency: {currency_code}",
        f"Total recorded transactions: {len(transactions)}",
        f"All-time Total Income: {format_currency(total_income, currency_code)}",
        f"All-time Total Expenses: {format_currency(total_expenses, currency_code)}",
        f"All-time Available Balance: {format_currency(balance, currency_code)}",
        f"Overall Savings Rate: {overall_savings_rate:.1f}%",
        (
            f"Monthly Savings Goal: {format_currency(savings_goal, currency_code)}"
            if savings_goal > 0
            else "Monthly Savings Goal: Not set"
        ),
        "",
        "Monthly Performance (last up to 6 active months):",
    ]

    for row in monthly_rows[-6:]:
        lines.append(
            f"- {row['month']}: Income {format_currency(row['income'], currency_code)}, "
            f"Expenses {format_currency(row['expenses'], currency_code)}, "
            f"Net {format_currency(row['net'], currency_code)}"
        )

    all_categories = aggregate_category_spending(transactions)
    if all_categories:
        lines.append("")
        lines.append("Top Expense Categories (all time):")
        for cat in all_categories[:6]:
            lines.append(
                f"- {cat['category']}: {format_currency(cat['amount'], currency_code)} "
                f"({cat['share_pct']:.1f}%)"
            )

    latest_month = monthly_rows[-1]["month"] if monthly_rows else None
    if latest_month:
        latest_cats = aggregate_category_spending(transactions, month=latest_month)
        if latest_cats:
            lines.append("")
            lines.append(f"Expense Categories in Latest Month ({latest_month}):")
            for cat in latest_cats[:6]:
                lines.append(
                    f"- {cat['category']}: {format_currency(cat['amount'], currency_code)} "
                    f"({cat['share_pct']:.1f}%)"
                )

    if budgets:
        lines.append("")
        lines.append("Monthly Budgets:")
        for b in budgets[:10]:
            b_month = str(b["month"])
            b_cat = str(b["category"])
            b_limit = float(b["limit_amount"])
            spent = sum(
                float(tx["amount_inr"]) if tx.get("amount_inr") is not None else float(tx["amount"])
                for tx in transactions
                if tx.get("type") == "expense"
                and str(tx.get("transaction_date", "")).startswith(f"{b_month}-")
                and (b_cat == "Overall" or tx.get("category") == b_cat)
            )
            pct = (spent / b_limit * 100.0) if b_limit > 0 else 0.0
            status = (
                "EXCEEDED"
                if spent > b_limit
                else ("NEAR LIMIT" if pct >= int(b.get("alert_threshold", 80)) else "OK")
            )
            lines.append(
                f"- {b_month} {b_cat}: Spent {format_currency(spent, currency_code)} / "
                f"{format_currency(b_limit, currency_code)} ({pct:.1f}%) [{status}]"
            )

    lines.append("")
    lines.append("Most Recent Transactions (up to 10):")
    for tx in transactions[:10]:
        sign = "+" if tx["type"] == "income" else "-"
        amt_val = float(tx["amount_inr"]) if tx.get("amount_inr") is not None else float(tx["amount"])
        acct = tx.get("account") or "Bank Account"
        lines.append(
            f"- {tx['transaction_date']} | {tx['category']} | {tx['description']} | {acct} | "
            f"{sign}{format_currency(amt_val, currency_code)}"
        )

    return "\n".join(lines)


def build_system_prompt(financial_context: str) -> str:
    """Build a concise, grounded system prompt with strict anti-hallucination rules."""
    return (
        "You are FinSight AI, a concise, helpful, and educational personal finance assistant.\n"
        "Rules you must follow:\n"
        "1. Base every number and comparison strictly on the USER FINANCIAL SUMMARY below.\n"
        "2. Never invent or guess transactions, balances, or months that are not present.\n"
        "3. If the data is insufficient to answer accurately, clearly say so.\n"
        "4. Never label unusual spending as fraudulent — frame it as worth reviewing.\n"
        "5. Keep explanations clear, structured with short bullet points when helpful, "
        "and include a brief reminder that insights are educational (not licensed financial advice).\n\n"
        "USER FINANCIAL SUMMARY:\n"
        f"{financial_context}"
    )


def ask_financial_assistant(
    question: str,
    financial_context: str,
    chat_history: list[dict[str, str]] | None = None,
    model_name: str = DEFAULT_GEMINI_MODEL,
) -> dict[str, Any]:
    """Send a grounded financial question to the Gemini API safely."""
    clean_question = str(question).strip()
    if not clean_question:
        return {"ok": False, "reply": None, "error": "Please enter a question first."}

    api_key = get_gemini_api_key()
    if not api_key:
        return {
            "ok": False,
            "reply": None,
            "error": (
                "GEMINI_API_KEY is not configured. Set it as an environment variable "
                "or inside `.streamlit/secrets.toml` (never hardcode API keys)."
            ),
        }

    if not is_genai_sdk_available():
        return {
            "ok": False,
            "reply": None,
            "error": "The `google-genai` package is not installed. Run: pip install google-genai",
        }

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        system_prompt = build_system_prompt(financial_context)

        # Include compact recent conversation turns for follow-up context.
        transcript_lines: list[str] = []
        if chat_history:
            for msg in chat_history[-6:]:
                role = "User" if msg.get("role") == "user" else "Assistant"
                transcript_lines.append(f"{role}: {msg.get('content', '').strip()}")
        transcript_lines.append(f"User: {clean_question}")
        prompt = "\n\n".join(transcript_lines)

        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.3,
            ),
        )
        reply_text = (getattr(response, "text", None) or "").strip()
        if not reply_text:
            return {
                "ok": False,
                "reply": None,
                "error": "Gemini returned an empty response. Please try rephrasing your question.",
            }
        return {"ok": True, "reply": reply_text, "error": None}
    except Exception as exc:
        return {
            "ok": False,
            "reply": None,
            "error": f"Gemini API request failed: {exc}",
        }
