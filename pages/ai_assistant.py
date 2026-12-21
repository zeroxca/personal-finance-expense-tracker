"""AI Financial Assistant page.

Provides a modular, conversational chat UI backed by the Gemini API via
``utils/ai_service.py``. All answers are grounded in real SQLite records, and
API keys are strictly read from environment variables or Streamlit secrets.
"""

from __future__ import annotations

import streamlit as st

from database import get_all_settings, get_budgets, get_transactions, init_db
from utils.ai_service import (
    DEFAULT_GEMINI_MODEL,
    ask_financial_assistant,
    build_financial_context,
    get_gemini_api_key,
    is_genai_sdk_available,
)
from utils.helpers import render_empty_state, render_page_header, render_section_title

QUICK_PROMPTS: list[str] = [
    "Summarize my monthly expenses",
    "Compare my last two months",
    "Where am I spending the most?",
    "How are my budgets performing?",
    "Give me 3 practical savings tips based on my data",
]


def _render_setup_and_privacy(financial_context: str, key_set: bool, sdk_ready: bool) -> None:
    """Display transparent setup guidance and the exact grounded context."""
    with st.expander("Setup, Privacy & Data Context", expanded=not (key_set and sdk_ready)):
        st.markdown(
            "**How API keys stay safe:** FinSight AI never hardcodes keys. "
            "It checks `GEMINI_API_KEY` from your environment first, then `.streamlit/secrets.toml`."
        )
        if not sdk_ready:
            st.code("pip install google-genai", language="powershell")
        if not key_set:
            st.code('$env:GEMINI_API_KEY="your_api_key_here"\nstreamlit run main.py', language="powershell")

        st.caption(f"Model: `{DEFAULT_GEMINI_MODEL}` · Grounded financial summary sent with each question:")
        st.code(financial_context, language="text")


def render() -> None:
    """Render the conversational AI Financial Assistant page."""
    init_db()
    settings = get_all_settings()
    transactions = get_transactions()
    budgets = get_budgets()
    financial_context = build_financial_context(transactions, budgets, settings)

    key_set = get_gemini_api_key() is not None
    sdk_ready = is_genai_sdk_available()

    if key_set and sdk_ready:
        badge_text, badge_variant = "Gemini ready", "green"
    elif not sdk_ready:
        badge_text, badge_variant = "Install google-genai", "amber"
    else:
        badge_text, badge_variant = "GEMINI_API_KEY not set", "amber"

    render_page_header(
        title="AI Assistant",
        subtitle="Ask questions about your spending, compare months, and get grounded financial insights.",
        icon_name="sparkles",
        badge=badge_text,
        badge_variant=badge_variant,
    )

    _render_setup_and_privacy(financial_context, key_set, sdk_ready)

    if "ai_chat_history" not in st.session_state:
        st.session_state["ai_chat_history"] = []

    header_col, clear_col = st.columns([3, 1], vertical_alignment="center")
    with header_col:
        render_section_title("Quick Prompts")
    with clear_col:
        if st.session_state["ai_chat_history"] and st.button("Clear Chat", use_container_width=True):
            st.session_state["ai_chat_history"] = []
            st.rerun()

    queued_prompt: str | None = None
    btn_cols = st.columns(len(QUICK_PROMPTS), gap="small")
    for col, prompt_text in zip(btn_cols, QUICK_PROMPTS):
        with col:
            if st.button(
                prompt_text,
                use_container_width=True,
                disabled=not (key_set and sdk_ready),
                key=f"quick_prompt_{hash(prompt_text)}",
            ):
                queued_prompt = prompt_text

    # Display conversation history
    st.divider()
    if not st.session_state["ai_chat_history"]:
        render_empty_state(
            title="Start a conversation about your finances",
            description=(
                "Ask a question below or click a quick prompt above. "
                "Answers are grounded strictly in your actual SQLite records."
                if key_set and sdk_ready
                else "Set GEMINI_API_KEY and install google-genai to activate live responses. "
                     "You can already inspect your live financial summary in the panel above."
            ),
            icon_name="sparkles",
            hint="Educational insights — not licensed financial advice",
        )
    else:
        for message in st.session_state["ai_chat_history"]:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    typed_prompt = st.chat_input(
        "Ask about your expenses, savings, or budgets...",
        disabled=not (key_set and sdk_ready),
    )
    active_prompt = typed_prompt or queued_prompt

    if active_prompt:
        prior_history = list(st.session_state["ai_chat_history"])
        st.session_state["ai_chat_history"].append({"role": "user", "content": active_prompt})
        with st.chat_message("user"):
            st.markdown(active_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing your financial summary..."):
                result = ask_financial_assistant(
                    question=active_prompt,
                    financial_context=financial_context,
                    chat_history=prior_history,
                )
            if result["ok"]:
                st.markdown(result["reply"])
                st.session_state["ai_chat_history"].append(
                    {"role": "assistant", "content": result["reply"]}
                )
            else:
                st.error(result["error"])
                # Remove unanswered user bubble so history stays clean on error
                st.session_state["ai_chat_history"].pop()

