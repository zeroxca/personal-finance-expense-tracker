"""Transaction management page.

Provides full SQLite-backed transaction workflows:
- Add income and expense transactions (Type, Amount, Category, Description, Date,
  Payment Account, Currency) with strict input validation.
- Search, filter (type, category, date range), and sort transaction history.
- Edit existing transactions and delete entries with a confirmation dialog.
- Import CSV files (preview, column validation, missing-value check, duplicate
  detection, explicit confirmation) and export transactions to CSV.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import pandas as pd
import streamlit as st

from database import (
    add_transaction,
    delete_transaction,
    get_category_feedback,
    get_setting,
    get_table_counts,
    get_transactions,
    init_db,
    save_category_feedback,
    update_transaction,
)
from ml_models.categorizer import (
    check_training_readiness,
    get_model_metadata,
    ml_dependencies_available as categorizer_deps_ok,
    predict_category,
    train_categorizer,
)
from utils.csv_importer import (
    CATEGORY_MAPPING,
    export_transactions_to_csv,
    import_transactions_to_db,
    parse_transactions_csv_text,
)
from utils.helpers import (
    ALL_CATEGORIES,
    CURRENCY_SYMBOLS,
    EXPENSE_CATEGORIES,
    INCOME_CATEGORIES,
    PAYMENT_ACCOUNTS,
    convert_to_inr,
    format_currency,
    render_empty_state,
    render_page_header,
    render_section_title,
    render_stat_card,
)


def _category_options_for_type(tx_type: str) -> list[str]:
    """Return sensible category choices for the selected transaction type."""
    return INCOME_CATEGORIES if tx_type == "income" else EXPENSE_CATEGORIES


def _effective_inr_amount(row: dict[str, Any]) -> float:
    val = row.get("amount_inr")
    return float(val) if val is not None else float(row["amount"])


def _compute_filtered_totals(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Compute income, expense, and net totals in INR strictly from DB rows."""
    income = sum(_effective_inr_amount(r) for r in rows if r["type"] == "income")
    expenses = sum(_effective_inr_amount(r) for r in rows if r["type"] == "expense")
    return {
        "income": round(income, 2),
        "expenses": round(expenses, 2),
        "net": round(income - expenses, 2),
    }


def _format_transaction_label(row: dict[str, Any], currency_code: str) -> str:
    """Create a readable single-line label for the edit/delete selector."""
    sign = "+" if row["type"] == "income" else "-"
    amt = format_currency(_effective_inr_amount(row), currency_code)
    return (
        f"#{row['id']} · {row['transaction_date']} · {row['category']} · "
        f"{row['description']} ({sign}{amt})"
    )


def _parse_iso_to_date(iso_str: str) -> date:
    """Parse an ISO YYYY-MM-DD string into a datetime.date for date_input."""
    try:
        return datetime.strptime(iso_str, "%Y-%m-%d").date()
    except ValueError:
        return date.today()


def _confirm_delete_dialog(selected: dict[str, Any], currency_code: str) -> None:
    """Show a modal confirmation dialog (when supported) before deleting."""
    tx_id = int(selected["id"])
    amt_str = format_currency(_effective_inr_amount(selected), currency_code)

    dialog_decorator = getattr(st, "dialog", None)
    if callable(dialog_decorator):
        @dialog_decorator("Confirm Transaction Deletion")
        def _modal() -> None:
            st.warning(
                f"Are you sure you want to permanently delete transaction **#{tx_id}**?\n\n"
                f"- **Date:** {selected['transaction_date']}\n"
                f"- **Category:** {selected['category']}\n"
                f"- **Description:** {selected['description']}\n"
                f"- **Amount:** {amt_str}"
            )
            b1, b2 = st.columns(2, gap="small")
            with b1:
                if st.button("Cancel", use_container_width=True, key=f"modal_cancel_{tx_id}"):
                    st.rerun()
            with b2:
                if st.button("Yes, Delete", type="primary", use_container_width=True, key=f"modal_del_{tx_id}"):
                    if delete_transaction(tx_id):
                        st.session_state["tx_flash_msg"] = f"Transaction #{tx_id} deleted."
                    else:
                        st.session_state["tx_flash_msg"] = "Transaction was already deleted."
                    st.rerun()

        _modal()


def _render_add_transaction_section(currency_code: str) -> None:
    """Render the form for creating a new income or expense transaction."""
    render_section_title("New Transaction")

    tx_type = st.radio(
        "Transaction Type",
        options=["expense", "income"],
        format_func=lambda t: "Expense" if t == "expense" else "Income",
        horizontal=True,
        key="add_tx_type",
    )
    categories = _category_options_for_type(tx_type)

    # Smart Expense Categorization helper (only for expenses; never fakes ML predictions)
    predicted_cat_for_form: str | None = st.session_state.get("ml_suggested_category")
    suggested_desc_for_form: str = st.session_state.get("ml_suggested_desc", "")
    if tx_type == "expense":
        all_tx = get_transactions()
        feedback_rows = get_category_feedback()
        readiness = check_training_readiness(all_tx, feedback_rows)
        model_meta = get_model_metadata()

        with st.expander("Smart Expense Categorization (ML — TF-IDF)", expanded=False):
            if not categorizer_deps_ok():
                st.info("Install `scikit-learn` and `joblib` (`pip install -r requirements.txt`) to enable ML categorization.")
            else:
                status_left, status_right = st.columns([2, 1], vertical_alignment="center")
                with status_left:
                    if model_meta:
                        st.caption(
                            f"Model trained on {model_meta['sample_count']} examples "
                            f"across {len(model_meta['categories'])} categories "
                            f"({len(feedback_rows)} user correction{'s' if len(feedback_rows) != 1 else ''} included)."
                        )
                    elif readiness["ready"]:
                        st.caption(
                            f"Ready to train on {readiness['sample_count']} examples "
                            f"across {readiness['category_count']} categories."
                        )
                    else:
                        st.caption(readiness["reason"])
                with status_right:
                    if st.button(
                        "Train / Retrain Model",
                        disabled=not readiness["ready"],
                        use_container_width=True,
                        key="train_categorizer_btn",
                    ):
                        result = train_categorizer(all_tx, feedback_rows)
                        if result["trained"]:
                            st.success(
                                f"Model trained on {result['sample_count']} examples "
                                f"({len(result['categories'])} categories)."
                            )
                            st.rerun()
                        else:
                            st.warning(result["reason"])

                if model_meta:
                    s_col1, s_col2 = st.columns([2.2, 1], vertical_alignment="bottom")
                    with s_col1:
                        probe_desc = st.text_input(
                            "Describe expense to auto-suggest a category",
                            placeholder="e.g., Swiggy dinner order",
                            key="ml_probe_desc",
                        )
                    with s_col2:
                        if st.button("Suggest Category", use_container_width=True, key="ml_suggest_btn"):
                            pred = predict_category(probe_desc)
                            if pred["available"]:
                                st.session_state["ml_suggested_category"] = pred["predicted_category"]
                                st.session_state["ml_suggested_desc"] = probe_desc.strip()
                                predicted_cat_for_form = pred["predicted_category"]
                                suggested_desc_for_form = probe_desc.strip()
                                st.success(
                                    f"Suggested: **{pred['predicted_category']}** "
                                    f"({pred['confidence']:.1f}% confidence). "
                                    "You can override it below — corrections are saved for retraining."
                                )
                            else:
                                st.warning(pred["reason"])

    default_cat_index = 0
    if tx_type == "expense" and predicted_cat_for_form in categories:
        default_cat_index = categories.index(predicted_cat_for_form)

    currency_options = list(CURRENCY_SYMBOLS.keys())
    default_curr_idx = currency_options.index(currency_code) if currency_code in currency_options else 0

    with st.form("add_transaction_form", clear_on_submit=True):
        col1, col2 = st.columns(2, gap="medium")
        with col1:
            category = st.selectbox("Category", options=categories, index=default_cat_index)
            amount = st.number_input(
                "Amount",
                min_value=0.0,
                value=0.0,
                step=10.0,
                format="%.2f",
                help="Must be greater than zero.",
            )
            tx_currency = st.selectbox(
                "Currency",
                options=currency_options,
                index=default_curr_idx,
                format_func=lambda c: f"{c} ({CURRENCY_SYMBOLS[c]})",
            )
        with col2:
            tx_date = st.date_input("Date", value=date.today())
            account = st.selectbox("Payment Account", options=PAYMENT_ACCOUNTS)
            description = st.text_input(
                "Description",
                value=suggested_desc_for_form if tx_type == "expense" else "",
                placeholder="e.g., Groceries at D-Mart, Monthly stipend",
                max_chars=160,
            )

        submitted = st.form_submit_button("Add Transaction", type="primary")
        if submitted:
            try:
                computed_inr = convert_to_inr(amount, tx_currency) if amount > 0 else 0.0
                new_id = add_transaction(
                    tx_type=tx_type,
                    category=category,
                    description=description,
                    amount=amount,
                    transaction_date=tx_date.isoformat(),
                    currency=tx_currency,
                    amount_inr=computed_inr if computed_inr > 0 else None,
                    account=account,
                )
            except ValueError as exc:
                st.error(str(exc))
            else:
                feedback_note = ""
                if (
                    tx_type == "expense"
                    and predicted_cat_for_form
                    and category != predicted_cat_for_form
                ):
                    save_category_feedback(
                        description=description,
                        predicted_category=predicted_cat_for_form,
                        corrected_category=category,
                    )
                    feedback_note = " Correction saved for future ML retraining."

                st.session_state.pop("ml_suggested_category", None)
                st.session_state.pop("ml_suggested_desc", None)
                st.session_state["tx_flash_msg"] = (
                    f"Transaction #{new_id} added successfully.{feedback_note}"
                )
                st.rerun()


_SORT_OPTIONS: dict[str, str] = {
    "date_desc": "Date (Newest first)",
    "date_asc": "Date (Oldest first)",
    "amount_desc": "Amount (Highest first)",
    "amount_asc": "Amount (Lowest first)",
    "category_asc": "Category (A → Z)",
}


def _render_filters() -> tuple[str | None, str | None, str | None, str | None, str | None, str, bool]:
    """Render search, filter, and sort controls and return SQLite query args."""
    with st.container(border=True):
        s1, s2 = st.columns([2.2, 1.2], gap="small")
        with s1:
            search_query = st.text_input(
                "Search transactions",
                placeholder="Search by description, category, or payment account...",
                key="tx_search_query",
            )
        with s2:
            sort_by = st.selectbox(
                "Sort by",
                options=list(_SORT_OPTIONS.keys()),
                format_func=lambda k: _SORT_OPTIONS[k],
                key="tx_sort_by",
            )

        f1, f2, f3, f4 = st.columns([1, 1.2, 1, 1], gap="small")
        with f1:
            type_choice = st.selectbox(
                "Type",
                options=["All", "Expense", "Income"],
                key="tx_filter_type",
            )
        with f2:
            cat_choice = st.selectbox(
                "Category",
                options=["All", *ALL_CATEGORIES],
                key="tx_filter_category",
            )
        with f3:
            use_date_range = st.checkbox(
                "Filter by date",
                value=False,
                key="tx_filter_use_dates",
            )
        with f4:
            if st.button("Reset Filters", use_container_width=True):
                for key in (
                    "tx_search_query",
                    "tx_sort_by",
                    "tx_filter_type",
                    "tx_filter_category",
                    "tx_filter_use_dates",
                    "tx_filter_start",
                    "tx_filter_end",
                ):
                    st.session_state.pop(key, None)
                st.rerun()

        start_date_str: str | None = None
        end_date_str: str | None = None
        invalid_range = False

        if use_date_range:
            d1, d2 = st.columns(2, gap="small")
            today = date.today()
            default_start = today.replace(day=1)
            with d1:
                start_val = st.date_input("From Date", value=default_start, key="tx_filter_start")
            with d2:
                end_val = st.date_input("To Date", value=today, key="tx_filter_end")

            if start_val > end_val:
                st.error("'From Date' cannot be later than 'To Date'.")
                invalid_range = True
            else:
                start_date_str = start_val.isoformat()
                end_date_str = end_val.isoformat()

    tx_type = None if type_choice == "All" else type_choice.lower()
    category = None if cat_choice == "All" else cat_choice
    clean_search = search_query.strip() or None
    return tx_type, category, start_date_str, end_date_str, clean_search, sort_by, invalid_range


def _render_edit_delete_panel(rows: list[dict[str, Any]], currency_code: str) -> None:
    """Allow users to update or safely delete a selected transaction."""
    render_section_title("Edit or Delete Transaction")
    row_by_id = {int(r["id"]): r for r in rows}

    selected_id = st.selectbox(
        "Select a transaction from the current list",
        options=list(row_by_id.keys()),
        format_func=lambda tx_id: _format_transaction_label(row_by_id[tx_id], currency_code),
        key="edit_tx_selected_id",
    )
    selected = row_by_id[selected_id]

    with st.container(border=True):
        type_options = ["expense", "income"]
        current_type_idx = type_options.index(selected["type"])
        edit_type = st.radio(
            "Transaction Type",
            options=type_options,
            index=current_type_idx,
            format_func=lambda t: "Expense" if t == "expense" else "Income",
            horizontal=True,
            key=f"edit_tx_type_{selected_id}",
        )

        edit_categories = _category_options_for_type(edit_type)
        if selected["category"] not in edit_categories:
            edit_categories = [selected["category"], *edit_categories]
        cat_index = edit_categories.index(selected["category"])

        currency_options = list(CURRENCY_SYMBOLS.keys())
        sel_curr = str(selected.get("currency") or "INR").upper()
        curr_idx = currency_options.index(sel_curr) if sel_curr in currency_options else 0

        sel_account = str(selected.get("account") or "Bank Account")
        acct_options = PAYMENT_ACCOUNTS if sel_account in PAYMENT_ACCOUNTS else [sel_account, *PAYMENT_ACCOUNTS]
        acct_idx = acct_options.index(sel_account)

        with st.form(f"edit_transaction_form_{selected_id}"):
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                edit_category = st.selectbox("Category", options=edit_categories, index=cat_index)
                edit_amount = st.number_input(
                    "Amount",
                    min_value=0.0,
                    value=float(selected["amount"]),
                    step=10.0,
                    format="%.2f",
                )
                edit_currency = st.selectbox(
                    "Currency",
                    options=currency_options,
                    index=curr_idx,
                    format_func=lambda c: f"{c} ({CURRENCY_SYMBOLS[c]})",
                )
            with c2:
                edit_date = st.date_input(
                    "Date",
                    value=_parse_iso_to_date(selected["transaction_date"]),
                )
                edit_account = st.selectbox("Payment Account", options=acct_options, index=acct_idx)
                edit_description = st.text_input(
                    "Description",
                    value=str(selected["description"]),
                    max_chars=160,
                )

            save_clicked = st.form_submit_button("Save Changes", type="primary")
            if save_clicked:
                try:
                    computed_inr = convert_to_inr(edit_amount, edit_currency) if edit_amount > 0 else 0.0
                    updated = update_transaction(
                        transaction_id=selected_id,
                        tx_type=edit_type,
                        category=edit_category,
                        description=edit_description,
                        amount=edit_amount,
                        transaction_date=edit_date.isoformat(),
                        currency=edit_currency,
                        amount_inr=computed_inr if computed_inr > 0 else None,
                        account=edit_account,
                    )
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    if updated:
                        st.session_state["tx_flash_msg"] = f"Transaction #{selected_id} updated."
                        st.rerun()
                    st.error("Transaction could not be found. It may have already been deleted.")

        st.divider()
        d_col1, d_col2 = st.columns([2, 1], vertical_alignment="center")
        with d_col1:
            st.caption(
                f"Deleting transaction **#{selected_id}** permanently removes it from SQLite "
                "and refreshes all charts and budgets."
            )
        with d_col2:
            if st.button(
                "Delete Transaction",
                type="secondary",
                use_container_width=True,
                key=f"delete_btn_{selected_id}",
            ):
                if callable(getattr(st, "dialog", None)):
                    _confirm_delete_dialog(selected, currency_code)
                else:
                    st.session_state["pending_delete_id"] = selected_id

        if st.session_state.get("pending_delete_id") == selected_id:
            st.warning(f"Confirm permanent deletion of transaction #{selected_id} ({selected['description']})?")
            c_yes, c_no = st.columns(2, gap="small")
            with c_yes:
                if st.button("Confirm Delete", type="primary", key=f"fallback_del_{selected_id}"):
                    delete_transaction(selected_id)
                    st.session_state.pop("pending_delete_id", None)
                    st.session_state["tx_flash_msg"] = f"Transaction #{selected_id} deleted."
                    st.rerun()
            with c_no:
                if st.button("Cancel", key=f"fallback_cancel_{selected_id}"):
                    st.session_state.pop("pending_delete_id", None)
                    st.rerun()


def _render_history_section(currency_code: str, total_saved_count: int) -> None:
    """Render search, filters, sorting, summary metrics, ledger table, and edit/delete."""
    if total_saved_count == 0:
        render_empty_state(
            title="No transactions recorded yet",
            description=(
                "Use the Add Transaction or Import / Export CSV tab to record your first entries. "
                "All charts, balances, and analytics update automatically from SQLite."
            ),
            icon_name="receipt",
            hint="Zero hardcoded sample data",
        )
        return

    tx_type, category, start_date, end_date, search_query, sort_by, invalid_range = _render_filters()
    if invalid_range:
        return

    filtered_rows = get_transactions(
        tx_type=tx_type,
        category=category,
        start_date=start_date,
        end_date=end_date,
        search_query=search_query,
        sort_by=sort_by,
    )

    totals = _compute_filtered_totals(filtered_rows)
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_stat_card("Matching Entries", str(len(filtered_rows)), f"of {total_saved_count} total saved", "receipt")
    with k2:
        render_stat_card("Filtered Income", format_currency(totals["income"], currency_code), "Sum of income entries", "arrow_up_right")
    with k3:
        render_stat_card("Filtered Expenses", format_currency(totals["expenses"], currency_code), "Sum of expense entries", "arrow_down_right")
    with k4:
        render_stat_card("Net Total", format_currency(totals["net"], currency_code), "Income minus expenses", "wallet")

    if not filtered_rows:
        st.write("")
        render_empty_state(
            title="No transactions match your search or filters",
            description="Adjust the search text, type, category, or date range above, or click Reset Filters.",
            icon_name="inbox",
        )
        return

    render_section_title("Transaction History")
    symbol = CURRENCY_SYMBOLS.get(currency_code, "₹")
    table_data = [
        {
            "ID": int(row["id"]),
            "Date": row["transaction_date"],
            "Type": row["type"].capitalize(),
            "Category": row["category"],
            "Description": row["description"],
            "Account": row.get("account") or "Bank Account",
            "Currency": row.get("currency") or "INR",
            "Amount": float(row["amount"]),
            "Amount (INR)": _effective_inr_amount(row),
        }
        for row in filtered_rows
    ]
    df = pd.DataFrame(table_data)
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "ID": st.column_config.NumberColumn("ID", format="%d", width="small"),
            "Date": st.column_config.TextColumn("Date", width="small"),
            "Type": st.column_config.TextColumn("Type", width="small"),
            "Category": st.column_config.TextColumn("Category", width="medium"),
            "Description": st.column_config.TextColumn("Description", width="large"),
            "Account": st.column_config.TextColumn("Account", width="medium"),
            "Currency": st.column_config.TextColumn("Curr.", width="small"),
            "Amount": st.column_config.NumberColumn("Amount", format="%.2f", width="small"),
            "Amount (INR)": st.column_config.NumberColumn(
                f"INR ({symbol})",
                format=f"{symbol}%.2f",
                width="medium",
            ),
        },
    )

    _render_edit_delete_panel(filtered_rows, currency_code)


def _render_csv_import_export_section(currency_code: str) -> None:
    """Dedicated CSV Import (with preview & validation) and CSV Export."""
    render_section_title("Export Transactions to CSV")
    all_rows = get_transactions()
    if all_rows:
        csv_export = export_transactions_to_csv(all_rows)
        st.download_button(
            label=f"Download All Transactions ({len(all_rows)} rows · CSV)",
            data=csv_export.encode("utf-8"),
            file_name=f"finsight_transactions_{date.today().isoformat()}.csv",
            mime="text/csv",
            use_container_width=False,
        )
    else:
        st.caption("No transactions available to export yet.")

    st.divider()
    render_section_title("Import Transactions from CSV")
    st.caption(
        "Upload a CSV file (`cleaned_transactions.csv` or FinSight export). "
        "FinSight AI validates column names, detects missing values, checks for duplicates, "
        "and lets you preview records before confirming."
    )

    with st.expander("View automatic category mapping", expanded=False):
        mapping_rows = [
            {"Dataset Category": src, "Mapped FinSight Category": dst}
            for src, dst in CATEGORY_MAPPING.items()
        ]
        st.dataframe(pd.DataFrame(mapping_rows), use_container_width=True, hide_index=True)

    uploaded = st.file_uploader(
        "Upload CSV file",
        type=["csv"],
        key="tx_csv_uploader",
    )
    if uploaded is None:
        return

    try:
        csv_text = uploaded.getvalue().decode("utf-8")
    except UnicodeDecodeError:
        st.error("Could not decode CSV file as UTF-8.")
        return

    records, parse_errors = parse_transactions_csv_text(csv_text)
    if parse_errors:
        st.warning(f"Found {len(parse_errors)} row issue(s). Valid rows can still be imported.")
        for err in parse_errors[:5]:
            st.caption(f"• {err}")

    if not records:
        st.error("No valid transactions were found in this CSV file.")
        return

    missing_desc_count = sum(1 for r in records if r.get("missing_description_filled"))
    preview_totals = _compute_filtered_totals(records)

    p1, p2, p3, p4 = st.columns(4, gap="medium")
    with p1:
        render_stat_card("Valid Rows", str(len(records)), uploaded.name, "receipt")
    with p2:
        render_stat_card("CSV Income", format_currency(preview_totals["income"], currency_code), "Normalized INR", "arrow_up_right")
    with p3:
        render_stat_card("CSV Expenses", format_currency(preview_totals["expenses"], currency_code), "Normalized INR", "arrow_down_right")
    with p4:
        render_stat_card("Missing Desc.", str(missing_desc_count), "Filled as 'Unspecified'", "shield")

    render_section_title("Preview (First 10 Rows)")
    preview_df = pd.DataFrame(
        [
            {
                "Date": r["transaction_date"],
                "Type": r["type"].capitalize(),
                "Original Category": r.get("source_category", r["category"]),
                "Mapped Category": r["category"],
                "Description": r["description"],
                "Account": r.get("account", "Bank Account"),
                "Currency": r.get("currency", "INR"),
                "Amount": float(r["amount"]),
                "Amount (INR)": float(r.get("amount_inr", r["amount"])),
            }
            for r in records[:10]
        ]
    )
    st.dataframe(preview_df, use_container_width=True, hide_index=True)

    skip_dupes = st.checkbox(
        "Skip transactions that already exist in SQLite (recommended)",
        value=True,
        key="tx_csv_skip_dupes",
    )
    confirm_import = st.checkbox(
        f"Confirm importing {len(records)} validated transaction(s) into SQLite",
        value=False,
        key="tx_csv_confirm_import",
    )
    if st.button(
        "Confirm & Import into SQLite",
        type="primary",
        disabled=not confirm_import,
        key="tx_csv_import_btn",
    ):
        result = import_transactions_to_db(records, skip_duplicates=skip_dupes)
        if result["failed"] > 0:
            st.error(
                f"Imported {result['inserted']}, skipped {result['skipped_duplicates']} duplicate(s), "
                f"failed {result['failed']}."
            )
        else:
            st.session_state["tx_flash_msg"] = (
                f"CSV import complete: {result['inserted']} inserted, "
                f"{result['skipped_duplicates']} duplicate(s) skipped."
            )
            st.rerun()


def render() -> None:
    """Render the Transactions management page."""
    init_db()
    currency_code = get_setting("currency", default="INR") or "INR"
    total_saved = get_table_counts()["transactions"]

    render_page_header(
        title="Transactions",
        subtitle="Add, edit, delete, search, filter, sort, import, and export your ledger.",
        icon_name="receipt",
        badge=f"{total_saved} record{'s' if total_saved != 1 else ''}",
        badge_variant="green" if total_saved > 0 else "default",
    )

    flash_msg = st.session_state.pop("tx_flash_msg", None)
    if flash_msg:
        st.success(flash_msg)

    if total_saved == 0:
        tab_add, tab_io, tab_history = st.tabs(["Add Transaction", "Import / Export CSV", "History & Filters"])
        with tab_add:
            _render_add_transaction_section(currency_code)
        with tab_io:
            _render_csv_import_export_section(currency_code)
        with tab_history:
            _render_history_section(currency_code, total_saved)
    else:
        tab_history, tab_add, tab_io = st.tabs(["History & Filters", "Add Transaction", "Import / Export CSV"])
        with tab_history:
            _render_history_section(currency_code, total_saved)
        with tab_add:
            _render_add_transaction_section(currency_code)
        with tab_io:
            _render_csv_import_export_section(currency_code)
