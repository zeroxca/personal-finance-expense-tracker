"""
FinSight AI - transaction data preprocessing

Run:
    python data_preprocessing.py

The original CSV is never modified. The script writes:
    data/cleaned_transactions.csv
"""

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
SOURCE_FILE = BASE_DIR / "data" / "expense_data_1.csv"
OUTPUT_DIR = BASE_DIR / "data"
OUTPUT_FILE = OUTPUT_DIR / "cleaned_transactions.csv"

def preprocess_transactions(source_file: Path = SOURCE_FILE) -> pd.DataFrame:
    raw = pd.read_csv(source_file)
    df = raw.copy()

    # Remove only columns that contain no values at all.
    empty_columns = [col for col in df.columns if df[col].isna().all()]
    df = df.drop(columns=empty_columns)

    # The source dates use month/day/year hour:minute format.
    df["Date"] = pd.to_datetime(
        df["Date"], format="%m/%d/%Y %H:%M", errors="coerce"
    )
    if df["Date"].isna().any():
        raise ValueError("Some dates could not be parsed. Check the original CSV.")

    # Normalize text values.
    for col in ["Account", "Category", "Note", "Income/Expense", "Currency"]:
        df[col] = df[col].astype("string").str.strip()

    df["Income/Expense"] = df["Income/Expense"].str.title()
    df["Currency"] = df["Currency"].str.upper()
    df["Note"] = df["Note"].fillna("Unspecified")

    valid_types = {"Income", "Expense"}
    unexpected = set(df["Income/Expense"].dropna().unique()) - valid_types
    if unexpected:
        raise ValueError(f"Unexpected transaction types: {unexpected}")

    # Preserve original amount and the INR-converted value separately.
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    df["INR"] = pd.to_numeric(df["INR"], errors="coerce")
    if df[["Amount", "INR"]].isna().any().any():
        raise ValueError("Amount or INR contains missing/non-numeric values.")

    # Account.1 is redundant only if it exactly matches Amount.
    if "Account.1" in df.columns and not df["Account.1"].equals(df["Amount"]):
        raise ValueError("Account.1 differs from Amount; inspect before dropping.")

    cleaned = pd.DataFrame({
        "transaction_date": df["Date"],
        "account": df["Account"],
        "category": df["Category"],
        "description": df["Note"],
        "amount_original": df["Amount"],
        "currency": df["Currency"],
        "amount_inr": df["INR"],
        "transaction_type": df["Income/Expense"],
    })

    # Keep all transactions; do not deduplicate without a business rule.
    return cleaned.sort_values("transaction_date").reset_index(drop=True)


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cleaned = preprocess_transactions()
    cleaned.to_csv(OUTPUT_FILE, index=False, date_format="%Y-%m-%d %H:%M:%S")
    print(f"Saved {len(cleaned)} transactions to: {OUTPUT_FILE}")
    print("\\nMissing values:")
    print(cleaned.isna().sum())
    print("\\nTransaction types:")
    print(cleaned["transaction_type"].value_counts())
