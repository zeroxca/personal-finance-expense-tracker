# FinSight AI

AI-Powered Personal Finance & Expense Intelligence System built as a clean, modular educational college project using Python, Streamlit, SQLite, Pandas, NumPy, Scikit-learn, Plotly, Joblib, and the Gemini API.

## Project Structure

```text
FinSight-AI/
├── main.py                  # App entry point, CSS theme, DB init & navigation
├── database.py              # Parameterized SQLite CRUD & schema initialization
├── requirements.txt         # Python dependencies
├── .env.example             # Safe template for GEMINI_API_KEY
├── .streamlit/config.toml   # Light fintech theme & custom sidebar config
├── pages/
│   ├── dashboard.py         # Overview KPIs, live charts & recent transactions
│   ├── transactions.py      # Add/edit/delete, filters & ML categorization hook
│   ├── analytics.py         # Interactive Plotly comparisons, forecast & anomalies
│   ├── budgets.py           # Monthly/category limits, utilization & alert badges
│   ├── ai_assistant.py      # Conversational Gemini assistant UI
│   └── settings.py          # Persisted user preferences & live system checks
├── ml_models/
│   ├── categorizer.py       # TF-IDF + Logistic Regression (with feedback loop)
│   ├── anomaly_detector.py  # Isolation Forest (neutral review warnings)
│   └── expense_predictor.py # Linear Regression monthly expense forecast
├── utils/
│   ├── helpers.py           # Constants, validators, SVG icons & UI components
│   ├── charts.py            # Pure-Python aggregations & Plotly chart builders
│   └── ai_service.py        # Modular Gemini API client & grounded prompt builder
├── tests/                   # Unit tests (stdlib unittest)
├── data/                    # Local SQLite database (gitignored)
├── trained_models/          # Saved .joblib models (gitignored)
└── assets/                  # styles.css, logo.svg, icon.svg
```

## Setup & Run (Windows PowerShell)

```powershell
cd "d:\Cyber Security\AIML & Gen AI\FinSight-AI"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run main.py
```

### Optional: Enable the Gemini AI Assistant

Never hardcode API keys in Python source files. Set `GEMINI_API_KEY` as an environment variable before running Streamlit:

```powershell
$env:GEMINI_API_KEY="your_api_key_here"
streamlit run main.py
```

Alternatively, create `.streamlit/secrets.toml` (already gitignored):

```toml
GEMINI_API_KEY = "your_api_key_here"
```

## Running Unit Tests

```powershell
python -m unittest discover -s tests -v
```
