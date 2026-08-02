# ⚡ AutoWrangle AI

**AI-powered data wrangling and dataset quality assessment platform**

AutoWrangle AI automates the most time-consuming parts of data preprocessing — profiling, issue detection, recommendations, pipeline generation, code generation, and natural language Q&A — all in a clean Streamlit dashboard.

---

## 🚀 Quick Start

### 1. Clone / unzip the project
```bash
cd autowrangle_ai
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```

The app opens automatically at **http://localhost:8501**

---

## 🗂️ Project Structure

```
autowrangle_ai/
│
├── app.py                      # Main Streamlit application
│
├── modules/
│   ├── __init__.py
│   ├── profiler.py             # Dataset profiling (stats, types, cardinality, correlations)
│   ├── detectors.py            # Data quality issue detection engine
│   ├── quality_scorer.py       # Weighted quality score (0–100) + component breakdown
│   ├── recommender.py          # Explainable recommendation generator
│   ├── pipeline_generator.py   # Ordered preprocessing pipeline builder
│   ├── code_generator.py       # Python preprocessing code generator
│   └── dataset_chat.py         # Anthropic API chat assistant
│
├── sample_data/
│   ├── titanic.csv             # 891 rows — missing values, class imbalance
│   ├── housing.csv             # 1,460 rows — skewness, outliers
│   ├── sales.csv               # 2,350 rows — text inconsistency, mixed types
│   └── credit.csv              # 5,000 rows — severe class imbalance (fraud)
│
├── requirements.txt
└── README.md
```

---

## 🔑 Anthropic API Key (for Dataset Chat)

The Dataset Chat feature uses Claude via the Anthropic API.

1. Get your key at https://console.anthropic.com
2. Paste it into the **API Key** field in the sidebar
3. All other features work without a key

---

## 📋 Features

| Feature | Description |
|---|---|
| **Data Profiler** | Statistical summary, distributions, correlations, missing value map |
| **Quality Issues** | 9 detectors: missing, duplicates, outliers, skewness, class imbalance, encoding, text, redundancy, leakage |
| **Quality Score** | Weighted 0–100 score with 8 component dimensions |
| **Recommendations** | Prioritised, explainable fixes with code snippets and before/after |
| **Pipeline Generator** | Ordered preprocessing workflow with Sankey flow diagram |
| **Code Generator** | Download a complete, runnable Python `.py` preprocessing script |
| **Dataset Chat** | Ask natural language questions powered by Claude |
| **Export Reports** | JSON report, issues CSV, column summary CSV, Python script |

---

## 📁 Supported File Formats

- **CSV** (.csv)
- **Excel** (.xlsx, .xls)
- **Parquet** (.parquet)

---

## 🧪 Sample Datasets

Load any sample from the sidebar without uploading:

| Dataset | Rows | Key Issues |
|---|---|---|
| 🚢 Titanic | 891 | Missing values (Age, Cabin), text inconsistency (Sex), class imbalance |
| 🏠 Housing | 1,460 | Skewed features (LotArea), outliers, missing (SalePrice) |
| 📊 Sales | 2,350 | Text inconsistency (Gender), mixed categories, missing Revenue |
| 💳 Credit | 5,000 | Severe class imbalance (3% fraud), missing values, outliers in Amount |

---

## ⚙️ Architecture

```
Upload / Sample
      │
      ▼
 profiler.py ──────────────────────── Profile Dict
      │
      ▼
 detectors.py ─────────────────────── Issues List
      │
      ├──► quality_scorer.py ──────── Quality Score (0–100)
      ├──► recommender.py ─────────── Prioritised Recommendations
      ├──► pipeline_generator.py ──── Ordered Pipeline Steps
      ├──► code_generator.py ──────── Python Script
      └──► dataset_chat.py ─────────── Claude-powered Q&A
                                            │
                                     app.py (Streamlit UI)
```

---

## 🛠️ Troubleshooting

**`ModuleNotFoundError`** — Run `pip install -r requirements.txt` inside your venv.

**Parquet support** — Requires `pyarrow`: `pip install pyarrow`

**Excel support** — Requires `openpyxl`: `pip install openpyxl`

**Chat not responding** — Check your API key is entered correctly in the sidebar.
