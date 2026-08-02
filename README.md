# AutoWrangle AI

AutoWrangle AI is a Streamlit dashboard I built to automate the parts of data cleaning that eat up the most time: profiling a dataset, flagging quality issues, generating fix recommendations, building a preprocessing pipeline, and turning all of it into runnable Python code. There's also a chat feature (powered by Claude) so you can just ask questions about your dataset in plain language.

## Getting started

Clone or unzip the project, then:

```bash
cd autowrangle_ai
```

Set up a virtual environment (not required, but keeps dependencies contained):

```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run it:

```bash
streamlit run app.py
```

It'll open at `http://localhost:8501`.

## Project structure

```
autowrangle_ai/
│
├── app.py                      # Main Streamlit app
│
├── modules/
│   ├── profiler.py             # Dataset profiling — stats, types, cardinality, correlations
│   ├── detectors.py            # Quality issue detection
│   ├── quality_scorer.py       # Weighted 0–100 quality score
│   ├── recommender.py          # Explainable fix recommendations
│   ├── pipeline_generator.py   # Ordered preprocessing pipeline
│   ├── code_generator.py       # Generates a preprocessing .py script
│   └── dataset_chat.py         # Claude-powered Q&A on the dataset
│
├── sample_data/
│   ├── titanic.csv             # 891 rows — missing values, class imbalance
│   ├── housing.csv             # 1,460 rows — skewness, outliers
│   ├── sales.csv                # 2,350 rows — text inconsistency, mixed types
│   └── credit.csv               # 5,000 rows — severe class imbalance (fraud)
│
├── requirements.txt
└── README.md
```

## Anthropic API key

The Dataset Chat feature needs a Claude API key to work. Grab one at console.anthropic.com and paste it into the API Key field in the sidebar. Everything else in the app works fine without it.

## What it does

- **Profiling** — statistical summary, distributions, correlations, a map of where your missing values are
- **Quality checks** — nine detectors covering missing data, duplicates, outliers, skewness, class imbalance, encoding problems, text inconsistency, redundant columns, and leakage
- **Quality score** — a weighted 0–100 score broken into 8 component dimensions
- **Recommendations** — prioritized fixes with code snippets and before/after comparisons
- **Pipeline generator** — an ordered preprocessing workflow, visualized as a Sankey diagram
- **Code generator** — download a complete, runnable Python script for your preprocessing
- **Dataset chat** — ask questions about your data in plain English
- **Exports** — JSON report, issues as CSV, column summary as CSV, and the generated script

## Supported formats

CSV, Excel (.xlsx, .xls), and Parquet.

## Sample datasets

If you don't want to upload your own, four are built in and loadable from the sidebar:

- **Titanic** (891 rows) — missing values in Age and Cabin, inconsistent text in Sex, class imbalance
- **Housing** (1,460 rows) — skewed LotArea, outliers, missing SalePrice values
- **Sales** (2,350 rows) — inconsistent text in Gender, mixed categories, missing Revenue
- **Credit** (5,000 rows) — severe class imbalance (3% fraud), missing values, outliers in Amount

## License

MIT — see [LICENSE](LICENSE) for details.
