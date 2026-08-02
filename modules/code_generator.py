"""
AutoWrangle AI — code_generator.py
Generates clean, production-ready Python preprocessing code.
"""

from __future__ import annotations
from datetime import date
from typing import List


def generate_code(profile: dict, issues: List[dict], pipeline: List[dict]) -> str:
    """Build and return a complete Python preprocessing script as a string."""

    fname = profile.get("filename", "dataset.csv")
    n_rows = profile["shape"]["rows"]
    n_cols = profile["shape"]["cols"]
    score = profile.get("quality_score", "N/A")

    num_cols = [c for c, t in profile["inferred_types"].items() if t == "numerical"]
    cat_cols = [c for c, t in profile["inferred_types"].items() if t in ("categorical", "categorical_int")]
    missing_num = [c for c in num_cols if c in profile["missing"]["columns_with_missing"]]
    missing_cat = [c for c in cat_cols if c in profile["missing"]["columns_with_missing"]]
    skew_cols = [c for c, v in profile["skewness"].items() if v["severity"] in ("high", "medium")]
    outlier_cols = [c for c, v in profile["numerical_stats"].items() if v["outliers_iqr_pct"] > 5]
    text_cols = [i["column"] for i in issues if i["category"] == "Text Consistency"]
    high_card_cols = [
        c for c, card in profile["cardinality"].items()
        if profile["inferred_types"].get(c) == "categorical" and card["unique"] > 20
    ]
    low_card_cols = [c for c in cat_cols if c not in high_card_cols]
    leakage_cols = [i["column"] for i in issues if i["category"] == "Data Leakage Risk"]
    has_dups = profile["duplicates"]["duplicate_rows"] > 0
    has_imbalance = any(i["category"] == "Class Imbalance" for i in issues)
    target_col = profile["target_candidates"][0] if profile["target_candidates"] else None

    sections = []

    # ── Header ────────────────────────────────────────────────────────────────
    sections.append(f'''\
# ============================================================
# AutoWrangle AI — Generated Preprocessing Pipeline
# ============================================================
# Dataset  : {fname}
# Rows     : {n_rows:,}  |  Columns: {n_cols}
# Quality  : {score}/100
# Generated: {date.today().isoformat()}
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
''')

    # ── Conditional imports ───────────────────────────────────────────────────
    if has_imbalance:
        sections.append("from imblearn.over_sampling import SMOTE  # pip install imbalanced-learn\n")

    sections.append("\n")

    # ── Load ─────────────────────────────────────────────────────────────────
    sections.append(f'''\
# ── 1. LOAD DATA ──────────────────────────────────────────────
df = pd.read_csv("{fname}")
print(f"Loaded: {{df.shape[0]:,}} rows × {{df.shape[1]}} columns")
print(df.dtypes)
''')

    step = 2

    # ── Leakage ───────────────────────────────────────────────────────────────
    if leakage_cols:
        cols_repr = repr(leakage_cols)
        sections.append(f'''\
# ── {step}. REMOVE LEAKAGE FEATURES ───────────────────────────
# These columns were flagged as potential data leakage risks.
# Verify each before permanently removing.
leakage_cols = {cols_repr}
df = df.drop(columns=[c for c in leakage_cols if c in df.columns])
print(f"Dropped {{len(leakage_cols)}} leakage column(s).")
''')
        step += 1

    # ── Duplicates ────────────────────────────────────────────────────────────
    if has_dups:
        sections.append(f'''\
# ── {step}. REMOVE DUPLICATE ROWS ─────────────────────────────
before = len(df)
df = df.drop_duplicates(keep="first").reset_index(drop=True)
print(f"Removed {{before - len(df):,}} duplicate rows.")
''')
        step += 1

    # ── Text standardisation ─────────────────────────────────────────────────
    if text_cols:
        cols_repr = repr(text_cols)
        sections.append(f'''\
# ── {step}. STANDARDISE TEXT COLUMNS ──────────────────────────
text_cols = {cols_repr}
for col in text_cols:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip().str.lower()
print(f"Standardised {{len(text_cols)}} text column(s).")
''')
        step += 1

    # ── Impute numerical ─────────────────────────────────────────────────────
    if missing_num:
        cols_repr = repr(missing_num)
        sections.append(f'''\
# ── {step}. IMPUTE MISSING — NUMERICAL (median) ────────────────
num_missing_cols = {cols_repr}
num_missing_cols = [c for c in num_missing_cols if c in df.columns]
if num_missing_cols:
    imp_num = SimpleImputer(strategy="median")
    df[num_missing_cols] = imp_num.fit_transform(df[num_missing_cols])
    print(f"Imputed {{len(num_missing_cols)}} numerical column(s) with median.")
''')
        step += 1

    # ── Impute categorical ───────────────────────────────────────────────────
    if missing_cat:
        cols_repr = repr(missing_cat)
        sections.append(f'''\
# ── {step}. IMPUTE MISSING — CATEGORICAL (mode) ────────────────
cat_missing_cols = {cols_repr}
cat_missing_cols = [c for c in cat_missing_cols if c in df.columns]
if cat_missing_cols:
    imp_cat = SimpleImputer(strategy="most_frequent")
    df[cat_missing_cols] = imp_cat.fit_transform(df[cat_missing_cols])
    print(f"Imputed {{len(cat_missing_cols)}} categorical column(s) with mode.")
''')
        step += 1

    # ── Encode low-cardinality ────────────────────────────────────────────────
    if low_card_cols:
        cols_repr = repr(low_card_cols)
        sections.append(f'''\
# ── {step}. ENCODE LOW-CARDINALITY CATEGORICALS ────────────────
low_card_cols = {cols_repr}
label_encoders = {{}}
for col in low_card_cols:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le  # Store for inverse_transform if needed
print(f"Label-encoded {{len(low_card_cols)}} low-cardinality column(s).")
''')
        step += 1

    # ── Encode high-cardinality ───────────────────────────────────────────────
    if high_card_cols:
        cols_repr = repr(high_card_cols)
        sections.append(f'''\
# ── {step}. ENCODE HIGH-CARDINALITY CATEGORICALS (frequency) ──
high_card_cols = {cols_repr}
for col in high_card_cols:
    if col in df.columns:
        freq_map = df[col].value_counts(normalize=True).to_dict()
        df[col] = df[col].map(freq_map).fillna(0)
print(f"Frequency-encoded {{len(high_card_cols)}} high-cardinality column(s).")
''')
        step += 1

    # ── Skewness ──────────────────────────────────────────────────────────────
    if skew_cols:
        cols_repr = repr(skew_cols)
        sections.append(f'''\
# ── {step}. TRANSFORM SKEWED FEATURES (log1p) ─────────────────
skew_cols = {cols_repr}
for col in skew_cols:
    if col in df.columns:
        if df[col].min() >= 0:
            df[col] = np.log1p(df[col])
        else:
            # Yeo-Johnson safe for negative values
            df[col] = np.sign(df[col]) * np.log1p(np.abs(df[col]))
print(f"Applied log1p to {{len(skew_cols)}} skewed column(s).")
''')
        step += 1

    # ── Outliers ──────────────────────────────────────────────────────────────
    if outlier_cols:
        cols_repr = repr(outlier_cols)
        sections.append(f'''\
# ── {step}. CAP OUTLIERS (IQR winsorization) ──────────────────
outlier_cols = {cols_repr}
for col in outlier_cols:
    if col in df.columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        df[col] = df[col].clip(lower=Q1 - 1.5 * IQR, upper=Q3 + 1.5 * IQR)
print(f"Capped outliers in {{len(outlier_cols)}} column(s).")
''')
        step += 1

    # ── Scaling ───────────────────────────────────────────────────────────────
    if num_cols:
        scale_cols = [c for c in num_cols if c != target_col]
        cols_repr = repr(scale_cols)
        sections.append(f'''\
# ── {step}. SCALE NUMERICAL FEATURES (StandardScaler) ─────────
scale_cols = {cols_repr}
scale_cols = [c for c in scale_cols if c in df.columns]
scaler = StandardScaler()
df[scale_cols] = scaler.fit_transform(df[scale_cols])
print(f"Scaled {{len(scale_cols)}} numerical column(s).")
''')
        step += 1

    # ── Train/test split ──────────────────────────────────────────────────────
    if target_col:
        sections.append(f'''\
# ── {step}. TRAIN / TEST SPLIT ────────────────────────────────
TARGET = "{target_col}"
X = df.drop(columns=[TARGET])
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y if y.nunique() < 20 else None,
)
print(f"Train: {{X_train.shape}} | Test: {{X_test.shape}}")
''')
        step += 1

        # ── SMOTE ─────────────────────────────────────────────────────────────
        if has_imbalance:
            sections.append(f'''\
# ── {step}. ADDRESS CLASS IMBALANCE (SMOTE) ───────────────────
smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)
print(f"After SMOTE — X_train: {{X_train.shape}}, class distribution:")
print(pd.Series(y_train).value_counts())
''')
            step += 1

    else:
        sections.append(f'''\
# ── {step}. TRAIN / TEST SPLIT ────────────────────────────────
# No target column auto-detected. Set TARGET manually:
# TARGET = "your_target_column"
# X = df.drop(columns=[TARGET])
# y = df[TARGET]
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
''')

    # ── Footer ────────────────────────────────────────────────────────────────
    sections.append('''\
# ── COMPLETE ───────────────────────────────────────────────────
print("\\n✅  AutoWrangle AI preprocessing complete!")
print(f"   Final shape : {df.shape}")
print(f"   Missing left: {df.isnull().sum().sum()}")
''')

    return "\n".join(sections)
