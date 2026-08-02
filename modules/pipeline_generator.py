"""
AutoWrangle AI — pipeline_generator.py
Generates an ordered, explainable preprocessing pipeline from issues.
"""

from __future__ import annotations
from typing import List


def generate_pipeline(issues: List[dict], profile: dict) -> List[dict]:
    """
    Builds an ordered list of pipeline steps from the detected issues.
    Steps are ordered following canonical ML preprocessing convention.
    """
    steps = []
    step_n = 1

    # Resolve column groups once
    num_cols = [c for c, t in profile["inferred_types"].items() if t == "numerical"]
    cat_cols = [c for c, t in profile["inferred_types"].items() if t in ("categorical", "categorical_int")]
    missing_num = [c for c in num_cols if c in profile["missing"]["columns_with_missing"]]
    missing_cat = [c for c in cat_cols if c in profile["missing"]["columns_with_missing"]]
    skew_cols = [c for c, v in profile["skewness"].items() if v["severity"] in ("high", "medium")]
    outlier_cols = [c for c, v in profile["numerical_stats"].items() if v["outliers_iqr_pct"] > 5]
    text_cols = [
        i["column"] for i in issues
        if i["category"] == "Text Consistency"
    ]
    has_dups = profile["duplicates"]["duplicate_rows"] > 0
    has_imbalance = any(i["category"] == "Class Imbalance" for i in issues)
    leakage_cols = [i["column"] for i in issues if i["category"] == "Data Leakage Risk"]
    target_col = profile["target_candidates"][0] if profile["target_candidates"] else None

    # ── Step ordering follows canonical ML pipeline ──────────────────────

    # 0. Remove leakage features (must be first)
    if leakage_cols:
        steps.append(_step(
            step_n, "Remove Leakage Features",
            f"Drop {len(leakage_cols)} column(s) with suspected data leakage: {', '.join(leakage_cols)}",
            "pandas", "df.drop(columns=leaked_cols)",
            "critical", "🚨",
            "Prevents artificially inflated model performance.",
        ))
        step_n += 1

    # 1. Drop duplicates
    if has_dups:
        dup_count = profile["duplicates"]["duplicate_rows"]
        steps.append(_step(
            step_n, "Remove Duplicate Rows",
            f"Drop {dup_count:,} exact duplicate records.",
            "pandas", "df.drop_duplicates(keep='first')",
            "high", "🗑️",
            "Reduces dataset noise and prevents memorisation bias.",
        ))
        step_n += 1

    # 2. Text standardisation (before encoding)
    if text_cols:
        steps.append(_step(
            step_n, "Standardise Text Columns",
            f"Strip whitespace and lowercase {len(text_cols)} column(s): {', '.join(text_cols[:4])}{'...' if len(text_cols) > 4 else ''}",
            "pandas", "df[col].str.strip().str.lower()",
            "medium", "✏️",
            "Eliminates artificial duplicates from casing/whitespace differences.",
        ))
        step_n += 1

    # 3. Impute missing — numerical
    if missing_num:
        steps.append(_step(
            step_n, "Impute Missing — Numerical",
            f"Median imputation for {len(missing_num)} numerical column(s): {', '.join(missing_num[:4])}{'...' if len(missing_num) > 4 else ''}",
            "scikit-learn", "SimpleImputer(strategy='median')",
            "high", "🔧",
            "Preserves rows; median is robust to outliers.",
        ))
        step_n += 1

    # 4. Impute missing — categorical
    if missing_cat:
        steps.append(_step(
            step_n, "Impute Missing — Categorical",
            f"Mode imputation for {len(missing_cat)} categorical column(s): {', '.join(missing_cat[:4])}{'...' if len(missing_cat) > 4 else ''}",
            "scikit-learn", "SimpleImputer(strategy='most_frequent')",
            "medium", "🔧",
            "Fills categorical gaps with the most common category.",
        ))
        step_n += 1

    # 5. Encode categoricals
    if cat_cols:
        high_card = [c for c, card in profile["cardinality"].items()
                     if profile["inferred_types"].get(c) == "categorical"
                     and card["unique"] > 20]
        low_card = [c for c in cat_cols if c not in high_card]
        if low_card:
            steps.append(_step(
                step_n, "Encode Low-Cardinality Categoricals",
                f"Label-encode {len(low_card)} column(s) with ≤20 categories.",
                "scikit-learn", "LabelEncoder() / OrdinalEncoder()",
                "medium", "🔢",
                "Converts text categories to integers for model consumption.",
            ))
            step_n += 1
        if high_card:
            steps.append(_step(
                step_n, "Encode High-Cardinality Categoricals",
                f"Frequency-encode {len(high_card)} high-cardinality column(s): {', '.join(high_card[:3])}{'...' if len(high_card) > 3 else ''}",
                "pandas", "col.map(col.value_counts(normalize=True))",
                "high", "🔢",
                "Avoids dimensionality explosion from one-hot encoding.",
            ))
            step_n += 1

    # 6. Transform skewed features
    if skew_cols:
        steps.append(_step(
            step_n, "Transform Skewed Features",
            f"Apply log1p to {len(skew_cols)} skewed column(s): {', '.join(skew_cols[:4])}{'...' if len(skew_cols) > 4 else ''}",
            "numpy", "np.log1p(df[skew_cols])",
            "medium", "📈",
            "Normalises distributions; improves linear model performance.",
        ))
        step_n += 1

    # 7. Cap outliers
    if outlier_cols:
        steps.append(_step(
            step_n, "Cap Outliers (Winsorization)",
            f"Clip {len(outlier_cols)} column(s) at 1.5×IQR boundaries.",
            "pandas / scipy", "df[col].clip(Q1 - 1.5*IQR, Q3 + 1.5*IQR)",
            "medium", "📊",
            "Suppresses extreme values without removing rows.",
        ))
        step_n += 1

    # 8. Feature scaling
    if num_cols:
        steps.append(_step(
            step_n, "Scale Numerical Features",
            f"StandardScaler on {len(num_cols)} numerical column(s) (zero mean, unit variance).",
            "scikit-learn", "StandardScaler().fit_transform(X_num)",
            "medium", "📏",
            "Required for distance-based models, SVMs, and neural networks.",
        ))
        step_n += 1

    # 9. Handle class imbalance
    if has_imbalance:
        steps.append(_step(
            step_n, "Address Class Imbalance",
            f"Apply SMOTE oversampling on target '{target_col or 'detected target'}'.",
            "imbalanced-learn", "SMOTE(random_state=42).fit_resample(X, y)",
            "high", "⚖️",
            "Balances minority class; improves F1 and AUC scores.",
        ))
        step_n += 1

    # 10. Train/test split (always last)
    steps.append(_step(
        step_n, "Train / Test Split",
        f"80/20 stratified split{' on target: ' + target_col if target_col else ''}.",
        "scikit-learn", "train_test_split(X, y, test_size=0.2, stratify=y)",
        "low", "✂️",
        "Ensures evaluation is performed on unseen data.",
    ))

    return steps


def _step(n, title, description, library, api_call, priority, icon, rationale):
    return {
        "step": n,
        "title": title,
        "description": description,
        "library": library,
        "api_call": api_call,
        "priority": priority,
        "icon": icon,
        "rationale": rationale,
    }
