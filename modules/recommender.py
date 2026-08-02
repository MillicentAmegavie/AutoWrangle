"""
AutoWrangle AI — modules/recommender.py
Converts detected issues into prioritised, explainable recommendations.
"""

from __future__ import annotations
from typing import List

SEV_PRIORITY = {"critical": 1, "high": 2, "medium": 3, "low": 4}

FIX_TIME = {
    "Missing Values":     5,
    "Duplicates":         2,
    "Outliers":          10,
    "Skewness":           5,
    "Class Imbalance":   15,
    "Encoding Issues":    5,
    "Text Consistency":   3,
    "Feature Redundancy": 5,
    "Data Leakage Risk": 20,
}

DIFFICULTY = {
    "Missing Values":     "Easy",
    "Duplicates":         "Easy",
    "Outliers":           "Moderate",
    "Skewness":           "Easy",
    "Class Imbalance":    "Moderate",
    "Encoding Issues":    "Moderate",
    "Text Consistency":   "Easy",
    "Feature Redundancy": "Easy",
    "Data Leakage Risk":  "Hard",
}


def generate_recommendations(issues: List[dict], profile: dict) -> List[dict]:
    recs = []
    for idx, issue in enumerate(issues):
        category = issue["category"]
        rec = {
            **issue,
            "priority_rank": idx + 1,
            "estimated_fix_minutes": FIX_TIME.get(category, 5),
            "difficulty": DIFFICULTY.get(category, "Moderate"),
            "code_snippet": _get_code_snippet(issue, profile),
            "before_after": _get_before_after(issue),
        }
        recs.append(rec)
    return recs


def _is_drop_candidate(issue: dict) -> bool:
    """True when the recommended action is to drop the column, not impute it."""
    action = issue.get("recommendation", "").lower()
    return "drop" in action or "dropping" in action


def _get_code_snippet(issue: dict, profile: dict) -> str:
    col = issue["column"]
    cat = issue["category"]

    if cat == "Missing Values":
        # >50% missing → drop the column, not impute
        if _is_drop_candidate(issue):
            return f"df = df.drop(columns=['{col}'])\nprint(f\"Dropped '{col}' — too many missing values\")"

        inferred = profile["inferred_types"].get(col, "categorical")
        if "numerical" in inferred:
            return (
                f"from sklearn.impute import SimpleImputer\n"
                f"imp = SimpleImputer(strategy='median')\n"
                f"df[['{col}']] = imp.fit_transform(df[['{col}']])"
            )
        else:
            return (
                f"from sklearn.impute import SimpleImputer\n"
                f"imp = SimpleImputer(strategy='most_frequent')\n"
                f"df[['{col}']] = imp.fit_transform(df[['{col}']])"
            )

    if cat == "Duplicates" and "rows" in issue["title"].lower():
        return "df = df.drop_duplicates(keep='first').reset_index(drop=True)"

    if cat == "Outliers":
        return (
            f"Q1, Q3 = df['{col}'].quantile([0.25, 0.75])\n"
            f"IQR = Q3 - Q1\n"
            f"df['{col}'] = df['{col}'].clip(Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)"
        )

    if cat == "Skewness":
        return (
            f"import numpy as np\n"
            f"df['{col}'] = np.log1p(df['{col}'].clip(lower=0))"
        )

    if cat == "Class Imbalance":
        return (
            "from imblearn.over_sampling import SMOTE\n"
            "X, y = df.drop(columns=['target']), df['target']\n"
            "X_res, y_res = SMOTE(random_state=42).fit_resample(X, y)"
        )

    if cat == "Encoding Issues":
        return (
            f"from sklearn.preprocessing import LabelEncoder\n"
            f"df['{col}'] = LabelEncoder().fit_transform(df['{col}'].astype(str))"
        )

    if cat == "Text Consistency":
        return f"df['{col}'] = df['{col}'].str.strip().str.lower()"

    if cat == "Feature Redundancy":
        cols = issue["column"].split(" ↔ ")
        drop = cols[1].strip() if len(cols) > 1 else col
        return f"df = df.drop(columns=['{drop}'])"

    if cat == "Data Leakage Risk":
        return f"df = df.drop(columns=['{col}'])  # Verify before dropping"

    return f"# Handle: {issue['recommendation']}"


def _get_before_after(issue: dict) -> dict:
    cat = issue["category"]

    # Missing Values — differentiate drop vs impute
    if cat == "Missing Values":
        if _is_drop_candidate(issue):
            pct = issue.get("detail", "")
            return {
                "before": f"Column has {pct} — too unreliable for modelling",
                "after":  "Column removed; no misleading signal passed to model",
            }
        else:
            return {
                "before": "Column has NaN values → rows dropped during model training",
                "after":  "All rows retained after imputation; no data loss",
            }

    examples = {
        "Duplicates":         ("Identical rows skew frequency counts and inflate training set",
                               "Unique rows only; cleaner distribution"),
        "Outliers":           ("Extreme values distort mean/std and model coefficients",
                               "Values capped at IQR boundaries; stable training"),
        "Skewness":           ("Right-skewed distribution hurts linear model calibration",
                               "Approximately normal after log1p transform"),
        "Class Imbalance":    ("Minority class under-represented; model predicts majority only",
                               "Balanced classes after resampling; F1/AUC now meaningful"),
        "Encoding Issues":    ("High-cardinality → one-hot explosion adds hundreds of columns",
                               "Efficient numeric encoding; compact feature space"),
        "Text Consistency":   ("'Male', 'male', 'MALE' treated as 3 separate categories",
                               "'male' only — 1 category; consistent encoding"),
        "Feature Redundancy": ("Correlated pair inflates VIF and slows training",
                               "Single representative feature retained; no info loss"),
        "Data Leakage Risk":  ("Leaked feature gives unrealistically high training score",
                               "Realistic generalisation estimate after removal"),
    }
    before, after = examples.get(cat, ("Issue present", "Issue resolved"))
    return {"before": before, "after": after}
