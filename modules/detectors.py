"""
AutoWrangle AI — detectors.py
Detects data quality issues from a dataset profile.
Each detector returns a list of Issue dicts with consistent schema.
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import List


@dataclass
class Issue:
    id: str
    category: str
    column: str
    severity: str          # critical | high | medium | low
    title: str
    detail: str
    recommendation: str
    reason: str
    expected_impact: str
    tags: List[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


# ── Severity ordering ────────────────────────────────────────────────────────
SEV_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}


def detect_all_issues(df: pd.DataFrame, profile: dict) -> List[dict]:
    """Run every detector and return a sorted, deduplicated issue list."""
    issues: List[Issue] = []
    issues += detect_missing_values(profile)
    issues += detect_duplicates(profile)
    issues += detect_outliers(profile)
    issues += detect_skewness(profile)
    issues += detect_class_imbalance(profile)
    issues += detect_encoding_issues(df, profile)
    issues += detect_text_consistency(profile)
    issues += detect_feature_redundancy(profile)
    issues += detect_leakage_risk(df, profile)

    # Sort by severity then by column name
    issues.sort(key=lambda x: (SEV_ORDER.get(x.severity, 9), x.column))
    return [i.to_dict() for i in issues]


# ── Individual Detectors ─────────────────────────────────────────────────────

def detect_missing_values(profile: dict) -> List[Issue]:
    issues = []
    for col, info in profile["missing"]["columns_with_missing"].items():
        pct = info["pct"]
        sev = info["severity"]
        inferred = profile["inferred_types"].get(col, "unknown")
        if pct > 50:
            action = f"Consider dropping column '{col}' — over 50% data is missing"
        elif inferred == "numerical":
            action = "Apply median imputation (robust to outliers)"
        elif inferred in ("categorical", "categorical_int"):
            action = "Apply mode imputation or add 'Unknown' category"
        else:
            action = "Impute or drop rows/column depending on context"

        issues.append(Issue(
            id=f"missing_{col}",
            category="Missing Values",
            column=col,
            severity=sev,
            title=f"Missing values in '{col}' ({pct}%)",
            detail=(f"{info['count']:,} missing values out of "
                    f"{profile['shape']['rows']:,} rows ({pct}%)"),
            recommendation=action,
            reason=(f"'{col}' has {pct}% missing data. "
                    + ("This level of missingness may render the column unreliable." if pct > 50
                       else "Imputation is required to prevent dropped rows during model training.")),
            expected_impact=(
                "Prevents row-loss during model training; "
                "median imputation preserves distribution better than mean for skewed data."
            ),
            tags=["missing", "imputation"],
        ))
    return issues


def detect_duplicates(profile: dict) -> List[Issue]:
    issues = []
    dup = profile["duplicates"]
    if dup["duplicate_rows"] > 0:
        pct = dup["duplicate_rows_pct"]
        sev = "high" if pct > 10 else "medium" if pct > 2 else "low"
        issues.append(Issue(
            id="duplicate_rows",
            category="Duplicates",
            column="[All Columns]",
            severity=sev,
            title=f"Duplicate rows detected ({dup['duplicate_rows']:,} rows, {pct}%)",
            detail=f"{dup['duplicate_rows']:,} exact duplicate records found in dataset.",
            recommendation="Remove duplicates with df.drop_duplicates(keep='first')",
            reason=("Duplicate records inflate dataset size, can cause models to memorise "
                    "specific examples, and skew evaluation metrics on the training set."),
            expected_impact="Reduces overfitting risk and gives a cleaner representation of the data distribution.",
            tags=["duplicates"],
        ))
    for col_a, col_b in dup.get("duplicate_columns", []):
        issues.append(Issue(
            id=f"dup_col_{col_a}_{col_b}",
            category="Duplicates",
            column=f"{col_a} / {col_b}",
            severity="medium",
            title=f"Duplicate columns: '{col_a}' and '{col_b}'",
            detail="These two columns contain identical values across all rows.",
            recommendation=f"Drop one of the duplicate columns: df.drop(columns=['{col_b}'])",
            reason="Redundant columns add noise, increase memory usage, and can confuse feature importance metrics.",
            expected_impact="Cleaner feature space; no information loss.",
            tags=["duplicates", "redundancy"],
        ))
    return issues


def detect_outliers(profile: dict) -> List[Issue]:
    issues = []
    for col, stats in profile["numerical_stats"].items():
        pct = stats["outliers_iqr_pct"]
        if pct < 1:
            continue
        sev = "high" if pct > 15 else "medium" if pct > 5 else "low"
        issues.append(Issue(
            id=f"outlier_{col}",
            category="Outliers",
            column=col,
            severity=sev,
            title=f"Outliers in '{col}' — {pct}% via IQR, {stats['outliers_zscore_pct']}% via Z-score",
            detail=(f"IQR method: {stats['outliers_iqr']:,} outliers | "
                    f"Z-score (>3σ): {stats['outliers_zscore']:,} outliers. "
                    f"Range: [{stats['min']}, {stats['max']}], IQR: {stats['iqr']}"),
            recommendation=(
                "Apply IQR winsorization (clip at Q1−1.5×IQR, Q3+1.5×IQR) "
                "or log-transform to compress the range."
            ),
            reason=(f"'{col}' has {pct}% of values flagged as outliers by IQR. "
                    "Extreme values distort model coefficients in linear models and "
                    "slow convergence in gradient-based algorithms."),
            expected_impact="Improves model stability and coefficient interpretability.",
            tags=["outliers", "numerical"],
        ))
    return issues


def detect_skewness(profile: dict) -> List[Issue]:
    issues = []
    for col, info in profile["skewness"].items():
        if info["severity"] == "low":
            continue
        skew = info["skewness"]
        sev = "high" if abs(skew) > 3 else "medium"
        transform = "log1p" if skew > 0 else "reflect + log1p"
        issues.append(Issue(
            id=f"skew_{col}",
            category="Skewness",
            column=col,
            severity=sev,
            title=f"High {info['direction']}-skewness in '{col}' (skew={skew})",
            detail=f"Pearson skewness: {skew}. Threshold for concern: |skew| > 1.",
            recommendation=f"Apply {transform} transformation: np.log1p(df['{col}'])",
            reason=(f"'{col}' is heavily {info['direction']}-skewed (|skew|={abs(skew):.2f}). "
                    "Linear and distance-based models assume near-normal feature distributions. "
                    "Untransformed skewed features hurt model calibration."),
            expected_impact="Log/power transformation can improve R² by 5–20% in linear models.",
            tags=["skewness", "transformation"],
        ))
    return issues


def detect_class_imbalance(profile: dict) -> List[Issue]:
    issues = []
    target_candidates = set(profile.get("target_candidates", []))
    for col, info in profile["class_balance"].items():
        if not info["is_imbalanced"]:
            continue
        ratio = info["imbalance_ratio"]
        sev = info["severity"]
        dist_str = ", ".join(f"{k}: {v:.1%}" for k, v in info["distribution"].items())
        issues.append(Issue(
            id=f"imbalance_{col}",
            category="Class Imbalance",
            column=col,
            severity=sev,
            title=f"Class imbalance in '{col}' (ratio {ratio:.1f}:1)",
            detail=f"Distribution: {dist_str}",
            recommendation=(
                "Use class_weight='balanced' in your estimator, "
                "or apply SMOTE oversampling (imbalanced-learn)."
                if ratio > 5 else
                "Consider class weights or mild oversampling."
            ),
            reason=(f"Imbalanced classes cause models to predict the majority class by default. "
                    f"With a {ratio:.1f}:1 ratio, raw accuracy is a misleading metric."),
            expected_impact="Improves recall on minority class; F1/AUC become meaningful metrics.",
            tags=["imbalance", "classification"] + (["target"] if col in target_candidates else []),
        ))
    return issues


def detect_encoding_issues(df: pd.DataFrame, profile: dict) -> List[Issue]:
    issues = []
    for col, card in profile["cardinality"].items():
        dtype = profile["inferred_types"].get(col, "")
        if dtype not in ("categorical",):
            continue
        unique = card["unique"]
        ratio = card["cardinality_ratio"]
        if unique > 50 and ratio > 0.3:
            issues.append(Issue(
                id=f"high_cardinality_{col}",
                category="Encoding Issues",
                column=col,
                severity="high",
                title=f"High-cardinality categorical '{col}' ({unique:,} unique values)",
                detail=f"{unique:,} unique categories ({ratio:.1%} of rows are unique).",
                recommendation=(
                    "Use target encoding, frequency encoding, or hash encoding. "
                    "Avoid one-hot encoding for this column."
                ),
                reason=(f"One-hot encoding '{col}' would produce {unique:,} new columns, "
                        "causing dimensionality explosion and sparse matrices."),
                expected_impact="Efficient encoding reduces dimensions without losing signal.",
                tags=["encoding", "cardinality"],
            ))
        elif unique > 20 and ratio > 0.1:
            issues.append(Issue(
                id=f"medium_cardinality_{col}",
                category="Encoding Issues",
                column=col,
                severity="medium",
                title=f"Medium-cardinality categorical '{col}' ({unique} unique values)",
                detail=f"{unique} unique categories. One-hot would add {unique} columns.",
                recommendation="Use ordinal or frequency encoding instead of one-hot.",
                reason="Moderate cardinality can still inflate feature space significantly.",
                expected_impact="Smaller feature matrix; faster model training.",
                tags=["encoding", "cardinality"],
            ))
    return issues


def detect_text_consistency(profile: dict) -> List[Issue]:
    issues = []
    for col, stats in profile["categorical_stats"].items():
        problems = []
        if stats["has_mixed_case"]:
            problems.append("mixed letter casing")
        if stats["has_whitespace"]:
            problems.append("leading/trailing whitespace")
        if problems:
            issues.append(Issue(
                id=f"text_consistency_{col}",
                category="Text Consistency",
                column=col,
                severity="medium",
                title=f"Text inconsistencies in '{col}': {', '.join(problems)}",
                detail=f"Issues detected: {', '.join(problems)}.",
                recommendation=(
                    f"Standardize with: df['{col}'] = df['{col}'].str.strip().str.lower()"
                ),
                reason=(
                    "Inconsistent casing/spacing creates artificial duplicates. "
                    "'Male' and 'male' are treated as separate categories by encoders."
                ),
                expected_impact="Reduces spurious categories; ensures consistent label encoding.",
                tags=["text", "consistency", "encoding"],
            ))
    return issues


def detect_feature_redundancy(profile: dict) -> List[Issue]:
    issues = []
    for pair in profile["correlations"].get("high_corr_pairs", []):
        sev = pair["severity"]
        corr = pair["correlation"]
        issues.append(Issue(
            id=f"corr_{pair['col_a']}_{pair['col_b']}",
            category="Feature Redundancy",
            column=f"{pair['col_a']} ↔ {pair['col_b']}",
            severity=sev,
            title=(f"High correlation between '{pair['col_a']}' and '{pair['col_b']}' "
                   f"(r={corr:.3f})"),
            detail=f"Pearson correlation: {corr:.3f}. Threshold: |r| > 0.80.",
            recommendation=(
                f"Consider dropping '{pair['col_b']}' or applying PCA for this feature group."
            ),
            reason=(
                "Highly correlated features carry nearly identical information. "
                "They inflate VIF in linear models and slow tree-based model training "
                "without improving performance."
            ),
            expected_impact="Reduced multicollinearity; faster training; cleaner feature importance.",
            tags=["correlation", "redundancy", "multicollinearity"],
        ))
    return issues


def detect_leakage_risk(df: pd.DataFrame, profile: dict) -> List[Issue]:
    """Heuristic-based leakage detection."""
    issues = []
    high_risk_keywords = [
        "future", "post", "after", "next", "leaked", "result",
        "final", "outcome", "status_final", "end_date",
    ]
    for col in df.columns:
        lc = col.lower()
        if any(kw in lc for kw in high_risk_keywords):
            issues.append(Issue(
                id=f"leakage_{col}",
                category="Data Leakage Risk",
                column=col,
                severity="high",
                title=f"Potential data leakage risk in '{col}'",
                detail=(f"Column name '{col}' contains keywords suggesting post-event "
                        "or future information."),
                recommendation=(
                    f"Review whether '{col}' could contain information not available "
                    "at prediction time. Remove if confirmed as leaked."
                ),
                reason=(
                    "Features derived from future events or target outcomes cause "
                    "artificially high training performance that does not generalise."
                ),
                expected_impact="Prevents unrealistically optimistic model evaluation.",
                tags=["leakage", "feature_engineering"],
            ))

    # Check for near-perfect predictors of target candidates
    num_df = df.select_dtypes(include=[np.number])
    for target_col in profile.get("target_candidates", []):
        if target_col not in num_df.columns:
            continue
        target = num_df[target_col].dropna()
        for col in num_df.columns:
            if col == target_col:
                continue
            s = num_df[col].dropna()
            min_len = min(len(target), len(s))
            if min_len < 10:
                continue
            try:
                corr = abs(float(np.corrcoef(target[:min_len], s[:min_len])[0, 1]))
            except Exception:
                corr = 0
            if corr > 0.97:
                issues.append(Issue(
                    id=f"leakage_corr_{col}",
                    category="Data Leakage Risk",
                    column=col,
                    severity="critical",
                    title=f"Near-perfect predictor of target: '{col}' (r={corr:.3f})",
                    detail=(f"'{col}' has {corr:.3f} correlation with target '{target_col}'. "
                            "This is suspiciously high."),
                    recommendation=(
                        f"Investigate whether '{col}' is derived from or encodes the target. "
                        "Remove if it represents post-event information."
                    ),
                    reason=(
                        "Features with near-perfect target correlation almost certainly "
                        "contain leaked information, leading to inflated evaluation scores."
                    ),
                    expected_impact="Prevents data leakage; gives realistic model performance estimates.",
                    tags=["leakage", "critical"],
                ))
    return issues
