"""
AutoWrangle AI — profiler.py
Generates a comprehensive statistical profile of a dataset.
"""

import pandas as pd
import numpy as np
from scipy import stats as scipy_stats


def profile_dataset(df: pd.DataFrame) -> dict:
    """
    Main entry point. Returns a full profile dictionary covering
    shape, types, missing values, statistics, cardinality, and correlations.
    """
    profile = {}

    profile["shape"] = {"rows": int(df.shape[0]), "cols": int(df.shape[1])}
    profile["columns"] = list(df.columns)
    profile["dtypes"] = {col: str(df[col].dtype) for col in df.columns}
    profile["inferred_types"] = _infer_semantic_types(df)
    profile["missing"] = _compute_missing(df)
    profile["duplicates"] = _compute_duplicates(df)
    profile["cardinality"] = _compute_cardinality(df)
    profile["numerical_stats"] = _compute_numerical_stats(df)
    profile["categorical_stats"] = _compute_categorical_stats(df)
    profile["skewness"] = _compute_skewness(df)
    profile["correlations"] = _compute_correlations(df)
    profile["class_balance"] = _compute_class_balance(df)
    profile["target_candidates"] = _detect_target_candidates(df)
    profile["memory_usage"] = _compute_memory(df)

    return profile


# ── Helpers ─────────────────────────────────────────────────────────────────

def _infer_semantic_types(df: pd.DataFrame) -> dict:
    """Classify each column as numerical, categorical, boolean, datetime, or id."""
    types = {}
    for col in df.columns:
        s = df[col].dropna()
        if pd.api.types.is_bool_dtype(s):
            types[col] = "boolean"
        elif pd.api.types.is_datetime64_any_dtype(s):
            types[col] = "datetime"
        elif pd.api.types.is_numeric_dtype(s):
            # Treat very-low-cardinality integers as categorical
            if s.nunique() <= 10 and pd.api.types.is_integer_dtype(s):
                types[col] = "categorical_int"
            else:
                types[col] = "numerical"
        else:
            types[col] = "categorical"
    return types


def _compute_missing(df: pd.DataFrame) -> dict:
    """Per-column and total missing value statistics."""
    total_cells = df.shape[0] * df.shape[1]
    missing_per_col = df.isnull().sum()
    missing_pct = (missing_per_col / len(df) * 100).round(2)

    columns_with_missing = {
        col: {
            "count": int(missing_per_col[col]),
            "pct": float(missing_pct[col]),
            "severity": _missing_severity(float(missing_pct[col])),
        }
        for col in df.columns
        if missing_per_col[col] > 0
    }

    return {
        "total_missing_cells": int(missing_per_col.sum()),
        "total_missing_pct": round(missing_per_col.sum() / total_cells * 100, 2),
        "columns_with_missing": columns_with_missing,
        "complete_columns": int((missing_per_col == 0).sum()),
    }


def _missing_severity(pct: float) -> str:
    if pct > 50:
        return "critical"
    if pct > 20:
        return "high"
    if pct > 5:
        return "medium"
    return "low"


def _compute_duplicates(df: pd.DataFrame) -> dict:
    dup_rows = int(df.duplicated().sum())
    dup_cols = _find_duplicate_columns(df)
    return {
        "duplicate_rows": dup_rows,
        "duplicate_rows_pct": round(dup_rows / len(df) * 100, 2),
        "duplicate_columns": dup_cols,
    }


def _find_duplicate_columns(df: pd.DataFrame) -> list:
    """Return list of (col_a, col_b) pairs that are identical."""
    dupes = []
    cols = list(df.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            if df[cols[i]].equals(df[cols[j]]):
                dupes.append((cols[i], cols[j]))
    return dupes


def _compute_cardinality(df: pd.DataFrame) -> dict:
    return {
        col: {
            "unique": int(df[col].nunique()),
            "cardinality_ratio": round(df[col].nunique() / len(df), 4),
        }
        for col in df.columns
    }


def _compute_numerical_stats(df: pd.DataFrame) -> dict:
    num_df = df.select_dtypes(include=[np.number])
    result = {}
    for col in num_df.columns:
        s = num_df[col].dropna()
        if len(s) == 0:
            continue
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        outlier_mask = (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)
        outlier_z = (np.abs(scipy_stats.zscore(s)) > 3)
        result[col] = {
            "mean": round(float(s.mean()), 4),
            "median": round(float(s.median()), 4),
            "std": round(float(s.std()), 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "outliers_iqr": int(outlier_mask.sum()),
            "outliers_iqr_pct": round(outlier_mask.sum() / len(s) * 100, 2),
            "outliers_zscore": int(outlier_z.sum()),
            "outliers_zscore_pct": round(outlier_z.sum() / len(s) * 100, 2),
            "zeros": int((s == 0).sum()),
            "negatives": int((s < 0).sum()),
        }
    return result


def _compute_categorical_stats(df: pd.DataFrame) -> dict:
    cat_df = df.select_dtypes(include=["object", "category"])
    result = {}
    for col in cat_df.columns:
        s = cat_df[col].dropna()
        freq = s.value_counts()
        result[col] = {
            "top_values": freq.head(10).to_dict(),
            "unique_count": int(s.nunique()),
            "most_frequent": str(freq.index[0]) if len(freq) > 0 else None,
            "most_frequent_pct": round(freq.iloc[0] / len(s) * 100, 2) if len(freq) > 0 else 0,
            "has_mixed_case": _check_mixed_case(s),
            "has_whitespace": bool(s.str.startswith(" ").any() or s.str.endswith(" ").any()),
        }
    return result


def _check_mixed_case(series: pd.Series) -> bool:
    sample = series.dropna().astype(str).head(200)
    has_lower = sample.str.lower().ne(sample).any()
    has_upper = sample.str.upper().ne(sample).any()
    return bool(has_lower and has_upper)


def _compute_skewness(df: pd.DataFrame) -> dict:
    num_df = df.select_dtypes(include=[np.number])
    result = {}
    for col in num_df.columns:
        s = num_df[col].dropna()
        if len(s) < 3:
            continue
        skew = float(s.skew())
        result[col] = {
            "skewness": round(skew, 4),
            "severity": "high" if abs(skew) > 2 else "medium" if abs(skew) > 1 else "low",
            "direction": "right" if skew > 0 else "left",
        }
    return result


def _compute_correlations(df: pd.DataFrame) -> dict:
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] < 2:
        return {"matrix": {}, "high_corr_pairs": []}
    corr = num_df.corr(method="pearson").round(3)
    # Find high-correlation pairs
    pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr.iloc[i, j])
            if abs(val) > 0.8:
                pairs.append({
                    "col_a": cols[i],
                    "col_b": cols[j],
                    "correlation": val,
                    "severity": "high" if abs(val) > 0.95 else "medium",
                })
    return {
        "matrix": corr.to_dict(),
        "high_corr_pairs": sorted(pairs, key=lambda x: abs(x["correlation"]), reverse=True),
    }


def _compute_class_balance(df: pd.DataFrame) -> dict:
    """Look for binary/low-cardinality columns that may be classification targets."""
    candidates = {}
    for col in df.columns:
        s = df[col].dropna()
        n_unique = s.nunique()
        if 2 <= n_unique <= 20:
            freq = s.value_counts(normalize=True).round(4)
            ratio = freq.max() / freq.min() if freq.min() > 0 else float("inf")
            candidates[col] = {
                "distribution": freq.to_dict(),
                "imbalance_ratio": round(float(ratio), 2),
                "is_imbalanced": ratio > 3,
                "severity": "critical" if ratio > 10 else "high" if ratio > 5 else "medium" if ratio > 3 else "low",
            }
    return candidates


def _detect_target_candidates(df: pd.DataFrame) -> list:
    keywords = ["target", "label", "class", "survived", "churn", "fraud",
                "price", "revenue", "outcome", "result", "y", "output"]
    found = []
    for col in df.columns:
        if any(kw in col.lower() for kw in keywords):
            found.append(col)
    return found


def _compute_memory(df: pd.DataFrame) -> dict:
    mem_bytes = df.memory_usage(deep=True).sum()
    return {
        "total_bytes": int(mem_bytes),
        "total_kb": round(mem_bytes / 1024, 2),
        "total_mb": round(mem_bytes / 1024 / 1024, 2),
    }
