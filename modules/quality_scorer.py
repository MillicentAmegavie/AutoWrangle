"""
AutoWrangle AI — quality_scorer.py
Calculates a weighted overall Dataset Quality Score (0–100)
and per-component scores with improvement suggestions.
"""

from __future__ import annotations
from typing import List


# Weights for each quality dimension (must sum to 1.0)
COMPONENT_WEIGHTS = {
    "Missing Values":    0.25,
    "Duplicates":        0.12,
    "Outliers":          0.13,
    "Skewness":          0.10,
    "Class Balance":     0.10,
    "Text Consistency":  0.10,
    "Feature Redundancy":0.10,
    "Leakage Risk":      0.10,
}

SEVERITY_PENALTY = {"critical": 30, "high": 15, "medium": 7, "low": 2}


def calculate_quality_score(profile: dict, issues: List[dict]) -> dict:
    """
    Returns:
        overall (int): 0–100 score
        label (str): Excellent / Good / Fair / Poor
        color (str): hex colour for UI
        components (dict): per-dimension scores
        suggestions (list): actionable improvement tips
    """
    component_scores = {
        "Missing Values":     _score_missing(profile),
        "Duplicates":         _score_duplicates(profile),
        "Outliers":           _score_outliers(profile),
        "Skewness":           _score_skewness(profile),
        "Class Balance":      _score_class_balance(profile),
        "Text Consistency":   _score_text_consistency(profile),
        "Feature Redundancy": _score_redundancy(profile),
        "Leakage Risk":       _score_leakage(issues),
    }

    overall = round(
        sum(component_scores[k] * COMPONENT_WEIGHTS[k] for k in component_scores)
    )
    overall = max(0, min(100, overall))

    label, color = _grade(overall)
    suggestions = _generate_suggestions(component_scores, issues)

    return {
        "overall": overall,
        "label": label,
        "color": color,
        "components": component_scores,
        "suggestions": suggestions,
    }


# ── Component scorers ────────────────────────────────────────────────────────

def _score_missing(profile: dict) -> int:
    avg_missing_pct = profile["missing"]["total_missing_pct"]
    # Deduct progressively: 0% missing → 100, 50%+ → 0
    score = max(0, 100 - avg_missing_pct * 2)
    # Extra penalty for columns with >50% missing
    critical_cols = sum(
        1 for v in profile["missing"]["columns_with_missing"].values()
        if v["severity"] == "critical"
    )
    score -= critical_cols * 15
    return max(0, min(100, round(score)))


def _score_duplicates(profile: dict) -> int:
    pct = profile["duplicates"]["duplicate_rows_pct"]
    dup_cols = len(profile["duplicates"].get("duplicate_columns", []))
    score = 100 - pct * 5 - dup_cols * 10
    return max(0, min(100, round(score)))


def _score_outliers(profile: dict) -> int:
    if not profile["numerical_stats"]:
        return 100
    avg_outlier_pct = sum(
        v["outliers_iqr_pct"] for v in profile["numerical_stats"].values()
    ) / len(profile["numerical_stats"])
    score = 100 - avg_outlier_pct * 3
    return max(0, min(100, round(score)))


def _score_skewness(profile: dict) -> int:
    if not profile["skewness"]:
        return 100
    high_skew = sum(1 for v in profile["skewness"].values() if v["severity"] == "high")
    med_skew = sum(1 for v in profile["skewness"].values() if v["severity"] == "medium")
    total = len(profile["skewness"])
    score = 100 - (high_skew / total * 60) - (med_skew / total * 30)
    return max(0, min(100, round(score)))


def _score_class_balance(profile: dict) -> int:
    if not profile["class_balance"]:
        return 100
    worst_ratio = max(
        (v["imbalance_ratio"] for v in profile["class_balance"].values()), default=1
    )
    if worst_ratio <= 1.5:
        return 100
    score = max(0, 100 - (worst_ratio - 1.5) * 8)
    return max(0, min(100, round(score)))


def _score_text_consistency(profile: dict) -> int:
    if not profile["categorical_stats"]:
        return 100
    bad_cols = sum(
        1 for v in profile["categorical_stats"].values()
        if v["has_mixed_case"] or v["has_whitespace"]
    )
    total_cat = len(profile["categorical_stats"])
    score = 100 - (bad_cols / max(total_cat, 1)) * 60
    return max(0, min(100, round(score)))


def _score_redundancy(profile: dict) -> int:
    pairs = profile["correlations"].get("high_corr_pairs", [])
    score = max(0, 100 - len(pairs) * 20)
    return max(0, min(100, round(score)))


def _score_leakage(issues: List[dict]) -> int:
    leakage_issues = [i for i in issues if i["category"] == "Data Leakage Risk"]
    critical = sum(1 for i in leakage_issues if i["severity"] == "critical")
    high = sum(1 for i in leakage_issues if i["severity"] == "high")
    score = 100 - critical * 40 - high * 20
    return max(0, min(100, round(score)))


# ── Helpers ──────────────────────────────────────────────────────────────────

def _grade(score: int) -> tuple[str, str]:
    if score >= 85:
        return "Excellent", "#10b981"
    if score >= 70:
        return "Good", "#3b82f6"
    if score >= 50:
        return "Fair", "#f59e0b"
    return "Poor", "#ef4444"


def _generate_suggestions(component_scores: dict, issues: List[dict]) -> list:
    suggestions = []
    for component, score in sorted(component_scores.items(), key=lambda x: x[1]):
        if score >= 80:
            continue
        related = [i for i in issues if _issue_maps_to_component(i, component)]
        if related:
            top = related[0]
            suggestions.append({
                "component": component,
                "current_score": score,
                "potential_gain": min(100 - score, 20),
                "action": top["recommendation"],
                "priority": "high" if score < 50 else "medium",
            })
    return suggestions[:6]  # Top 6 improvement opportunities


def _issue_maps_to_component(issue: dict, component: str) -> bool:
    mapping = {
        "Missing Values": "Missing Values",
        "Duplicates": "Duplicates",
        "Outliers": "Outliers",
        "Skewness": "Skewness",
        "Class Imbalance": "Class Balance",
        "Text Consistency": "Text Consistency",
        "Feature Redundancy": "Feature Redundancy",
        "Encoding Issues": "Feature Redundancy",
        "Data Leakage Risk": "Leakage Risk",
    }
    return mapping.get(issue["category"], "") == component
