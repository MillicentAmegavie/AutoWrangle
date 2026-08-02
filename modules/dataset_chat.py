"""
AutoWrangle AI — dataset_chat.py
Builds the system prompt context and calls the Anthropic API
for natural language dataset Q&A.
"""

from __future__ import annotations
from typing import List
import anthropic


def build_system_prompt(profile: dict, issues: List[dict], quality_score: dict) -> str:
    """Construct a rich system prompt from the dataset analysis results."""
    n_rows = profile["shape"]["rows"]
    n_cols = profile["shape"]["cols"]
    fname = profile.get("filename", "dataset")
    score = quality_score["overall"]
    label = quality_score["label"]

    col_types = ", ".join(
        f"{col} ({t})" for col, t in profile["inferred_types"].items()
    )

    missing_summary = "; ".join(
        f"{col}: {info['pct']}% missing"
        for col, info in profile["missing"]["columns_with_missing"].items()
    ) or "None"

    top_issues = "; ".join(
        f"[{i['severity'].upper()}] {i['title']}"
        for i in issues[:8]
    ) or "None detected"

    score_breakdown = "\n".join(
        f"  - {k}: {v}/100"
        for k, v in quality_score["components"].items()
    )

    high_corr = "; ".join(
        f"{p['col_a']} ↔ {p['col_b']} (r={p['correlation']})"
        for p in profile["correlations"].get("high_corr_pairs", [])[:5]
    ) or "None"

    targets = ", ".join(profile.get("target_candidates", [])) or "None detected"

    dup_info = (
        f"{profile['duplicates']['duplicate_rows']:,} duplicate rows "
        f"({profile['duplicates']['duplicate_rows_pct']}%)"
    )

    return f"""\
You are AutoWrangle AI, an expert data scientist assistant embedded in a data quality platform.
You have just finished a comprehensive automated analysis of the user's dataset. Use this data to answer questions accurately and specifically.

=== DATASET OVERVIEW ===
File     : {fname}
Rows     : {n_rows:,}
Columns  : {n_cols}
Memory   : {profile['memory_usage']['total_mb']:.2f} MB

=== QUALITY SCORE: {score}/100 ({label}) ===
{score_breakdown}

=== COLUMNS & TYPES ===
{col_types}

=== MISSING VALUES ===
{missing_summary}

=== DUPLICATES ===
{dup_info}

=== TOP ISSUES ===
{top_issues}

=== HIGH CORRELATIONS ===
{high_corr}

=== TARGET CANDIDATES ===
{targets}

=== INSTRUCTIONS ===
- Answer concisely and specifically — reference column names, percentages, and scores from the analysis above.
- Use bullet points for lists; keep responses under 250 words unless a detailed explanation is requested.
- If the user asks about ML readiness, use the quality score and top issues to give a balanced answer.
- If the user asks what to do first, prioritise critical and high severity issues.
- Never make up statistics — only use the numbers provided in this context.
- If something is not in the context, say so honestly.
- Be encouraging but honest about data quality problems.
"""


def chat_with_dataset(
    user_message: str,
    chat_history: List[dict],
    system_prompt: str,
    api_key: str,
) -> str:
    """
    Send a user message to Claude and return the assistant reply.
    chat_history is a list of {role, content} dicts (alternating user/assistant).
    """
    client = anthropic.Anthropic(api_key=api_key)

    messages = chat_history + [{"role": "user", "content": user_message}]

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=600,
        system=system_prompt,
        messages=messages,
    )

    return response.content[0].text
