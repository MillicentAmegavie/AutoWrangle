"""
AutoWrangle AI — app.py
Main Streamlit application entry point.
"""

import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import streamlit as st

# ── Module path ───────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from modules.profiler import profile_dataset
from modules.detectors import detect_all_issues
from modules.quality_scorer import calculate_quality_score
from modules.recommender import generate_recommendations
from modules.pipeline_generator import generate_pipeline
from modules.code_generator import generate_code
from modules.dataset_chat import build_system_prompt, chat_with_dataset

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AutoWrangle Profiler",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* Global background */
  .stApp { background-color: #0a0e1a; color: #e8edf8; }
  .stApp > header { background: transparent; }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #2a3550;
  }
  section[data-testid="stSidebar"] .stRadio label { color: #8fa3cc; font-size: 14px; }
  section[data-testid="stSidebar"] .stRadio label:hover { color: #e8edf8; }

  /* Cards */
  .aw-card {
    background: #111827;
    border: 1px solid #2a3550;
    border-radius: 10px;
    padding: 18px 20px;
    margin-bottom: 14px;
  }
  .aw-card-title {
    font-size: 12px;
    font-weight: 700;
    color: #4a5a80;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    margin-bottom: 14px;
  }

  /* Metric tiles */
  .aw-metric {
    background: #1a2235;
    border: 1px solid #2a3550;
    border-radius: 8px;
    padding: 14px 16px;
    text-align: left;
  }
  .aw-metric-label { font-size: 11px; color: #4a5a80; text-transform: uppercase; letter-spacing: 0.5px; }
  .aw-metric-value { font-size: 26px; font-weight: 700; color: #e8edf8; line-height: 1.1; margin-top: 4px; }
  .aw-metric-sub { font-size: 11px; color: #8fa3cc; margin-top: 3px; }

  /* Severity badges */
  .sev-critical { background: rgba(239,68,68,.15); color: #ef4444; padding: 2px 9px; border-radius: 4px; font-size: 11px; font-weight: 700; }
  .sev-high     { background: rgba(245,158,11,.15); color: #f59e0b; padding: 2px 9px; border-radius: 4px; font-size: 11px; font-weight: 700; }
  .sev-medium   { background: rgba(59,130,246,.15);  color: #60a5fa; padding: 2px 9px; border-radius: 4px; font-size: 11px; font-weight: 700; }
  .sev-low      { background: rgba(16,185,129,.15);  color: #34d399; padding: 2px 9px; border-radius: 4px; font-size: 11px; font-weight: 700; }

  /* Issue cards */
  .issue-card {
    background: #1a2235;
    border-left: 3px solid #2a3550;
    border-radius: 6px;
    padding: 12px 16px;
    margin-bottom: 10px;
  }
  .issue-card.critical { border-left-color: #ef4444; }
  .issue-card.high     { border-left-color: #f59e0b; }
  .issue-card.medium   { border-left-color: #60a5fa; }
  .issue-card.low      { border-left-color: #34d399; }

  /* Recommendation cards */
  .rec-card {
    background: #1a2235;
    border: 1px solid #2a3550;
    border-radius: 8px;
    padding: 16px;
    margin-bottom: 12px;
  }
  .rec-why {
    background: #111827;
    border-left: 3px solid #4f8ef7;
    padding: 8px 12px;
    border-radius: 0 6px 6px 0;
    font-size: 12px;
    color: #8fa3cc;
    margin-top: 10px;
  }
  .rec-impact {
    color: #10b981;
    font-size: 12px;
    margin-top: 6px;
  }

  /* Pipeline steps */
  .pipeline-step {
    display: flex;
    gap: 14px;
    align-items: flex-start;
    padding: 12px 0;
    border-bottom: 1px solid #2a3550;
  }
  .step-num {
    width: 30px; height: 30px;
    border-radius: 50%;
    background: #4f8ef7;
    color: white;
    display: flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 13px;
    flex-shrink: 0;
  }

  /* Chat */
  .chat-user {
    background: #4f8ef7;
    color: white;
    padding: 10px 14px;
    border-radius: 12px 12px 4px 12px;
    margin-bottom: 8px;
    max-width: 75%;
    margin-left: auto;
    font-size: 13px;
    line-height: 1.5;
  }
  .chat-ai {
    background: #1a2235;
    border: 1px solid #2a3550;
    color: #e8edf8;
    padding: 10px 14px;
    border-radius: 12px 12px 12px 4px;
    margin-bottom: 8px;
    max-width: 80%;
    font-size: 13px;
    line-height: 1.6;
  }

  /* Quality score gauge text */
  .score-label {
    font-size: 38px;
    font-weight: 800;
    line-height: 1;
  }
  .score-grade {
    font-size: 14px;
    color: #8fa3cc;
    margin-top: 4px;
  }

  /* Streamlit overrides */
  .stSelectbox label, .stTextInput label, .stFileUploader label { color: #8fa3cc !important; }
  .stButton > button {
    background: #4f8ef7;
    color: white;
    border: none;
    border-radius: 7px;
    font-weight: 600;
  }
  .stButton > button:hover { background: #3b7ef0; }
  div[data-testid="stExpander"] { background: #111827; border: 1px solid #2a3550; border-radius: 8px; }
  .stDataFrame { background: #111827; }
  hr { border-color: #2a3550; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ═══════════════════════════════════════════════════════════════════════════════
for key, default in [
    ("df", None), ("profile", None), ("issues", None),
    ("recommendations", None), ("pipeline", None), ("code", None),
    ("quality_score", None), ("chat_history", []), ("filename", ""),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
SEV_COLOR = {"critical": "#ef4444", "high": "#f59e0b", "medium": "#60a5fa", "low": "#34d399"}


def run_analysis(df: pd.DataFrame, filename: str):
    """Run full analysis pipeline and store results in session state."""
    with st.spinner("🔬 Profiling dataset…"):
        profile = profile_dataset(df)
        profile["filename"] = filename

    with st.spinner("🛡️ Detecting quality issues…"):
        issues = detect_all_issues(df, profile)

    with st.spinner("🎯 Calculating quality score…"):
        quality_score = calculate_quality_score(profile, issues)
        profile["quality_score"] = quality_score["overall"]

    with st.spinner("💡 Generating recommendations…"):
        recommendations = generate_recommendations(issues, profile)

    with st.spinner("⚙️ Building preprocessing pipeline…"):
        pipeline = generate_pipeline(issues, profile)

    with st.spinner("💻 Generating Python code…"):
        code = generate_code(profile, issues, pipeline)

    st.session_state.update(
        df=df, profile=profile, issues=issues,
        recommendations=recommendations, pipeline=pipeline,
        code=code, quality_score=quality_score,
        filename=filename, chat_history=[],
    )


def sev_badge(sev: str) -> str:
    return f'<span class="sev-{sev}">{sev.upper()}</span>'


def load_sample(name: str):
    path = Path(__file__).parent / "sample_data" / f"{name}.csv"
    if path.exists():
        df = pd.read_csv(path)
        run_analysis(df, f"{name}.csv")
    else:
        st.error(f"Sample file not found: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:10px;padding:8px 0 16px">
      <div style="width:36px;height:36px;background:linear-gradient(135deg,#4f8ef7,#7c3aed);
                  border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:18px">⚡</div>
      <div>
        <div style="font-size:16px;font-weight:700;color:#e8edf8">Millies AutoWrangle Profiler</div>
        <div style="font-size:11px;color:#4a5a80">Data Quality Platform v2.1</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Upload
    st.markdown("**📂 Upload Dataset**")
    uploaded = st.file_uploader(
        "CSV, Excel, or Parquet",
        type=["csv", "xlsx", "xls", "parquet"],
        label_visibility="collapsed",
    )
    if uploaded:
        try:
            ext = Path(uploaded.name).suffix.lower()
            if ext == ".csv":
                df = pd.read_csv(uploaded)
            elif ext in (".xlsx", ".xls"):
                df = pd.read_excel(uploaded)
            elif ext == ".parquet":
                df = pd.read_parquet(uploaded)
            else:
                st.error("Unsupported format.")
                df = None
            if df is not None:
                run_analysis(df, uploaded.name)
                st.success(f"✅ {uploaded.name} loaded")
        except Exception as e:
            st.error(f"Error: {e}")

    st.divider()

    # Sample datasets
    st.markdown("**🧪 Sample Datasets**")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🚢 Titanic"):   load_sample("titanic")
        if st.button("📊 Sales"):     load_sample("sales")
    with col2:
        if st.button("🏠 Housing"):   load_sample("housing")
        if st.button("💳 Credit"):    load_sample("credit")

    st.divider()

    # Navigation
    st.markdown("**🗂️ Navigation**")
    page = st.radio(
        "page",
        ["🏠 Overview", "🔬 Data Profiler", "🛡️ Quality Issues",
         "💡 Recommendations", "⚙️ Pipeline", "💻 Code Generator",
         "🤖 Dataset Chat", "📄 Export Reports"],
        label_visibility="collapsed",
    )

    # API key
    st.divider()
    st.markdown("**🔑 Anthropic API Key** *(for Chat)*")
    api_key = st.text_input("API Key", type="password", label_visibility="collapsed",
                             placeholder="sk-ant-…")

    # Status
    if st.session_state.profile:
        qs = st.session_state.quality_score
        color = qs["color"]
        st.divider()
        st.markdown(f"""
        <div style="background:#1a2235;border:1px solid #2a3550;border-radius:8px;padding:12px">
          <div style="font-size:11px;color:#4a5a80;margin-bottom:6px">CURRENT DATASET</div>
          <div style="font-size:13px;font-weight:600;color:#e8edf8;margin-bottom:4px">
            {st.session_state.filename}
          </div>
          <div style="font-size:12px;color:#8fa3cc">
            {st.session_state.profile['shape']['rows']:,} rows × {st.session_state.profile['shape']['cols']} cols
          </div>
          <div style="margin-top:10px;display:flex;align-items:center;gap:8px">
            <div style="font-size:22px;font-weight:800;color:{color}">{qs['overall']}</div>
            <div>
              <div style="font-size:11px;color:{color};font-weight:600">{qs['label']}</div>
              <div style="font-size:10px;color:#4a5a80">Quality Score</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# NO DATA STATE
# ═══════════════════════════════════════════════════════════════════════════════
def no_data_placeholder(icon: str, message: str):
    st.markdown(f"""
    <div style="text-align:center;padding:80px 20px;color:#4a5a80">
      <div style="font-size:52px;margin-bottom:16px;opacity:.4">{icon}</div>
      <div style="font-size:16px;color:#8fa3cc;margin-bottom:8px">{message}</div>
      <div style="font-size:13px">Upload a CSV/Excel/Parquet file or load a sample dataset from the sidebar.</div>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.markdown("## 🏠 Overview")

    if not st.session_state.profile:
        no_data_placeholder("📊", "No dataset loaded")
        st.stop()

    profile = st.session_state.profile
    qs = st.session_state.quality_score
    issues = st.session_state.issues

    # ── Top metrics ───────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    metrics = [
        (c1, "Rows", f"{profile['shape']['rows']:,}", f"{profile['memory_usage']['total_mb']:.1f} MB"),
        (c2, "Columns", profile["shape"]["cols"], f"{len([t for t in profile['inferred_types'].values() if t=='numerical'])} numerical"),
        (c3, "Missing Cells", f"{profile['missing']['total_missing_cells']:,}", f"{profile['missing']['total_missing_pct']}% of data"),
        (c4, "Duplicate Rows", f"{profile['duplicates']['duplicate_rows']:,}", f"{profile['duplicates']['duplicate_rows_pct']}%"),
        (c5, "Issues Found", len(issues), f"{len([i for i in issues if i['severity'] in ('critical','high')])} critical/high"),
    ]
    for col, label, value, sub in metrics:
        with col:
            st.markdown(f"""
            <div class="aw-metric">
              <div class="aw-metric-label">{label}</div>
              <div class="aw-metric-value">{value}</div>
              <div class="aw-metric-sub">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Quality score + Component breakdown ───────────────────────────────────
    col_score, col_components, col_insights = st.columns([1, 2, 2])

    with col_score:
        score = qs["overall"]
        color = qs["color"]
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score,
            domain={"x": [0, 1], "y": [0, 1]},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#4a5a80"},
                "bar": {"color": color},
                "bgcolor": "#1a2235",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 50], "color": "rgba(239,68,68,.12)"},
                    {"range": [50, 70], "color": "rgba(245,158,11,.12)"},
                    {"range": [70, 85], "color": "rgba(59,130,246,.12)"},
                    {"range": [85, 100], "color": "rgba(16,185,129,.12)"},
                ],
            },
            number={"font": {"color": color, "size": 44}, "suffix": ""},
            title={"text": f"Quality Score<br><span style='font-size:14px;color:{color}'>{qs['label']}</span>",
                   "font": {"color": "#8fa3cc", "size": 13}},
        ))
        fig.update_layout(
            height=220, margin=dict(t=30, b=0, l=20, r=20),
            paper_bgcolor="rgba(0,0,0,0)", font_color="#e8edf8",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_components:
        comp = qs["components"]
        comp_df = pd.DataFrame({"Component": list(comp.keys()), "Score": list(comp.values())})
        fig2 = px.bar(
            comp_df, x="Score", y="Component", orientation="h",
            color="Score", color_continuous_scale=[(0, "#ef4444"), (0.5, "#f59e0b"), (1, "#10b981")],
            range_color=[0, 100], text="Score",
        )
        fig2.update_traces(textposition="inside", textfont_size=11)
        fig2.update_layout(
            height=240, margin=dict(t=8, b=0, l=0, r=0),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#8fa3cc", coloraxis_showscale=False,
            xaxis=dict(range=[0, 100], gridcolor="#2a3550", tickfont_color="#4a5a80"),
            yaxis=dict(gridcolor="#2a3550"),
        )
        st.plotly_chart(fig2, use_container_width=True)

    with col_insights:
        st.markdown("**⚡ Key Insights**")
        critical = [i for i in issues if i["severity"] == "critical"]
        high = [i for i in issues if i["severity"] == "high"]
        for insight in (critical + high)[:5]:
            icon = {"Missing Values": "❓", "Duplicates": "🔁", "Outliers": "📊",
                    "Class Imbalance": "⚖️", "Data Leakage Risk": "🚨"}.get(insight["category"], "⚠️")
            st.markdown(f"""
            <div style="display:flex;gap:8px;padding:6px 0;border-bottom:1px solid #2a3550;
                        font-size:12px;color:#8fa3cc">
              <span>{icon}</span>
              <span>{insight['title']}</span>
            </div>
            """, unsafe_allow_html=True)
        if not critical and not high:
            st.markdown('<div style="color:#10b981;padding:8px 0">✅ No critical or high issues detected</div>',
                        unsafe_allow_html=True)

    # ── Column summary table ──────────────────────────────────────────────────
    st.divider()
    st.markdown("**📋 Column Summary**")
    rows = []
    for col in profile["columns"]:
        t = profile["inferred_types"].get(col, "—")
        miss = profile["missing"]["columns_with_missing"].get(col, {})
        card = profile["cardinality"].get(col, {})
        num = profile["numerical_stats"].get(col, {})
        skew = profile["skewness"].get(col, {})
        rows.append({
            "Column": col,
            "Type": t,
            "Missing %": f"{miss.get('pct', 0)}%",
            "Unique": card.get("unique", "—"),
            "Mean": round(num["mean"], 3) if num.get("mean") is not None else "—",
            "Std": round(num["std"], 3) if num.get("std") is not None else "—",
            "Skewness": skew.get("skewness", "—"),
            "Outliers %": f"{num.get('outliers_iqr_pct', '—')}%" if num else "—",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ── Feature type donut ────────────────────────────────────────────────────
    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**🔢 Feature Types**")
        type_counts = pd.Series(profile["inferred_types"]).value_counts()
        fig3 = px.pie(
            values=type_counts.values,
            names=type_counts.index,
            hole=0.55,
            color_discrete_sequence=["#4f8ef7", "#7c3aed", "#10b981", "#f59e0b"],
        )
        fig3.update_layout(
            height=200, margin=dict(t=0, b=0, l=0, r=0),
            paper_bgcolor="rgba(0,0,0,0)", font_color="#8fa3cc",
            legend=dict(font_color="#8fa3cc"),
        )
        st.plotly_chart(fig3, use_container_width=True)

    with col_b:
        st.markdown("**📊 Issue Severity Distribution**")
        sev_counts = {"Critical": 0, "High": 0, "Medium": 0, "Low": 0}
        for i in issues:
            sev_counts[i["severity"].capitalize()] += 1
        fig4 = px.bar(
            x=list(sev_counts.keys()), y=list(sev_counts.values()),
            color=list(sev_counts.keys()),
            color_discrete_map={"Critical": "#ef4444", "High": "#f59e0b", "Medium": "#60a5fa", "Low": "#34d399"},
        )
        fig4.update_layout(
            height=200, margin=dict(t=0, b=0, l=0, r=0),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#8fa3cc", showlegend=False,
            yaxis=dict(gridcolor="#2a3550"),
            xaxis=dict(gridcolor="#2a3550"),
        )
        st.plotly_chart(fig4, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DATA PROFILER
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔬 Data Profiler":
    st.markdown("## 🔬 Data Profiler")

    if not st.session_state.profile:
        no_data_placeholder("🔬", "No dataset loaded")
        st.stop()

    profile = st.session_state.profile
    df = st.session_state.df

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["📊 Summary Stats", "📈 Distributions", "🔗 Correlations", "❓ Missing Values", "📋 Raw Sample"]
    )

    with tab1:
        st.markdown("**Dataset Info**")
        info_cols = st.columns(4)
        for i, (k, v) in enumerate([
            ("Rows", f"{profile['shape']['rows']:,}"),
            ("Columns", profile["shape"]["cols"]),
            ("Memory", f"{profile['memory_usage']['total_mb']:.2f} MB"),
            ("Duplicates", f"{profile['duplicates']['duplicate_rows']:,} ({profile['duplicates']['duplicate_rows_pct']}%)"),
        ]):
            with info_cols[i]:
                st.markdown(f'<div class="aw-metric"><div class="aw-metric-label">{k}</div><div class="aw-metric-value">{v}</div></div>',
                            unsafe_allow_html=True)

        st.markdown("<br>**Numerical Statistics**", unsafe_allow_html=True)
        if profile["numerical_stats"]:
            num_rows = []
            for col, s in profile["numerical_stats"].items():
                num_rows.append({
                    "Column": col,
                    "Mean": s["mean"], "Median": s["median"], "Std": s["std"],
                    "Min": s["min"], "Max": s["max"],
                    "Q1": s["q1"], "Q3": s["q3"], "IQR": s["iqr"],
                    "Skewness": profile["skewness"].get(col, {}).get("skewness", "—"),
                    "Outliers (IQR)": f"{s['outliers_iqr_pct']}%",
                })
            st.dataframe(pd.DataFrame(num_rows), use_container_width=True, hide_index=True)

        st.markdown("<br>**Categorical Statistics**", unsafe_allow_html=True)
        if profile["categorical_stats"]:
            cat_rows = []
            for col, s in profile["categorical_stats"].items():
                top = list(s["top_values"].items())
                cat_rows.append({
                    "Column": col,
                    "Unique Values": s["unique_count"],
                    "Most Frequent": s["most_frequent"],
                    "Most Freq %": f"{s['most_frequent_pct']}%",
                    "Mixed Case": "⚠️ Yes" if s["has_mixed_case"] else "✅ No",
                    "Whitespace": "⚠️ Yes" if s["has_whitespace"] else "✅ No",
                    "Top 2nd": top[1][0] if len(top) > 1 else "—",
                    "Top 3rd": top[2][0] if len(top) > 2 else "—",
                })
            st.dataframe(pd.DataFrame(cat_rows), use_container_width=True, hide_index=True)

    with tab2:
        cat_cols = [c for c, t in profile["inferred_types"].items() if t == "categorical"]
        num_cols = [c for c, t in profile["inferred_types"].items() if t == "numerical"]

        if num_cols:
            st.markdown("**Numerical Distributions**")
            sel_num = st.selectbox("Select numerical column", num_cols)
            if sel_num and df is not None:
                col_data = df[sel_num].dropna()
                fig = go.Figure()
                fig.add_trace(go.Histogram(
                    x=col_data, nbinsx=40, name=sel_num,
                    marker_color="#4f8ef7", opacity=0.8,
                ))
                fig.update_layout(
                    height=300, paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)", font_color="#8fa3cc",
                    xaxis=dict(gridcolor="#2a3550"), yaxis=dict(gridcolor="#2a3550"),
                    title=f"Distribution of {sel_num}",
                )
                st.plotly_chart(fig, use_container_width=True)

        if cat_cols:
            st.markdown("**Categorical Value Counts**")
            sel_cat = st.selectbox("Select categorical column", cat_cols)
            if sel_cat and df is not None:
                vc = df[sel_cat].value_counts().head(20)
                fig2 = px.bar(
                    x=vc.values, y=vc.index.astype(str), orientation="h",
                    color=vc.values,
                    color_continuous_scale=["#1e3a5f", "#4f8ef7"],
                    labels={"x": "Count", "y": sel_cat},
                )
                fig2.update_layout(
                    height=400, paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)", font_color="#8fa3cc",
                    xaxis=dict(gridcolor="#2a3550"), yaxis=dict(gridcolor="#2a3550"),
                    coloraxis_showscale=False,
                )
                st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        corr = profile["correlations"]
        if corr["matrix"]:
            corr_df = pd.DataFrame(corr["matrix"])
            common = [c for c in corr_df.columns if c in corr_df.index]
            corr_df = corr_df.loc[common, common]

            fig_hm = px.imshow(
                corr_df,
                color_continuous_scale="RdBu_r",
                zmin=-1, zmax=1,
                text_auto=".2f",
                aspect="auto",
            )
            fig_hm.update_layout(
                height=max(400, len(common) * 42),
                paper_bgcolor="rgba(0,0,0,0)", font_color="#8fa3cc",
                coloraxis_colorbar=dict(tickfont_color="#8fa3cc"),
                title="Pearson Correlation Matrix",
            )
            st.plotly_chart(fig_hm, use_container_width=True)

            if corr["high_corr_pairs"]:
                st.markdown("**High Correlation Pairs (|r| > 0.80)**")
                hc_rows = [{"Col A": p["col_a"], "Col B": p["col_b"],
                            "Pearson r": p["correlation"], "Severity": p["severity"]}
                           for p in corr["high_corr_pairs"]]
                st.dataframe(pd.DataFrame(hc_rows), use_container_width=True, hide_index=True)
        else:
            st.info("Not enough numerical columns for correlation analysis.")

    with tab4:
        miss = profile["missing"]
        if miss["columns_with_missing"]:
            miss_data = [(col, info["pct"], info["count"], info["severity"])
                         for col, info in miss["columns_with_missing"].items()]
            miss_df = pd.DataFrame(miss_data, columns=["Column", "Missing %", "Missing Count", "Severity"])
            miss_df = miss_df.sort_values("Missing %", ascending=False)

            fig_miss = px.bar(
                miss_df, x="Missing %", y="Column", orientation="h",
                color="Missing %",
                color_continuous_scale=[(0, "#34d399"), (0.25, "#60a5fa"), (0.5, "#f59e0b"), (1, "#ef4444")],
                range_color=[0, 100],
                text="Missing %",
            )
            fig_miss.update_traces(texttemplate="%{text:.1f}%", textposition="inside")
            fig_miss.update_layout(
                height=max(300, len(miss_df) * 35),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#8fa3cc", coloraxis_showscale=False,
                xaxis=dict(range=[0, 100], gridcolor="#2a3550"),
                yaxis=dict(gridcolor="#2a3550"),
            )
            st.plotly_chart(fig_miss, use_container_width=True)
            st.dataframe(miss_df, use_container_width=True, hide_index=True)
        else:
            st.success("✅ No missing values detected in this dataset!")

    with tab5:
        st.markdown("**Raw Data Sample (first 100 rows)**")
        if df is not None:
            st.dataframe(df.head(100), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: QUALITY ISSUES
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🛡️ Quality Issues":
    st.markdown("## 🛡️ Data Quality Issues")

    if not st.session_state.issues:
        no_data_placeholder("🛡️", "No dataset loaded")
        st.stop()

    issues = st.session_state.issues

    # Summary metrics
    c1, c2, c3, c4 = st.columns(4)
    for col, label, sev_filter, color in [
        (c1, "Total Issues", None, "#e8edf8"),
        (c2, "Critical", "critical", "#ef4444"),
        (c3, "High", "high", "#f59e0b"),
        (c4, "Medium + Low", None, "#60a5fa"),
    ]:
        if sev_filter:
            count = len([i for i in issues if i["severity"] == sev_filter])
        elif label == "Total Issues":
            count = len(issues)
        else:
            count = len([i for i in issues if i["severity"] in ("medium", "low")])
        with col:
            st.markdown(f'<div class="aw-metric"><div class="aw-metric-label">{label}</div>'
                        f'<div class="aw-metric-value" style="color:{color}">{count}</div></div>',
                        unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Filters
    col_f1, col_f2 = st.columns([1, 1])
    with col_f1:
        sev_filter = st.selectbox("Filter by severity", ["All", "Critical", "High", "Medium", "Low"])
    with col_f2:
        categories = ["All"] + sorted(set(i["category"] for i in issues))
        cat_filter = st.selectbox("Filter by category", categories)

    filtered = issues
    if sev_filter != "All":
        filtered = [i for i in filtered if i["severity"] == sev_filter.lower()]
    if cat_filter != "All":
        filtered = [i for i in filtered if i["category"] == cat_filter]

    st.markdown(f"<div style='color:#4a5a80;font-size:12px;margin:8px 0'>Showing {len(filtered)} of {len(issues)} issues</div>",
                unsafe_allow_html=True)

    for issue in filtered:
        sev = issue["severity"]
        icon = {"Missing Values": "❓", "Duplicates": "🔁", "Outliers": "📊",
                "Skewness": "📈", "Class Imbalance": "⚖️", "Encoding Issues": "🔢",
                "Text Consistency": "✏️", "Feature Redundancy": "🔗",
                "Data Leakage Risk": "🚨"}.get(issue["category"], "⚠️")

        with st.expander(f"{icon} {issue['title']}", expanded=(sev == "critical")):
            c_l, c_r = st.columns([2, 1])
            with c_l:
                st.markdown(f"**Detail:** {issue['detail']}")
                st.markdown(f"""
                <div class="rec-why">
                  <strong>Why this is flagged:</strong> {issue['reason']}
                </div>
                """, unsafe_allow_html=True)
                st.markdown(f"""
                <div class="rec-impact">
                  ✅ <strong>Expected impact:</strong> {issue['expected_impact']}
                </div>
                """, unsafe_allow_html=True)
            with c_r:
                st.markdown(f"""
                <div style="background:#1a2235;border:1px solid #2a3550;border-radius:8px;padding:12px">
                  <div style="margin-bottom:8px">
                    <span style="font-size:11px;color:#4a5a80">SEVERITY</span><br>
                    <span class="sev-{sev}">{sev.upper()}</span>
                  </div>
                  <div style="margin-bottom:8px">
                    <span style="font-size:11px;color:#4a5a80">CATEGORY</span><br>
                    <span style="font-size:12px;color:#8fa3cc">{issue['category']}</span>
                  </div>
                  <div>
                    <span style="font-size:11px;color:#4a5a80">COLUMN</span><br>
                    <span style="font-size:12px;color:#e8edf8;font-family:monospace">{issue['column']}</span>
                  </div>
                </div>
                """, unsafe_allow_html=True)
            st.markdown(f"**💊 Recommended Action:** `{issue['recommendation']}`")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: RECOMMENDATIONS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "💡 Recommendations":
    st.markdown("## 💡 Recommendations")

    if not st.session_state.recommendations:
        no_data_placeholder("💡", "No dataset loaded")
        st.stop()

    recs = st.session_state.recommendations

    st.info(
        f"**{len(recs)} recommendations** generated and prioritised by severity. "
        "Each includes a detailed explanation, code snippet, and expected impact."
    )

    for rec in recs:
        sev = rec["severity"]
        icon = {"Missing Values": "❓", "Duplicates": "🔁", "Outliers": "📊",
                "Skewness": "📈", "Class Imbalance": "⚖️", "Encoding Issues": "🔢",
                "Text Consistency": "✏️", "Feature Redundancy": "🔗",
                "Data Leakage Risk": "🚨"}.get(rec["category"], "⚠️")

        with st.expander(
            f"#{rec['priority_rank']} {icon} {rec['title']}",
            expanded=(rec["severity"] == "critical"),
        ):
            col_main, col_meta = st.columns([3, 1])
            with col_main:
                st.markdown(f"**Action:** {rec['recommendation']}")
                st.markdown(f"""
                <div class="rec-why">
                  <strong>Why:</strong> {rec['reason']}
                </div>
                <div class="rec-impact">
                  ✅ <strong>Expected Impact:</strong> {rec['expected_impact']}
                </div>
                """, unsafe_allow_html=True)

                # Before/after
                ba = rec.get("before_after", {})
                if ba:
                    c_b, c_a = st.columns(2)
                    with c_b:
                        st.markdown(f"""
                        <div style="background:#2d1515;border:1px solid #7f1d1d;border-radius:6px;
                                    padding:10px 12px;font-size:12px;margin-top:10px">
                          ❌ <strong style="color:#fca5a5">Before</strong><br>
                          <span style="color:#8fa3cc">{ba['before']}</span>
                        </div>""", unsafe_allow_html=True)
                    with c_a:
                        st.markdown(f"""
                        <div style="background:#0a2e1f;border:1px solid #064e3b;border-radius:6px;
                                    padding:10px 12px;font-size:12px;margin-top:10px">
                          ✅ <strong style="color:#34d399">After</strong><br>
                          <span style="color:#8fa3cc">{ba['after']}</span>
                        </div>""", unsafe_allow_html=True)

                # Code snippet
                snippet = rec.get("code_snippet", "")
                if snippet:
                    st.markdown("<br>**📋 Code Snippet:**", unsafe_allow_html=True)
                    st.code(snippet, language="python")

            with col_meta:
                st.markdown(f"""
                <div style="background:#1a2235;border:1px solid #2a3550;border-radius:8px;padding:14px">
                  <div style="margin-bottom:10px">
                    <div style="font-size:10px;color:#4a5a80;margin-bottom:3px">SEVERITY</div>
                    <span class="sev-{sev}">{sev.upper()}</span>
                  </div>
                  <div style="margin-bottom:10px">
                    <div style="font-size:10px;color:#4a5a80;margin-bottom:3px">CATEGORY</div>
                    <div style="font-size:12px;color:#8fa3cc">{rec['category']}</div>
                  </div>
                  <div style="margin-bottom:10px">
                    <div style="font-size:10px;color:#4a5a80;margin-bottom:3px">DIFFICULTY</div>
                    <div style="font-size:12px;color:#8fa3cc">{rec.get('difficulty','—')}</div>
                  </div>
                  <div>
                    <div style="font-size:10px;color:#4a5a80;margin-bottom:3px">EST. TIME</div>
                    <div style="font-size:12px;color:#8fa3cc">~{rec.get('estimated_fix_minutes','5')} min</div>
                  </div>
                </div>
                """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "⚙️ Pipeline":
    st.markdown("## ⚙️ Preprocessing Pipeline")

    if not st.session_state.pipeline:
        no_data_placeholder("⚙️", "No dataset loaded")
        st.stop()

    pipeline = st.session_state.pipeline

    col_steps, col_summary = st.columns([2, 1])

    with col_steps:
        st.markdown(f"**{len(pipeline)}-step pipeline** generated based on your dataset's issues:")
        for step in pipeline:
            priority_colors = {"critical": "#ef4444", "high": "#f59e0b",
                               "medium": "#60a5fa", "low": "#34d399"}
            color = priority_colors.get(step["priority"], "#4f8ef7")
            st.markdown(f"""
            <div style="display:flex;gap:14px;padding:14px 0;border-bottom:1px solid #2a3550">
              <div style="width:32px;height:32px;border-radius:50%;background:{color};
                          color:white;display:flex;align-items:center;justify-content:center;
                          font-weight:700;font-size:13px;flex-shrink:0">{step['step']}</div>
              <div style="flex:1">
                <div style="font-size:13px;font-weight:600;color:#e8edf8;margin-bottom:3px">
                  {step['icon']} {step['title']}
                </div>
                <div style="font-size:12px;color:#8fa3cc;margin-bottom:4px">{step['description']}</div>
                <div style="font-size:11px;color:#4a5a80">📦 {step['library']} → <code style="color:#4f8ef7">{step['api_call']}</code></div>
                <div style="font-size:11px;color:#4a5a80;margin-top:3px;font-style:italic">💬 {step['rationale']}</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

    with col_summary:
        st.markdown("**Pipeline Summary**")
        st.markdown(f"""
        <div class="aw-metric" style="margin-bottom:12px">
          <div class="aw-metric-label">Total Steps</div>
          <div class="aw-metric-value">{len(pipeline)}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("**Libraries Required:**")
        libs = {"pandas", "numpy", "scikit-learn"}
        if any(s["library"] == "imbalanced-learn" for s in pipeline):
            libs.add("imbalanced-learn")
        if any("scipy" in s["library"] for s in pipeline):
            libs.add("scipy")
        for lib in sorted(libs):
            st.markdown(f"""
            <div style="font-size:12px;padding:6px 0;border-bottom:1px solid #2a3550;
                        color:#8fa3cc;font-family:monospace">
              ✓ {lib}
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("💻 Generate Python Code", use_container_width=True):
            st.session_state["_nav"] = "💻 Code Generator"
            st.rerun()

        # Sankey diagram of pipeline
        st.markdown("<br>**Pipeline Flow**", unsafe_allow_html=True)
        labels = ["Raw Data"] + [s["title"] for s in pipeline] + ["Clean Data"]
        source = list(range(len(labels) - 1))
        target = list(range(1, len(labels)))
        fig_s = go.Figure(go.Sankey(
            node=dict(
                label=labels,
                color=["#4a5a80"] + ["#4f8ef7"] * len(pipeline) + ["#10b981"],
                pad=10, thickness=18,
            ),
            link=dict(
                source=source, target=target,
                value=[1] * len(source),
                color="rgba(79,142,247,0.25)",
            ),
        ))
        fig_s.update_layout(
            height=max(400, len(pipeline) * 45),
            paper_bgcolor="rgba(0,0,0,0)", font_color="#8fa3cc",
        )
        st.plotly_chart(fig_s, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: CODE GENERATOR
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "💻 Code Generator":
    st.markdown("## 💻 Python Code Generator")

    if not st.session_state.code:
        no_data_placeholder("💻", "No dataset loaded")
        st.stop()

    code = st.session_state.code

    c1, c2, c3 = st.columns([1, 1, 3])
    with c1:
        st.download_button(
            "⬇️ Download .py",
            data=code,
            file_name=f"autowrangle_{Path(st.session_state.filename).stem}_pipeline.py",
            mime="text/plain",
            use_container_width=True,
        )
    with c2:
        if st.button("📋 Copy to Clipboard", use_container_width=True):
            st.toast("Code copied!", icon="✅")
    with c3:
        st.markdown(
            f"<div style='font-size:12px;color:#4a5a80;padding:8px 0'>"
            f"Generated {len(code.splitlines())} lines of Python for <code>{st.session_state.filename}</code></div>",
            unsafe_allow_html=True,
        )

    st.code(code, language="python", line_numbers=True)

    # Requirements.txt
    st.divider()
    st.markdown("**📦 requirements.txt**")
    req_lines = ["pandas>=2.0.0", "numpy>=1.24.0", "scikit-learn>=1.3.0", "scipy>=1.11.0"]
    if "SMOTE" in code:
        req_lines.append("imbalanced-learn>=0.11.0")
    req_text = "\n".join(req_lines)
    st.code(req_text, language="text")
    st.download_button("⬇️ Download requirements.txt", req_text, "requirements.txt", "text/plain")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DATASET CHAT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Dataset Chat":
    st.markdown("## 🤖 Dataset Chat")

    if not st.session_state.profile:
        no_data_placeholder("🤖", "No dataset loaded")
        st.stop()

    if not api_key:
        st.warning("⚠️ Add your Anthropic API key in the sidebar to enable AI chat.")
        st.stop()

    system_prompt = build_system_prompt(
        st.session_state.profile,
        st.session_state.issues,
        st.session_state.quality_score,
    )

    # Quick suggestions
    st.markdown("**💬 Suggested Questions:**")
    suggestions = [
        "What are the biggest problems in my dataset?",
        "Is my dataset suitable for machine learning?",
        "Which features are highly correlated?",
        "How should I handle the missing values?",
        "What preprocessing steps should I do first?",
        "Explain the quality score breakdown",
    ]
    cols = st.columns(3)
    for i, sug in enumerate(suggestions):
        if cols[i % 3].button(sug, use_container_width=True, key=f"sug_{i}"):
            st.session_state.chat_history.append({"role": "user", "content": sug})
            with st.spinner("Thinking…"):
                try:
                    reply = chat_with_dataset(
                        sug, st.session_state.chat_history[:-1],
                        system_prompt, api_key,
                    )
                except Exception as e:
                    reply = f"Error: {e}"
            st.session_state.chat_history.append({"role": "assistant", "content": reply})
            st.rerun()

    st.divider()

    # Chat history display
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(
                    f'<div class="chat-user">{msg["content"]}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="chat-ai">{msg["content"]}</div>',
                    unsafe_allow_html=True,
                )

    # Input
    with st.form("chat_form", clear_on_submit=True):
        user_input = st.text_input(
            "Ask anything about your dataset…",
            placeholder="e.g. Which columns need the most attention?",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Send →", use_container_width=False)

    if submitted and user_input.strip():
        st.session_state.chat_history.append({"role": "user", "content": user_input.strip()})
        with st.spinner("AutoWrangle AI is thinking…"):
            try:
                reply = chat_with_dataset(
                    user_input.strip(),
                    st.session_state.chat_history[:-1],
                    system_prompt, api_key,
                )
            except Exception as e:
                reply = f"Error calling AI: {e}"
        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        st.rerun()

    if st.button("🗑️ Clear Chat", key="clear_chat"):
        st.session_state.chat_history = []
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: EXPORT REPORTS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📄 Export Reports":
    st.markdown("## 📄 Export Reports")

    if not st.session_state.profile:
        no_data_placeholder("📄", "No dataset loaded")
        st.stop()

    profile = st.session_state.profile
    qs = st.session_state.quality_score
    issues = st.session_state.issues
    fname_stem = Path(st.session_state.filename).stem

    st.markdown("**Available Exports:**")

    col1, col2 = st.columns(2)

    with col1:
        # Full JSON report
        report = {
            "generated_at": str(pd.Timestamp.now()),
            "dataset": {
                "filename": st.session_state.filename,
                "rows": profile["shape"]["rows"],
                "columns": profile["shape"]["cols"],
                "memory_mb": profile["memory_usage"]["total_mb"],
            },
            "quality_score": qs,
            "issues": issues,
            "recommendations": st.session_state.recommendations,
            "pipeline": st.session_state.pipeline,
        }
        st.download_button(
            "📊 Full Analysis Report (JSON)",
            data=json.dumps(report, indent=2, default=str),
            file_name=f"autowrangle_report_{fname_stem}.json",
            mime="application/json",
            use_container_width=True,
        )

        # Python code
        st.download_button(
            "🐍 Preprocessing Script (.py)",
            data=st.session_state.code,
            file_name=f"autowrangle_{fname_stem}_pipeline.py",
            mime="text/plain",
            use_container_width=True,
        )

        # Column summary CSV
        rows = []
        for col in profile["columns"]:
            t = profile["inferred_types"].get(col, "—")
            miss = profile["missing"]["columns_with_missing"].get(col, {})
            card = profile["cardinality"].get(col, {})
            num = profile["numerical_stats"].get(col, {})
            skew = profile["skewness"].get(col, {})
            rows.append({
                "column": col, "type": t,
                "missing_pct": miss.get("pct", 0),
                "missing_count": miss.get("count", 0),
                "unique_count": card.get("unique", ""),
                "mean": num.get("mean", ""), "std": num.get("std", ""),
                "min": num.get("min", ""), "max": num.get("max", ""),
                "skewness": skew.get("skewness", ""),
                "outlier_pct_iqr": num.get("outliers_iqr_pct", ""),
            })
        col_csv = pd.DataFrame(rows).to_csv(index=False)
        st.download_button(
            "📋 Column Summary (CSV)",
            data=col_csv,
            file_name=f"autowrangle_columns_{fname_stem}.csv",
            mime="text/csv",
            use_container_width=True,
        )

        # Issues CSV
        if issues:
            issues_csv = pd.DataFrame(issues)[
                ["category", "column", "severity", "title", "recommendation", "expected_impact"]
            ].to_csv(index=False)
            st.download_button(
                "⚠️ Issues List (CSV)",
                data=issues_csv,
                file_name=f"autowrangle_issues_{fname_stem}.csv",
                mime="text/csv",
                use_container_width=True,
            )

    with col2:
        st.markdown("**📈 Report Preview**")
        st.markdown(f"""
        <div class="aw-card">
          <div class="aw-card-title">Summary</div>
          <div style="font-size:13px;color:#8fa3cc">
            {"".join(f'<div style="display:flex;justify-content:space-between;padding:7px 0;border-bottom:1px solid #2a3550"><span>{k}</span><span style="color:#e8edf8;font-weight:500">{v}</span></div>' for k, v in [
              ("Dataset", st.session_state.filename),
              ("Rows", f"{profile['shape']['rows']:,}"),
              ("Columns", profile["shape"]["cols"]),
              ("Quality Score", f"{qs['overall']}/100 ({qs['label']})"),
              ("Total Issues", len(issues)),
              ("Critical Issues", len([i for i in issues if i['severity']=='critical'])),
              ("Pipeline Steps", len(st.session_state.pipeline)),
              ("Generated", str(pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"))),
            ])}
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Component score bars
        st.markdown("**Component Scores:**")
        for component, score in qs["components"].items():
            color = "#10b981" if score >= 80 else "#3b82f6" if score >= 60 else "#f59e0b" if score >= 40 else "#ef4444"
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:6px">
              <div style="font-size:11px;color:#8fa3cc;width:140px">{component}</div>
              <div style="flex:1;height:7px;background:#1a2235;border-radius:3px;overflow:hidden">
                <div style="width:{score}%;height:100%;background:{color};border-radius:3px"></div>
              </div>
              <div style="font-size:11px;color:{color};width:28px;text-align:right">{score}</div>
            </div>
            """, unsafe_allow_html=True)
