"""
dashboard.py — Streamlit dashboard (Tableau replacement).
Reads metrics_log.csv live and displays:
  1. Line chart: accuracy / precision / recall over time
  2. Colour-coded scorecard (green = healthy, red = below threshold)
  3. Bar chart: daily prediction volume
  4. Recent alerts log

Run with:  streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import os
from datetime import datetime

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Model Monitoring Dashboard",
    page_icon="📊",
    layout="wide"
)

THRESHOLD_ACCURACY  = 0.75
THRESHOLD_PRECISION = 0.70
THRESHOLD_RECALL    = 0.70

# ── Load data ───────────────────────────────────────────────────────────────────
@st.cache_data(ttl=30)   # refresh every 30 seconds automatically
def load_metrics():
    path = os.path.join(os.path.dirname(__file__), "data", "metrics_log.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values("date")

@st.cache_data(ttl=30)
def load_alerts():
    path = os.path.join(os.path.dirname(__file__), "data", "alerts.log")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        lines = f.read().strip().split("\n")
    return [l for l in lines if l]

# ── Header ──────────────────────────────────────────────────────────────────────
st.title("📊 Loan Approval Model — Live Monitoring Dashboard")
st.caption(f"Last refreshed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ·  Auto-refreshes every 30 s")

df = load_metrics()

if df.empty:
    st.error("No data yet. Run `python generate_data.py` then `python monitor.py --backfill` first.")
    st.stop()

# ── KPI Scorecard ───────────────────────────────────────────────────────────────
latest = df.iloc[-1]
col1, col2, col3, col4 = st.columns(4)

def metric_delta(col, label, value, threshold, fmt=".2%"):
    status = "🟢" if value >= threshold else "🔴"
    col.metric(
        label=f"{status} {label}",
        value=f"{value:{fmt}}",
        delta=f"Threshold: {threshold:{fmt}}",
        delta_color="off"
    )

with col1:
    st.metric("📅 Latest Date", latest["date"].strftime("%Y-%m-%d"))
with col2:
    metric_delta(col2, "Accuracy",  latest["accuracy"],  THRESHOLD_ACCURACY)
with col3:
    metric_delta(col3, "Precision", latest["precision"], THRESHOLD_PRECISION)
with col4:
    metric_delta(col4, "Recall",    latest["recall"],    THRESHOLD_RECALL)

st.divider()

# ── Line chart: metrics over time ───────────────────────────────────────────────
st.subheader("📈 Model Performance Over Time")

fig_line = go.Figure()

for metric, color, threshold in [
    ("accuracy",  "#2563EB", THRESHOLD_ACCURACY),
    ("precision", "#16A34A", THRESHOLD_PRECISION),
    ("recall",    "#9333EA", THRESHOLD_RECALL),
]:
    fig_line.add_trace(go.Scatter(
        x=df["date"], y=df[metric],
        mode="lines",
        name=metric.capitalize(),
        line=dict(color=color, width=2)
    ))
    # threshold dashed line
    fig_line.add_hline(
        y=threshold, line_dash="dot", line_color="red",
        opacity=0.4,
        annotation_text=f"{metric} threshold ({threshold:.0%})",
        annotation_position="bottom right"
    )

fig_line.update_layout(
    height=400,
    yaxis=dict(title="Score", range=[0, 1], tickformat=".0%"),
    xaxis=dict(title="Date"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
    hovermode="x unified",
    plot_bgcolor="#f8fafc",
    paper_bgcolor="#ffffff"
)
st.plotly_chart(fig_line, use_container_width=True)

# ── Bar chart: daily prediction volume ─────────────────────────────────────────
st.subheader("📦 Daily Prediction Volume")

fig_bar = px.bar(
    df, x="date", y="n_samples",
    color_discrete_sequence=["#6366f1"],
    labels={"n_samples": "# Predictions", "date": "Date"}
)
fig_bar.update_layout(height=250, plot_bgcolor="#f8fafc", paper_bgcolor="#ffffff")
st.plotly_chart(fig_bar, use_container_width=True)

# ── Health status table (last 10 days) ─────────────────────────────────────────
st.subheader("🗂️  Recent Metrics Log (last 10 days)")

recent = df.tail(10).copy()
recent["date"] = recent["date"].dt.strftime("%Y-%m-%d")

def colour_cell(val, threshold):
    color = "#d1fae5" if val >= threshold else "#fee2e2"
    return f"background-color: {color}"

styled = (
    recent[["date", "accuracy", "precision", "recall", "n_samples"]]
    .style
    .format({"accuracy": "{:.2%}", "precision": "{:.2%}", "recall": "{:.2%}"})
    .applymap(lambda v: colour_cell(v, THRESHOLD_ACCURACY),  subset=["accuracy"])
    .applymap(lambda v: colour_cell(v, THRESHOLD_PRECISION), subset=["precision"])
    .applymap(lambda v: colour_cell(v, THRESHOLD_RECALL),    subset=["recall"])
)
st.dataframe(styled, use_container_width=True, hide_index=True)

# ── Alerts log ──────────────────────────────────────────────────────────────────
st.subheader("🚨 Alerts Log")

alerts = load_alerts()
if alerts:
    alert_count = len(alerts)
    st.warning(f"{alert_count} alert(s) recorded.")
    with st.expander(f"View all {alert_count} alerts"):
        for alert in reversed(alerts[-50:]):   # show most recent 50
            st.text(alert)
else:
    st.success("✅ No alerts — all metrics within thresholds.")

# ── Footer ──────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "**Pipeline:** `generate_data.py` → `monitor.py` → `metrics_log.csv` → this dashboard  "
    "|  Scheduler: `run_pipeline.py` (runs monitor.py daily at 08:00)"
)
