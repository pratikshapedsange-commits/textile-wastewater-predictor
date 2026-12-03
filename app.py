# app.py
# High-Contrast Daylight Slate & Teal Studio UI for Textile Industry ETP Wastewater Quality Predictor

import joblib
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from pathlib import Path
from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, FEATURE_COLUMNS, EFFLUENT_NORMS

# ==========================================
# 1. PAGE CONFIG & HIGH-CONTRAST EDITORIAL CSS
# ==========================================
st.set_page_config(
    page_title="AquaGuard ETP | Wastewater Quality Predictor",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Crisp Daylight Canvas for Effortless Readability */
    .stApp {
        background-color: #f4f7fa;
        color: #0f172a;
    }

    /* Clean Off-White Sidebar with High-Contrast Dark Text */
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #cbd5e1;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span {
        color: #0f172a !important;
    }

    /* Deep Navy & Teal Hero Header */
    .hero-banner {
        background: linear-gradient(125deg, #0f172a 0%, #115e59 100%);
        border-radius: 16px;
        padding: 26px 32px;
        margin-bottom: 22px;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.12);
    }
    .hero-pill {
        display: inline-block;
        background-color: rgba(255, 255, 255, 0.14);
        color: #ccfbf1;
        border: 1px solid rgba(204, 251, 241, 0.35);
        padding: 4px 14px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        margin-bottom: 10px;
    }
    .hero-banner h1 {
        color: #ffffff !important;
        font-size: 1.95rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.3px;
    }
    .hero-banner p {
        color: #e2e8f0 !important;
        margin: 8px 0 0 0;
        font-size: 1rem;
    }

    /* Crisp White Elevated KPI Cards */
    .kpi-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #0d9488;
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
    }
    .kpi-label {
        color: #475569;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.6px;
    }
    .kpi-value {
        color: #0f172a;
        font-size: 1.95rem;
        font-weight: 800;
        margin: 4px 0;
        line-height: 1.15;
    }
    .kpi-unit {
        font-size: 0.95rem;
        font-weight: 600;
        color: #64748b;
    }
    .kpi-sub {
        color: #334155;
        font-size: 0.82rem;
        font-weight: 500;
    }

    /* High-Contrast Compliance Verdict Cards */
    .verdict-card-safe {
        background-color: #ecfdf5;
        border: 2px solid #059669;
        border-radius: 14px;
        padding: 18px 16px;
        text-align: center;
        box-shadow: 0 4px 14px rgba(5, 150, 105, 0.12);
    }
    .verdict-card-safe .v-badge {
        color: #065f46;
        font-size: 0.85rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .verdict-card-safe .v-score {
        color: #047857;
        font-size: 1.55rem;
        font-weight: 800;
        margin-top: 4px;
    }

    .verdict-card-unsafe {
        background-color: #fef2f2;
        border: 2px solid #dc2626;
        border-radius: 14px;
        padding: 18px 16px;
        text-align: center;
        box-shadow: 0 4px 14px rgba(220, 38, 38, 0.12);
    }
    .verdict-card-unsafe .v-badge {
        color: #991b1b;
        font-size: 0.85rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .verdict-card-unsafe .v-score {
        color: #b91c1c;
        font-size: 1.55rem;
        font-weight: 800;
        margin-top: 4px;
    }

    /* Readable Navigation Tabs */
    button[data-baseweb="tab"] {
        color: #475569 !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #0f766e !important;
        border-bottom: 3px solid #0f766e !important;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. LOAD SAVED MODEL & METADATA
# ==========================================
@st.cache_resource
def load_model_and_meta():
    pipeline = joblib.load(Path("models") / "wastewater_pipeline.pkl")
    meta = joblib.load(Path("models") / "model_metadata.pkl")
    return pipeline, meta

try:
    pipeline, meta = load_model_and_meta()
except FileNotFoundError:
    st.error("Model files not found! Please run `python -m src.train` first.")
    st.stop()

# ==========================================
# 3. HERO HEADER
# ==========================================
st.markdown(f"""
<div class="hero-banner">
    <div class="hero-pill">Active Model: {meta['best_model_name']} • Real Textile ETP Dataset (2022–2025)</div>
    <h1>💧 AquaGuard ETP — Wastewater Quality Predictor</h1>
    <p>Adjust plant operating controls and incoming influent loads to evaluate environmental discharge compliance in real time.</p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 4. SIDEBAR: ONE-CLICK PRESETS & GROUPED INPUTS
# (Exact same 16 parameters — zero changes to model features)
# ==========================================
if "preset_mode" not in st.session_state:
    st.session_state.preset_mode = "median"

st.sidebar.markdown("### ⚡ Quick Scenario Presets")
p1, p2, p3 = st.sidebar.columns(3)
if p1.button("✅ Optimal", use_container_width=True):
    st.session_state.preset_mode = "low"
if p2.button("⚖️ Median", use_container_width=True):
    st.session_state.preset_mode = "median"
if p3.button("🚨 Shock", use_container_width=True):
    st.session_state.preset_mode = "high"

st.sidebar.divider()
st.sidebar.markdown("### 🏭 Plant & Process Controls")

user_inputs = {}
user_inputs["plant"] = st.sidebar.selectbox(
    "ETP Treatment Plant Type",
    options=meta["plant_options"],
    index=0
)

plant_ops_cols = ["days_in_month", "eid_closure_month", "mlt_c", "inflow_m3_month", "electricity_kwh_whole_plant"]
basin_cols = ["basin_ph", "basin_do_mg_l", "basin_mlss_mg_l", "basin_svi_ml_g", "basin_tds_mg_l"]
influent_cols = ["influent_temp_c", "influent_cod_mg_l", "influent_bod_mg_l", "influent_tds_mg_l", "influent_ph"]

stats = meta["numeric_stats"]

def get_preset_value(col: str) -> float:
    col_min = float(stats[col]["min"])
    col_max = float(stats[col]["max"])
    col_med = float(stats[col]["median"])
    if st.session_state.preset_mode == "low":
        raw_val = col_min + 0.15 * (col_max - col_min)
    elif st.session_state.preset_mode == "high":
        raw_val = col_min + 0.85 * (col_max - col_min)
    else:
        raw_val = col_med
    return float(np.clip(raw_val, col_min, col_max))

for col in plant_ops_cols:
    if col in NUMERIC_FEATURES:
        col_min, col_max = float(stats[col]["min"]), float(stats[col]["max"])
        step = 1.0 if (col_max - col_min) > 50 else 0.1
        user_inputs[col] = st.sidebar.number_input(
            label=col, min_value=col_min, max_value=col_max,
            value=round(get_preset_value(col), 2), step=step
        )

with st.sidebar.expander("🧬 Biological Basin Parameters", expanded=True):
    for col in basin_cols:
        if col in NUMERIC_FEATURES:
            col_min, col_max = float(stats[col]["min"]), float(stats[col]["max"])
            step = 1.0 if (col_max - col_min) > 50 else 0.1
            user_inputs[col] = st.number_input(
                label=col, min_value=col_min, max_value=col_max,
                value=round(get_preset_value(col), 2), step=step
            )

with st.sidebar.expander("🧪 Raw Influent Load Parameters", expanded=True):
    for col in influent_cols:
        if col in NUMERIC_FEATURES:
            col_min, col_max = float(stats[col]["min"]), float(stats[col]["max"])
            step = 1.0 if (col_max - col_min) > 50 else 0.1
            user_inputs[col] = st.number_input(
                label=col, min_value=col_min, max_value=col_max,
                value=round(get_preset_value(col), 2), step=step
            )

# ==========================================
# 5. RUN ML INFERENCE
# ==========================================
input_df = pd.DataFrame([user_inputs])[FEATURE_COLUMNS]
pred_class = int(pipeline.predict(input_df)[0])        # 1 = Unsafe, 0 = Safe
pred_probs = pipeline.predict_proba(input_df)[0]       # [prob_safe, prob_unsafe]
prob_safe = float(pred_probs[0]) * 100
prob_unsafe = float(pred_probs[1]) * 100
is_safe = (pred_class == 0)

# ==========================================
# 6. TOP HIGH-CONTRAST KPI CARDS
# ==========================================
k1, k2, k3, k4 = st.columns([1, 1, 1, 1.3])

with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">⚗️ Influent COD</div>
        <div class="kpi-value">{user_inputs['influent_cod_mg_l']:.0f} <span class="kpi-unit">mg/L</span></div>
        <div class="kpi-sub">Plant Median: {stats['influent_cod_mg_l']['median']:.0f} mg/L</div>
    </div>
    """, unsafe_allow_html=True)

with k2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">🧬 Influent BOD</div>
        <div class="kpi-value">{user_inputs['influent_bod_mg_l']:.0f} <span class="kpi-unit">mg/L</span></div>
        <div class="kpi-sub">Plant Median: {stats['influent_bod_mg_l']['median']:.0f} mg/L</div>
    </div>
    """, unsafe_allow_html=True)

with k3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">🫧 Basin DO & pH</div>
        <div class="kpi-value">{user_inputs['basin_do_mg_l']:.1f} <span class="kpi-unit">mg/L</span></div>
        <div class="kpi-sub">Basin pH: {user_inputs['basin_ph']:.2f} • {user_inputs['plant']}</div>
    </div>
    """, unsafe_allow_html=True)

with k4:
    if is_safe:
        st.markdown(f"""
        <div class="verdict-card-safe">
            <div class="v-badge">✅ Safe for Discharge</div>
            <div class="v-score">Confidence: {prob_safe:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="verdict-card-unsafe">
            <div class="v-badge">🚨 Unsafe — Treat Further</div>
            <div class="v-score">Risk Score: {prob_unsafe:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ==========================================
# 7. HIGH-READABILITY PLOTLY ANALYTICS TABS
# ==========================================
CHART_BG = "#ffffff"
TEXT_COLOR = "#0f172a"
GRID_COLOR = "#e2e8f0"

tab1, tab2, tab3 = st.tabs([
    "📊 Safety Gauge & Effluent Norms",
    "🔬 Live Input vs. Plant Median Profile",
    "🏆 Model Performance Comparison"
])

with tab1:
    col_g, col_b = st.columns([1, 1.35])

    with col_g:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(prob_safe, 1),
            number={'suffix': "%", 'font': {'size': 40, 'color': TEXT_COLOR}},
            title={'text': "Discharge Safety Confidence", 'font': {'size': 16, 'color': TEXT_COLOR}},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': "#475569", 'tickfont': {'color': TEXT_COLOR}},
                'bar': {'color': "#059669" if is_safe else "#dc2626"},
                'bgcolor': "#f1f5f9",
                'borderwidth': 1,
                'bordercolor': "#cbd5e1",
                'steps': [
                    {'range': [0, 45], 'color': "#fee2e2"},
                    {'range': [45, 70], 'color': "#fef3c7"},
                    {'range': [70, 100], 'color': "#d1fae5"}
                ],
                'threshold': {
                    'line': {'color': "#0f172a", 'width': 3},
                    'thickness': 0.8,
                    'value': 50
                }
            }
        ))
        fig_gauge.update_layout(
            height=350,
            margin=dict(l=25, r=25, t=55, b=20),
            paper_bgcolor=CHART_BG,
            font={'color': TEXT_COLOR}
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col_b:
        eff_cols = list(EFFLUENT_NORMS.keys())
        norm_df = pd.DataFrame([
            {
                "Parameter": EFFLUENT_NORMS[c][3],
                "Benchmark Median": round(meta["effluent_medians"][c], 1),
                "Max Safe Limit": EFFLUENT_NORMS[c][1],
                "% of Limit": round((meta["effluent_medians"][c] / EFFLUENT_NORMS[c][1]) * 100.0, 1),
                "Status": "Exceeds Norm" if meta["effluent_medians"][c] > EFFLUENT_NORMS[c][1] else "Within Norm"
            }
            for c in eff_cols
        ])

        fig_bar = px.bar(
            norm_df,
            x="% of Limit",
            y="Parameter",
            orientation="h",
            color="Status",
            text=norm_df.apply(lambda r: f"{r['Benchmark Median']} / {r['Max Safe Limit']}", axis=1),
            color_discrete_map={"Within Norm": "#0d9488", "Exceeds Norm": "#dc2626"},
            title="Plant Benchmark Effluent vs. CPCB Max Discharge Limits (%)"
        )
        fig_bar.update_traces(textposition="outside", textfont=dict(color=TEXT_COLOR, size=12))
        fig_bar.add_vline(
            x=100, line_dash="dash", line_color="#d97706",
            annotation_text="100% Limit", annotation_font_color="#b45309"
        )
        fig_bar.update_layout(
            height=350,
            margin=dict(l=15, r=45, t=55, b=20),
            paper_bgcolor=CHART_BG,
            plot_bgcolor=CHART_BG,
            font={'color': TEXT_COLOR},
            title_font=dict(size=15, color=TEXT_COLOR),
            xaxis=dict(title="% of Permissible Limit", gridcolor=GRID_COLOR, tickfont=dict(color=TEXT_COLOR), title_font=dict(color=TEXT_COLOR)),
            yaxis=dict(title="", tickfont=dict(color=TEXT_COLOR)),
            legend=dict(font=dict(color=TEXT_COLOR))
        )
        st.plotly_chart(fig_bar, use_container_width=True)

with tab2:
    st.markdown("Compare your active **Influent & Basin inputs** (normalized to each parameter's operating range) against the dataset median:")
    compare_cols = [
        "influent_cod_mg_l", "influent_bod_mg_l", "influent_tds_mg_l",
        "basin_do_mg_l", "basin_mlss_mg_l", "electricity_kwh_whole_plant"
    ]
    prof_rows = []
    for c in compare_cols:
        rng = max(stats[c]["max"] - stats[c]["min"], 1e-6)
        prof_rows.append({
            "Parameter": c,
            "Relative Level (%)": round(((user_inputs[c] - stats[c]["min"]) / rng) * 100, 1),
            "Series": "Current Input"
        })
        prof_rows.append({
            "Parameter": c,
            "Relative Level (%)": round(((stats[c]["median"] - stats[c]["min"]) / rng) * 100, 1),
            "Series": "Plant Median"
        })

    fig_prof = px.bar(
        pd.DataFrame(prof_rows),
        x="Parameter",
        y="Relative Level (%)",
        color="Series",
        barmode="group",
        color_discrete_map={"Current Input": "#0284c7", "Plant Median": "#94a3b8"},
        title="Current Operating Load vs. Historical Plant Median (0–100% Operating Range)"
    )
    fig_prof.update_layout(
        height=360,
        paper_bgcolor=CHART_BG,
        plot_bgcolor=CHART_BG,
        font={'color': TEXT_COLOR},
        title_font=dict(size=15, color=TEXT_COLOR),
        xaxis=dict(title="", tickfont=dict(color=TEXT_COLOR)),
        yaxis=dict(title="Operating Range (%)", gridcolor=GRID_COLOR, tickfont=dict(color=TEXT_COLOR), title_font=dict(color=TEXT_COLOR)),
        legend=dict(font=dict(color=TEXT_COLOR))
    )
    st.plotly_chart(fig_prof, use_container_width=True)

with tab3:
    comp_df = pd.DataFrame(meta["comparison"])
    c_tbl, c_plt = st.columns([1.1, 1.2])
    with c_tbl:
        st.markdown("#### Evaluated Classification Pipelines (20% Holdout Test Set)")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
    with c_plt:
        melted = comp_df.melt(
            id_vars="Model",
            value_vars=["Accuracy", "Unsafe_Recall", "Unsafe_F1"],
            var_name="Metric",
            value_name="Score"
        )
        fig_m = px.bar(
            melted, x="Model", y="Score", color="Metric", barmode="group",
            color_discrete_sequence=["#0284c7", "#0d9488", "#d97706"],
            title="Model Recall & F1 Comparison"
        )
        fig_m.update_layout(
            height=320,
            paper_bgcolor=CHART_BG,
            plot_bgcolor=CHART_BG,
            font={'color': TEXT_COLOR},
            title_font=dict(size=15, color=TEXT_COLOR),
            xaxis=dict(title="", tickfont=dict(color=TEXT_COLOR)),
            yaxis=dict(range=[0, 1.08], gridcolor=GRID_COLOR, tickfont=dict(color=TEXT_COLOR), title_font=dict(color=TEXT_COLOR)),
            legend=dict(font=dict(color=TEXT_COLOR))
        )
        st.plotly_chart(fig_m, use_container_width=True)