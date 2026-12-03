# 💧 AquaGuard ETP — Textile Industry Wastewater Quality Predictor

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40-teal)
![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-orange)
![Plotly](https://img.shields.io/badge/Charts-Plotly-purple)

**AquaGuard ETP** is an interactive Machine Learning web application that predicts whether treated effluent from a textile Effluent Treatment Plant (ETP) is **Safe** or **Unsafe** for environmental discharge based on incoming influent loads and biological basin operating conditions.

---

## 🎯 Problem Statement

Textile dyeing and finishing units generate complex wastewater containing high Chemical Oxygen Demand (COD), Biochemical Oxygen Demand (BOD), Total Dissolved Solids (TDS), suspended solids, and synthetic dyes. Discharging non-compliant effluent pollutes rivers and violates Central Pollution Control Board (CPCB) environmental regulations. AquaGuard ETP enables plant operators and environmental engineers to simulate operating parameters in real time, forecast compliance before discharge, and prevent hazardous releases.

---

## ✨ Key Features

- **⚡ Real-Time Discharge Compliance Prediction:** Classifies effluent batches as **Safe for Discharge** or **Unsafe — Treat Further** with confidence probabilities using a leakage-free `scikit-learn` `ColumnTransformer` + `Pipeline`.
- **🎛️ One-Click Scenario Presets:** Instantly test **✅ Optimal**, **⚖️ Median**, and **🚨 Shock** plant operating loads in one click.
- **📊 Interactive Effluent Norms Benchmark:** Plotly gauge and horizontal bullet chart comparing plant benchmark effluent (`BOD`, `COD`, `TSS`, `TDS`, `Colour`) against maximum permissible regulatory limits.
- **🔬 Live Operating Profile Comparison:** Visualizes how current influent and aeration basin inputs compare against historical plant medians across their 0–100% operating ranges.
- **🏆 Multi-Model Evaluation Summary:** Compares **Logistic Regression**, **Random Forest**, and **Gradient Boosting** on an 80/20 holdout test set with emphasis on **Unsafe-class Recall** to minimize missed pollution events.

---

## 📊 Dataset & Feature Architecture

- **Dataset:** Real-world monthly process and effluent dataset from three textile ETPs (`2022–2025`, 144 monthly records, 24 raw columns).
- **Leakage Prevention:** Trained strictly on **16 upstream process & influent inputs** (`plant`, `days_in_month`, `eid_closure_month`, `mlt_c`, `basin_ph`, `basin_do_mg_l`, `basin_mlss_mg_l`, `basin_svi_ml_g`, `basin_tds_mg_l`, `inflow_m3_month`, `influent_temp_c`, `influent_cod_mg_l`, `influent_bod_mg_l`, `influent_tds_mg_l`, `influent_ph`, `electricity_kwh_whole_plant`) while excluding post-treatment `effluent_*` columns from model inputs.
- **Regulatory Discharge Norms (`src/config.py`):**
  - Effluent BOD: `≤ 30 mg/L`
  - Effluent COD: `≤ 250 mg/L`
  - Effluent TSS: `≤ 100 mg/L`
  - Effluent TDS: `≤ 2100 mg/L`
  - Effluent Colour: `≤ 150 Lab Scale`

---

## 📁 Project Structure

```text
Textile_Wastewater_Capstone/
├── data/
│   ├── ETP_monthly_dataset_2022_2025.csv   # Real textile ETP dataset (144 records)
│   └── etp_correlation_heatmap.png         # Generated EDA feature correlation visual
├── models/
│   ├── wastewater_pipeline.pkl             # Trained Scikit-Learn classification pipeline
│   └── model_metadata.pkl                  # Saved feature ranges, medians & model scores
├── src/
│   ├── config.py                           # Single source of truth for features & CPCB norms
│   ├── eda.py                              # Exploratory Data Analysis & heatmap script
│   └── train.py                            # Preprocessing, model comparison & serialization
├── app.py                                  # High-contrast Streamlit & Plotly web dashboard
├── requirements.txt                        # Pinned Python dependencies
├── .gitignore                              # Excludes venv/, cache, and local environment files
└── README.md                               # Project documentation