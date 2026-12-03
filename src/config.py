# src/config.py
# Single source of truth for real-world textile ETP effluent norms and process features (2022-2025)

RANDOM_SEED = 42
DATA_PATH = "data/ETP_monthly_dataset_2022_2025.csv"
TARGET_COLUMN = "discharge_status"

# Standard textile effluent discharge limits (CPCB / industrial reference)
# Format: "effluent_column_name": (min_allowed, max_allowed, unit, display_label)
EFFLUENT_NORMS = {
    "effluent_bod_mg_l": (0.0, 30.0, "mg/L", "Effluent BOD"),
    "effluent_cod_mg_l": (0.0, 250.0, "mg/L", "Effluent COD"),
    "effluent_tss_mg_l": (0.0, 100.0, "mg/L", "Effluent TSS"),
    "effluent_tds_mg_l": (0.0, 2100.0, "mg/L", "Effluent TDS"),
    "effluent_colour_lab_scale": (0.0, 150.0, "Lab Scale", "Effluent Colour"),
}

# Process & influent input features (excludes effluent_* columns to prevent target leakage)
CATEGORICAL_FEATURES = ["plant"]
NUMERIC_FEATURES = [
    "days_in_month",
    "eid_closure_month",
    "mlt_c",
    "basin_ph",
    "basin_do_mg_l",
    "basin_mlss_mg_l",
    "basin_svi_ml_g",
    "basin_tds_mg_l",
    "inflow_m3_month",
    "influent_temp_c",
    "influent_cod_mg_l",
    "influent_bod_mg_l",
    "influent_tds_mg_l",
    "influent_ph",
    "electricity_kwh_whole_plant",
]

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES