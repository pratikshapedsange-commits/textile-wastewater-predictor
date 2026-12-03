# src/generate_data.py
# Generates a reproducible synthetic dataset (620 rows, 20 columns) for textile wastewater quality

import numpy as np
import pandas as pd
from pathlib import Path
from src.config import DISCHARGE_LIMITS, FEATURE_COLUMNS, TARGET_COLUMN, RANDOM_SEED, N_ROWS

def create_synthetic_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    data = {}

    # Generate realistic parameter values covering both compliant and polluted textile effluent
    ranges = {
        "pH": (5.0, 10.5, 2),
        "BOD_mgL": (10.0, 350.0, 1),
        "COD_mgL": (40.0, 900.0, 1),
        "TDS_mgL": (300.0, 3500.0, 1),
        "TSS_mgL": (10.0, 280.0, 1),
        "Turbidity_NTU": (1.0, 110.0, 1),
        "Temperature_C": (20.0, 45.0, 1),
        "Dissolved_Oxygen_mgL": (1.5, 9.5, 2),
        "Conductivity_uScm": (500.0, 5000.0, 0),
        "Chloride_mgL": (50.0, 1100.0, 1),
        "Sulfate_mgL": (40.0, 850.0, 1),
        "Oil_Grease_mgL": (0.5, 30.0, 1),
        "Color_PtCo": (10.0, 500.0, 0),
        "Chromium_mgL": (0.01, 4.0, 3),
        "Lead_mgL": (0.005, 0.5, 3),
        "Copper_mgL": (0.05, 5.5, 2),
        "Zinc_mgL": (0.1, 8.5, 2),
        "Iron_mgL": (0.1, 6.0, 2),
        "Ammonia_Nitrogen_mgL": (1.0, 85.0, 1),
    }

    # Generate ~45% safe samples and ~55% unsafe samples so both classes are well represented
    n_safe = int(N_ROWS * 0.45)
    n_unsafe = N_ROWS - n_safe

    # Build Safe rows strictly inside DISCHARGE_LIMITS
    safe_rows = {}
    for col in FEATURE_COLUMNS:
        low_lim, high_lim, _ = DISCHARGE_LIMITS[col]
        _, _, decimals = ranges[col]
        # Keep safe values comfortably inside regulatory limits
        margin = (high_lim - low_lim) * 0.05
        safe_rows[col] = np.round(rng.uniform(low_lim + margin, high_lim - margin, n_safe), decimals)

    # Build Unsafe rows across the full range (with at least 1-3 pollutants exceeding limits)
    unsafe_rows = {}
    for col in FEATURE_COLUMNS:
        low_val, high_val, decimals = ranges[col]
        unsafe_rows[col] = np.round(rng.uniform(low_val, high_val, n_unsafe), decimals)

    df_safe = pd.DataFrame(safe_rows)
    df_unsafe = pd.DataFrame(unsafe_rows)
    df = pd.concat([df_safe, df_unsafe], ignore_index=True)

    # Shuffle rows reproducibly
    df = df.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)

    # Evaluate exact compliance against DISCHARGE_LIMITS from src/config.py
    is_safe = pd.Series(True, index=df.index)
    for col, (min_val, max_val, _) in DISCHARGE_LIMITS.items():
        is_safe &= df[col].between(min_val, max_val)

    df[TARGET_COLUMN] = np.where(is_safe, "Safe", "Unsafe")
    return df

if __name__ == "__main__":
    output_path = Path("data") / "textile_wastewater_synthetic.csv"
    df = create_synthetic_dataset()
    df.to_csv(output_path, index=False)
    print(f"Saved synthetic dataset to {output_path}")
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print("\nClass Counts:")
    print(df[TARGET_COLUMN].value_counts())