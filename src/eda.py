# src/eda.py
# Exploratory Data Analysis (EDA) for real-world textile ETP monthly dataset (2022-2025)

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from src.config import DATA_PATH, EFFLUENT_NORMS, NUMERIC_FEATURES, TARGET_COLUMN

def run_eda() -> None:
    df = pd.read_csv(DATA_PATH)

    # Derive target label (Safe / Unsafe) from EFFLUENT_NORMS in src/config.py
    is_safe = pd.Series(True, index=df.index)
    for col, (min_val, max_val, _, _) in EFFLUENT_NORMS.items():
        is_safe &= df[col].between(min_val, max_val)
    df[TARGET_COLUMN] = is_safe.map({True: "Safe", False: "Unsafe"})

    print("=== REAL ETP DATASET OVERVIEW ===")
    print(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print("\nPlants in dataset:")
    print(df["plant"].value_counts())

    print("\n=== TARGET CLASS DISTRIBUTION ===")
    counts = df[TARGET_COLUMN].value_counts()
    for label, count in counts.items():
        pct = (count / len(df)) * 100
        print(f"  {label}: {count} ({pct:.1f}%)")

    # Save correlation heatmap for numeric process & effluent features
    plt.figure(figsize=(13, 10))
    sns.heatmap(df[NUMERIC_FEATURES + list(EFFLUENT_NORMS.keys())].corr(), cmap="YlGnBu", fmt=".1f")
    plt.title("Textile ETP Process & Effluent Parameters - Correlation Heatmap")
    plt.tight_layout()
    heatmap_path = Path("data") / "etp_correlation_heatmap.png"
    plt.savefig(heatmap_path, dpi=200)
    plt.close()
    print(f"\nSaved correlation heatmap to {heatmap_path}")

if __name__ == "__main__":
    run_eda()