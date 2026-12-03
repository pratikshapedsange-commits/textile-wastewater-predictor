# src/train.py
# Compares Logistic Regression, Random Forest, and Gradient Boosting on real ETP data

import joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from src.config import (
    DATA_PATH,
    EFFLUENT_NORMS,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    RANDOM_SEED,
)

def train_and_evaluate() -> None:
    df = pd.read_csv(DATA_PATH).dropna().drop_duplicates()

    # Derive Safe / Unsafe target label from EFFLUENT_NORMS in src/config.py
    is_safe = pd.Series(True, index=df.index)
    for col, (min_val, max_val, _, _) in EFFLUENT_NORMS.items():
        is_safe &= df[col].between(min_val, max_val)
    df[TARGET_COLUMN] = is_safe.map({True: "Safe", False: "Unsafe"})

    X = df[FEATURE_COLUMNS]
    # Encode Unsafe = 1 (priority class) and Safe = 0
    y = (df[TARGET_COLUMN] == "Unsafe").astype(int)

    # Split BEFORE any preprocessing or fitting to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_SEED, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )

    models = {
        "Logistic Regression": Pipeline([
            ("prep", preprocessor),
            ("clf", LogisticRegression(class_weight="balanced", random_state=RANDOM_SEED, max_iter=1000))
        ]),
        "Random Forest": Pipeline([
            ("prep", preprocessor),
            ("clf", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_SEED))
        ]),
        "Gradient Boosting": Pipeline([
            ("prep", preprocessor),
            ("clf", GradientBoostingClassifier(n_estimators=150, random_state=RANDOM_SEED))
        ]),
    }

    best_name = None
    best_pipeline = None
    best_unsafe_recall = -1.0
    best_f1 = -1.0
    results_summary = []

    print("=== MODEL COMPARISON ON REAL ETP DATASET (PRIORITIZING UNSAFE RECALL) ===")
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        unsafe_prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        unsafe_rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        unsafe_f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)

        results_summary.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Unsafe_Precision": round(unsafe_prec, 4),
            "Unsafe_Recall": round(unsafe_rec, 4),
            "Unsafe_F1": round(unsafe_f1, 4),
        })

        print(f"\n--- {name} ---")
        print(f"Accuracy: {acc:.4f} | Unsafe Recall: {unsafe_rec:.4f} | Unsafe Precision: {unsafe_prec:.4f} | Unsafe F1: {unsafe_f1:.4f}")

        if (unsafe_rec > best_unsafe_recall) or (unsafe_rec == best_unsafe_recall and unsafe_f1 > best_f1):
            best_unsafe_recall = unsafe_rec
            best_f1 = unsafe_f1
            best_name = name
            best_pipeline = pipe

    print(f"\n>>> Selected Best Model: {best_name} (Unsafe Recall = {best_unsafe_recall:.4f})")
    best_preds = best_pipeline.predict(X_test)
    print("\nDetailed Classification Report (Best Model):")
    print(classification_report(y_test, best_preds, target_names=["Safe (0)", "Unsafe (1)"]))

    # Save feature stats & effluent medians for the Streamlit dashboard
    numeric_stats = {
        col: {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "median": float(df[col].median()),
        }
        for col in NUMERIC_FEATURES
    }
    plant_options = sorted(df["plant"].dropna().unique().tolist())
    effluent_medians = {col: float(df[col].median()) for col in EFFLUENT_NORMS.keys()}

    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)
    joblib.dump(best_pipeline, model_dir / "wastewater_pipeline.pkl")
    joblib.dump({
        "best_model_name": best_name,
        "plant_options": plant_options,
        "numeric_stats": numeric_stats,
        "effluent_norms": EFFLUENT_NORMS,
        "effluent_medians": effluent_medians,
        "comparison": results_summary,
    }, model_dir / "model_metadata.pkl")

    print("\nSaved models/wastewater_pipeline.pkl and models/model_metadata.pkl successfully!")

if __name__ == "__main__":
    train_and_evaluate()