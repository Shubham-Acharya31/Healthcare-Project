"""
Train and persist ML models for diabetes and heart disease prediction.

Datasets:
  - Diabetes : https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
  - Heart    : https://www.kaggle.com/datasets/ronitf/heart-disease-uci

Run once:  python models/train_models.py
Outputs saved to models/saved/
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

SAVE_DIR = os.path.join(os.path.dirname(__file__), "saved")
os.makedirs(SAVE_DIR, exist_ok=True)

# ── Synthetic dataset generation (used when real CSVs are absent) ─────────────

def generate_diabetes_data(n=1000, seed=42):
    """Mirrors Pima Indians columns with realistic distributions."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "Pregnancies":              rng.integers(0, 17, n),
        "Glucose":                  rng.normal(120, 32, n).clip(50, 300),
        "BloodPressure":            rng.normal(70, 12, n).clip(40, 130),
        "SkinThickness":            rng.normal(20, 15, n).clip(0, 99),
        "Insulin":                  rng.normal(80, 115, n).clip(0, 850),
        "BMI":                      rng.normal(32, 7, n).clip(15, 67),
        "DiabetesPedigreeFunction": rng.uniform(0.08, 2.4, n),
        "Age":                      rng.integers(21, 81, n).astype(float),
    })
    # synthetic label influenced by glucose and BMI
    log_odds = -6 + 0.04*df["Glucose"] + 0.07*df["BMI"] + 0.02*df["Age"]
    prob = 1 / (1 + np.exp(-log_odds))
    df["Outcome"] = (rng.uniform(0, 1, n) < prob).astype(int)
    return df


def generate_heart_data(n=1000, seed=42):
    """Mirrors UCI Heart Disease columns."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age":      rng.integers(29, 77, n).astype(float),
        "sex":      rng.integers(0, 2, n).astype(float),
        "cp":       rng.integers(0, 4, n).astype(float),
        "trestbps": rng.normal(131, 17, n).clip(90, 200),
        "chol":     rng.normal(246, 52, n).clip(120, 600),
        "fbs":      (rng.uniform(0,1,n) > 0.85).astype(float),
        "restecg":  rng.integers(0, 3, n).astype(float),
        "thalach":  rng.normal(150, 23, n).clip(70, 210),
        "exang":    (rng.uniform(0,1,n) > 0.68).astype(float),
        "oldpeak":  rng.exponential(1.0, n).clip(0, 6.2),
        "slope":    rng.integers(0, 3, n).astype(float),
        "ca":       rng.integers(0, 4, n).astype(float),
        "thal":     rng.choice([0, 1, 2, 3], n).astype(float),
    })
    log_odds = -5 + 0.04*df["age"] + 0.01*df["chol"] - 0.02*df["thalach"]
    prob = 1 / (1 + np.exp(-log_odds))
    df["target"] = (rng.uniform(0, 1, n) < prob).astype(int)
    return df


# ── Load or generate data ─────────────────────────────────────────────────────

def load_dataset(csv_path, generator_fn):
    if os.path.exists(csv_path):
        print(f"  Loading real data: {csv_path}")
        return pd.read_csv(csv_path)
    print(f"  '{csv_path}' not found — using synthetic data.")
    return generator_fn()


# ── Training pipeline ─────────────────────────────────────────────────────────

def train_and_save(df, feature_cols, target_col, prefix):
    X = df[feature_cols].fillna(df[feature_cols].median())
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    models = {
        "logistic":  LogisticRegression(max_iter=1000),
        "tree":      DecisionTreeClassifier(max_depth=6, random_state=42),
        "rf":        RandomForestClassifier(n_estimators=100, random_state=42),
    }

    best_acc, best_name = 0, ""
    results = {}
    for name, clf in models.items():
        clf.fit(X_train_s, y_train)
        acc = clf.score(X_test_s, y_test)
        results[name] = {
            "accuracy":  round(acc, 4),
            "report":    classification_report(y_test, clf.predict(X_test_s)),
            "confusion": confusion_matrix(y_test, clf.predict(X_test_s)).tolist(),
        }
        print(f"    {prefix} | {name:12s} | acc={acc:.4f}")
        if acc > best_acc:
            best_acc, best_name = acc, name

    # Persist best model (Random Forest), scaler, feature list
    best_clf = models[best_name]
    joblib.dump(best_clf,     os.path.join(SAVE_DIR, f"{prefix}_model.pkl"))
    joblib.dump(scaler,       os.path.join(SAVE_DIR, f"{prefix}_scaler.pkl"))
    joblib.dump(feature_cols, os.path.join(SAVE_DIR, f"{prefix}_features.pkl"))
    joblib.dump(results,      os.path.join(SAVE_DIR, f"{prefix}_results.pkl"))
    # Always save RF separately so feature_importance is always available
    joblib.dump(models["rf"], os.path.join(SAVE_DIR, f"{prefix}_rf.pkl"))
    print(f"  Best: {best_name} ({best_acc:.4f}) saved.\n")
    return best_clf, scaler, feature_cols


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n=== Training Diabetes Model ===")
    d_df = load_dataset("data/diabetes.csv", generate_diabetes_data)
    d_features = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
                  "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
    train_and_save(d_df, d_features, "Outcome", "diabetes")

    print("=== Training Heart Disease Model ===")
    h_df = load_dataset("data/heart.csv", generate_heart_data)
    h_features = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                  "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
    train_and_save(h_df, h_features, "target", "heart")

    print("All models trained and saved to models/saved/")
