"""
Inference wrapper.
Loads pre-trained models and provides predict() functions with
family-history weighted risk adjustment.
"""

import os
import joblib
import numpy as np
import pandas as pd

SAVE_DIR = os.path.join(os.path.dirname(__file__), "saved")


def _load(prefix):
    """Load model, scaler, and feature list for a given prefix."""
    try:
        model    = joblib.load(os.path.join(SAVE_DIR, f"{prefix}_model.pkl"))
        scaler   = joblib.load(os.path.join(SAVE_DIR, f"{prefix}_scaler.pkl"))
        features = joblib.load(os.path.join(SAVE_DIR, f"{prefix}_features.pkl"))
        return model, scaler, features
    except FileNotFoundError:
        return None, None, None


def predict_diabetes(glucose, bmi, age, pregnancies=0, blood_pressure=72,
                     skin_thickness=20, insulin=80, pedigree=0.5,
                     family_history=0) -> dict:
    """
    Returns dict with probability, label, adjusted_prob, risk_label.
    family_history: 0 or 1 (adds +10 % to base probability)
    """
    model, scaler, features = _load("diabetes")

    # Fallback rule-based if model not yet trained
    if model is None:
        prob = _rule_based_diabetes(glucose, bmi, age)
    else:
        row = pd.DataFrame([[pregnancies, glucose, blood_pressure, skin_thickness,
                              insulin, bmi, pedigree, age]], columns=features)
        row_s = scaler.transform(row)
        prob  = float(model.predict_proba(row_s)[0][1])

    # Family history adjustment (+10 % capped at 0.95)
    adj_prob = min(0.95, prob + 0.10 * family_history)

    return {
        "probability":      round(prob, 3),
        "adjusted_prob":    round(adj_prob, 3),
        "label":            "Positive" if adj_prob >= 0.5 else "Negative",
        "risk_label":       _risk_label(adj_prob),
    }


def predict_heart(age, sex, cp, trestbps, chol, fbs, restecg, thalach,
                  exang, oldpeak, slope, ca, thal,
                  family_history=0) -> dict:
    model, scaler, features = _load("heart")

    if model is None:
        prob = _rule_based_heart(chol, trestbps, age)
    else:
        row = pd.DataFrame([[age, sex, cp, trestbps, chol, fbs, restecg,
                             thalach, exang, oldpeak, slope, ca, thal]],
                           columns=features)
        row_s = scaler.transform(row)
        prob  = float(model.predict_proba(row_s)[0][1])

    adj_prob = min(0.95, prob + 0.10 * family_history)

    return {
        "probability":   round(prob, 3),
        "adjusted_prob": round(adj_prob, 3),
        "label":         "Positive" if adj_prob >= 0.5 else "Negative",
        "risk_label":    _risk_label(adj_prob),
    }


def overall_risk(diabetes_result: dict, heart_result: dict, health_score: int) -> str:
    max_prob = max(diabetes_result["adjusted_prob"], heart_result["adjusted_prob"])
    if max_prob >= 0.6 or health_score < 50:
        return "High"
    elif max_prob >= 0.35 or health_score < 70:
        return "Medium"
    return "Low"


def get_feature_importance(prefix="diabetes"):
    """Returns list of (feature_name, importance) sorted desc. Always uses RF."""
    _, _, features = _load(prefix)
    if features is None:
        return []
    try:
        rf = joblib.load(os.path.join(SAVE_DIR, f"{prefix}_rf.pkl"))
    except FileNotFoundError:
        model, _, _ = _load(prefix)
        rf = model  # fallback
    if rf is None or not hasattr(rf, "feature_importances_"):
        return []
    importances = rf.feature_importances_
    return sorted(zip(features, importances), key=lambda x: x[1], reverse=True)


# ── Rule-based fallbacks (used before models are trained) ────────────────────

def _rule_based_diabetes(glucose, bmi, age):
    score = (glucose / 300) * 0.5 + (bmi / 50) * 0.3 + (age / 100) * 0.2
    return min(0.9, score)


def _rule_based_heart(chol, bp, age):
    score = (chol / 400) * 0.4 + (bp / 200) * 0.3 + (age / 100) * 0.3
    return min(0.9, score)


def _risk_label(prob):
    if prob < 0.35:
        return "Low"
    elif prob < 0.6:
        return "Medium"
    return "High"
