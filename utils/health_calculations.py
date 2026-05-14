"""
Utility functions for health calculations: BMI, health score, health age.
All functions are pure (no side effects) and reusable across modules.
"""

import numpy as np


# ── BMI ──────────────────────────────────────────────────────────────────────

def calculate_bmi(weight_kg: float, height_cm: float) -> float:
    height_m = height_cm / 100
    return round(weight_kg / (height_m ** 2), 2)


def bmi_category(bmi: float) -> str:
    if bmi < 18.5:
        return "Underweight"
    elif bmi < 25:
        return "Normal"
    elif bmi < 30:
        return "Overweight"
    else:
        return "Obese"


# ── Health Score (0–100) ──────────────────────────────────────────────────────

def calculate_health_score(bmi, sleep_hrs, stress_level, smoking, exercise_days,
                           cholesterol, glucose) -> int:
    """
    Rule-based health score. Higher is better.
    Each component contributes a weighted sub-score.
    """
    score = 100

    # BMI penalty
    if bmi < 18.5 or bmi >= 30:
        score -= 20
    elif bmi >= 25:
        score -= 10

    # Sleep (7-9 hrs optimal)
    if sleep_hrs < 6 or sleep_hrs > 10:
        score -= 15
    elif sleep_hrs < 7:
        score -= 7

    # Stress (scale 1-10, lower is better)
    score -= int((stress_level / 10) * 15)

    # Smoking
    if smoking == 1:
        score -= 20

    # Exercise (days/week, more is better)
    score += min(exercise_days * 2, 10)  # max bonus +10

    # Cholesterol (<200 ideal)
    if cholesterol > 240:
        score -= 15
    elif cholesterol > 200:
        score -= 7

    # Glucose (<100 ideal)
    if glucose > 126:
        score -= 15
    elif glucose > 100:
        score -= 7

    return max(0, min(100, score))


def health_score_category(score: int) -> str:
    if score >= 80:
        return "Excellent"
    elif score >= 60:
        return "Moderate"
    else:
        return "High Risk"


# ── Health / Lifestyle Age ────────────────────────────────────────────────────

def calculate_health_age(actual_age, bmi, sleep_hrs, stress_level, smoking,
                         exercise_days, cholesterol, heart_rate) -> float:
    """
    Adjusts chronological age based on lifestyle factors.
    Positive adjustments age you; negative ones reduce perceived age.
    """
    adjustment = 0.0

    # BMI
    if bmi >= 30:
        adjustment += 5
    elif bmi >= 25:
        adjustment += 2
    elif bmi < 18.5:
        adjustment += 2

    # Sleep
    if sleep_hrs < 6:
        adjustment += 4
    elif sleep_hrs > 9:
        adjustment += 1
    elif 7 <= sleep_hrs <= 8:
        adjustment -= 2

    # Stress
    adjustment += (stress_level - 5) * 0.5  # neutral at 5

    # Smoking
    if smoking == 1:
        adjustment += 8

    # Exercise
    adjustment -= min(exercise_days * 0.7, 4)  # max benefit -4 yrs

    # Cholesterol
    if cholesterol > 240:
        adjustment += 4
    elif cholesterol > 200:
        adjustment += 2

    # Resting heart rate (60-80 normal)
    if heart_rate > 100:
        adjustment += 3
    elif heart_rate < 60:
        adjustment -= 1

    return round(actual_age + adjustment, 1)
