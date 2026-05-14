"""
Rule-based recommendation engine.
Returns categorised recommendations based on user health profile.
"""


def get_recommendations(bmi, sleep_hrs, stress_level, smoking, exercise_days,
                        cholesterol, glucose, heart_rate, age):
    recs = {
        "diet": [],
        "exercise": [],
        "sleep": [],
        "stress": [],
        "medical": [],
    }

    # ── Diet ─────────────────────────────────────────────────────────────────
    if bmi >= 30:
        recs["diet"].append("Create a 500 kcal/day caloric deficit with whole foods.")
        recs["diet"].append("Prioritise fibre-rich vegetables, legumes, and lean protein.")
    elif bmi >= 25:
        recs["diet"].append("Reduce refined carbs and sugary drinks.")
        recs["diet"].append("Include more leafy greens and high-satiety foods.")

    if cholesterol > 200:
        recs["diet"].append("Limit saturated fats (red meat, full-fat dairy). Choose omega-3 rich fish.")
        recs["diet"].append("Add oats, nuts, and plant sterols to your diet.")

    if glucose > 100:
        recs["diet"].append("Reduce simple sugars and white-flour products.")
        recs["diet"].append("Adopt a low-GI eating pattern; eat smaller, more frequent meals.")

    if not recs["diet"]:
        recs["diet"].append("Maintain your balanced diet — great work! Consider a Mediterranean-style pattern.")

    # ── Exercise ─────────────────────────────────────────────────────────────
    if exercise_days < 3:
        recs["exercise"].append("Aim for at least 150 min of moderate aerobic activity per week.")
        recs["exercise"].append("Start with 20-minute brisk walks 3×/week and build gradually.")
    elif exercise_days < 5:
        recs["exercise"].append("Add 1–2 strength-training sessions per week for metabolic health.")
    else:
        recs["exercise"].append("Excellent activity level! Ensure adequate rest days to prevent overtraining.")

    if bmi >= 30:
        recs["exercise"].append("Low-impact options (swimming, cycling) protect joints while burning calories.")

    # ── Sleep ─────────────────────────────────────────────────────────────────
    if sleep_hrs < 6:
        recs["sleep"].append("Sleep deprivation raises cortisol and cardiovascular risk — target 7–9 hrs.")
        recs["sleep"].append("Set a consistent bedtime, avoid screens 1 hr before bed.")
    elif sleep_hrs > 9:
        recs["sleep"].append("Excess sleep can indicate underlying fatigue — consult a doctor if chronic.")
    else:
        recs["sleep"].append("Good sleep duration! Improve quality with a cool, dark room.")

    # ── Stress ────────────────────────────────────────────────────────────────
    if stress_level >= 7:
        recs["stress"].append("High stress significantly elevates cardiovascular risk — prioritise relief.")
        recs["stress"].append("Practice 10-min daily mindfulness or diaphragmatic breathing.")
        recs["stress"].append("Consider speaking with a counsellor or therapist.")
    elif stress_level >= 5:
        recs["stress"].append("Moderate stress: try journaling, yoga, or nature walks.")
    else:
        recs["stress"].append("Low stress levels — maintain with hobbies, social connections, and rest.")

    # ── Medical ───────────────────────────────────────────────────────────────
    if smoking == 1:
        recs["medical"].append("🚨 Quit smoking — it's the single most impactful health improvement you can make.")
        recs["medical"].append("Nicotine replacement therapy or Varenicline can double quit success rates.")

    if age > 45 or cholesterol > 240 or glucose > 126:
        recs["medical"].append("Schedule annual blood work including lipid panel, HbA1c, and CBC.")

    if heart_rate > 100:
        recs["medical"].append("Resting heart rate > 100 bpm — consult a physician to rule out arrhythmia.")

    return recs
