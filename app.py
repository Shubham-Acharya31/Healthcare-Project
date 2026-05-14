"""
Personalized Preventive Healthcare Recommendation System
Run: streamlit run app.py  (from the project root folder)
"""

import sys, os
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import numpy as np

from utils.health_calculations import (
    calculate_bmi, bmi_category,
    calculate_health_score, health_score_category,
    calculate_health_age,
)
from utils.recommendations import get_recommendations
from utils.alerts import check_alerts
from utils.visualizations import (
    plot_bmi_gauge, plot_health_score_donut, plot_risk_bars,
    plot_feature_importance, plot_cholesterol, plot_glucose,
    plot_improvement_comparison,
)
from utils.report_generator import generate_pdf_report
from models.predictor import (
    predict_diabetes, predict_heart, overall_risk, get_feature_importance,
)

# ── Auto-train models if pkl files are missing ────────────────────────────────
def _ensure_models_trained():
    save_dir = os.path.join(PROJECT_ROOT, "models", "saved")
    needed   = ["diabetes_rf.pkl", "heart_rf.pkl",
                "diabetes_model.pkl", "heart_model.pkl"]
    if not all(os.path.exists(os.path.join(save_dir, f)) for f in needed):
        with st.spinner("First launch: training ML models (~10 sec)..."):
            import subprocess
            r = subprocess.run(
                [sys.executable,
                 os.path.join(PROJECT_ROOT, "models", "train_models.py")],
                capture_output=True, text=True, cwd=PROJECT_ROOT,
            )
            if r.returncode != 0:
                st.error("Model training failed. Run: python models/train_models.py")
                st.stop()

_ensure_models_trained()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HealthGuard AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main { background-color: #f0f4f8; }
    .risk-High   { color:#e74c3c; font-weight:bold; font-size:1.4em; }
    .risk-Medium { color:#f39c12; font-weight:bold; font-size:1.4em; }
    .risk-Low    { color:#27ae60; font-weight:bold; font-size:1.4em; }
    .alert-critical { background:#fde8e8; border-left:5px solid #e74c3c;
                      padding:10px; border-radius:6px; margin:6px 0; }
    .alert-warning  { background:#fef9e7; border-left:5px solid #f39c12;
                      padding:10px; border-radius:6px; margin:6px 0; }
</style>
""", unsafe_allow_html=True)

# ── Session state init ────────────────────────────────────────────────────────
# FIX for Bug 2: store all computed results in session_state so they survive
# slider interactions inside the simulator tab.
if "results_ready" not in st.session_state:
    st.session_state.results_ready = False

# ── Sidebar Inputs ────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/heart-health.png", width=60)
    st.title("HealthGuard AI")
    st.caption("Personalized Preventive Healthcare")
    st.divider()

    st.subheader("👤 Personal Information")
    age    = st.slider("Age (years)",              18, 90,  35)
    weight = st.slider("Weight (kg)",              30, 200, 70)
    height = st.slider("Height (cm)",             120, 220, 170)
    waist  = st.slider("Waist Circumference (cm)", 50, 160, 85)
    sex    = st.selectbox("Biological Sex", ["Male", "Female"])
    sex_num = 1 if sex == "Male" else 0

    st.divider()
    st.subheader("🩺 Vitals & Biomarkers")
    heart_rate  = st.slider("Resting Heart Rate (bpm)",           40, 140, 72)
    cholesterol = st.slider("Total Cholesterol (mg/dL)",         100, 400, 200)
    glucose     = st.slider("Fasting Glucose (mg/dL)",            50, 300, 90)
    blood_press = st.slider("Blood Pressure — Systolic (mmHg)",   80, 200, 120)

    st.divider()
    st.subheader("🌿 Lifestyle Factors")
    sleep         = st.slider("Sleep Duration (hrs/night)",          3, 12, 7)
    stress        = st.slider("Stress Level (1=low, 10=high)",       1, 10, 5)
    exercise_days = st.slider("Exercise Days per Week",              0,  7, 3)
    smoking       = st.selectbox("Smoking Status", ["Non-smoker", "Smoker"])
    smoking_num   = 1 if smoking == "Smoker" else 0
    alcohol       = st.selectbox("Alcohol Consumption",
                                 ["None", "Occasional", "Moderate", "Heavy"])

    st.divider()
    st.subheader("🧬 Family History")
    fam_diabetes = st.checkbox("Family history of Diabetes")
    fam_heart    = st.checkbox("Family history of Heart Disease")

    st.divider()
    analyse = st.button("🔍 Analyse My Health",
                        use_container_width=True, type="primary")

# ── Run analysis and store in session_state ───────────────────────────────────
if analyse:
    with st.spinner("Running health analysis..."):
        bmi         = calculate_bmi(weight, height)
        bmi_cat     = bmi_category(bmi)
        h_score     = calculate_health_score(bmi, sleep, stress, smoking_num,
                                             exercise_days, cholesterol, glucose)
        h_score_cat = health_score_category(h_score)
        h_age       = calculate_health_age(age, bmi, sleep, stress, smoking_num,
                                           exercise_days, cholesterol, heart_rate)

        d_result = predict_diabetes(
            glucose=glucose, bmi=bmi, age=age,
            pregnancies=0, blood_pressure=blood_press,
            skin_thickness=20, insulin=80, pedigree=0.5,
            family_history=int(fam_diabetes),
        )
        h_result = predict_heart(
            age=age, sex=sex_num, cp=1, trestbps=blood_press,
            chol=cholesterol, fbs=int(glucose > 120), restecg=0,
            thalach=heart_rate, exang=0, oldpeak=1.0,
            slope=1, ca=0, thal=2,
            family_history=int(fam_heart),
        )

        risk_level = overall_risk(d_result, h_result, h_score)
        alerts     = check_alerts(glucose, cholesterol, heart_rate)
        recs       = get_recommendations(bmi, sleep, stress, smoking_num,
                                         exercise_days, cholesterol, glucose,
                                         heart_rate, age)
        fi_d = [(n, float(v)) for n, v in get_feature_importance("diabetes")]
        fi_h = [(n, float(v)) for n, v in get_feature_importance("heart")]

    # Store everything so slider changes don't wipe the dashboard
    st.session_state.results_ready = True
    st.session_state.snap = {
        "bmi": bmi, "bmi_cat": bmi_cat,
        "h_score": h_score, "h_score_cat": h_score_cat,
        "h_age": h_age, "risk_level": risk_level,
        "d_result": d_result, "h_result": h_result,
        "alerts": alerts, "recs": recs,
        "fi_d": fi_d, "fi_h": fi_h,
        # raw inputs needed for the simulator
        "age": age, "weight": weight, "height": height, "waist": waist,
        "sex_num": sex_num, "heart_rate": heart_rate,
        "cholesterol": cholesterol, "glucose": glucose,
        "blood_press": blood_press, "sleep": sleep, "stress": stress,
        "exercise_days": exercise_days, "smoking_num": smoking_num,
        "fam_diabetes": fam_diabetes, "fam_heart": fam_heart,
    }

# ── Display dashboard from session_state ──────────────────────────────────────
if st.session_state.results_ready:
    S = st.session_state.snap   # shorthand

    # Emergency alerts
    if S["alerts"]:
        st.markdown("## 🚨 Health Alerts")
        for level, msg in S["alerts"]:
            cls = "alert-critical" if level == "critical" else "alert-warning"
            st.markdown(f'<div class="{cls}">{msg}</div>', unsafe_allow_html=True)

    st.markdown("## 📊 Your Health Dashboard")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("BMI", S["bmi"], S["bmi_cat"])
    c2.metric("Health Score", f"{S['h_score']}/100", S["h_score_cat"])
    delta_age = round(S["h_age"] - S["age"], 1)
    c3.metric("Lifestyle Age", f"{S['h_age']} yrs",
              f"{'↑' if delta_age >= 0 else '↓'} {abs(delta_age)} yrs vs actual")
    icons = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}
    c4.metric("Overall Risk", f"{icons[S['risk_level']]} {S['risk_level']}")

    st.divider()

    tabs = st.tabs([
        "📈 Charts", "🧠 Disease Risk", "💡 Recommendations",
        "🔬 Explainability", "⚙️ Simulator", "📥 Report"
    ])

    # ── Tab 1: Charts ─────────────────────────────────────────────────────────
    with tabs[0]:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("BMI")
            st.pyplot(plot_bmi_gauge(S["bmi"]))
            st.subheader("Cholesterol")
            st.pyplot(plot_cholesterol(S["cholesterol"]))
        with col2:
            st.subheader("Health Score")
            st.pyplot(plot_health_score_donut(S["h_score"]))
            st.subheader("Glucose")
            st.pyplot(plot_glucose(S["glucose"]))

    # ── Tab 2: Disease Risk ───────────────────────────────────────────────────
    with tabs[1]:
        st.subheader("Disease Risk Probabilities")
        st.pyplot(plot_risk_bars(
            S["d_result"]["adjusted_prob"],
            S["h_result"]["adjusted_prob"]
        ))
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### 🩸 Diabetes")
            st.progress(S["d_result"]["adjusted_prob"])
            st.markdown(f"**Base:** {S['d_result']['probability']*100:.1f}%")
            st.markdown(f"**Family-adjusted:** {S['d_result']['adjusted_prob']*100:.1f}%")
            lbl = S["d_result"]["risk_label"]
            st.markdown(f'<span class="risk-{lbl}">{lbl} Risk</span>',
                        unsafe_allow_html=True)
        with col2:
            st.markdown("### ❤️ Heart Disease")
            st.progress(S["h_result"]["adjusted_prob"])
            st.markdown(f"**Base:** {S['h_result']['probability']*100:.1f}%")
            st.markdown(f"**Family-adjusted:** {S['h_result']['adjusted_prob']*100:.1f}%")
            lbl = S["h_result"]["risk_label"]
            st.markdown(f'<span class="risk-{lbl}">{lbl} Risk</span>',
                        unsafe_allow_html=True)

    # ── Tab 3: Recommendations ────────────────────────────────────────────────
    with tabs[2]:
        st.subheader("💡 Personalised Recommendations")
        icons_map = {"diet": "🥗", "exercise": "🏃", "sleep": "😴",
                     "stress": "🧘", "medical": "🏥"}
        for cat, items in S["recs"].items():
            if items:
                with st.expander(
                    f"{icons_map.get(cat,'📌')} {cat.capitalize()} Recommendations",
                    expanded=True
                ):
                    for item in items:
                        st.markdown(f"- {item}")

    # ── Tab 4: Explainability ─────────────────────────────────────────────────
    with tabs[3]:
        st.subheader("🔬 Feature Importance — Diabetes Model")
        if S["fi_d"]:
            st.pyplot(plot_feature_importance(
                S["fi_d"], "Diabetes — Feature Importance (Random Forest)"))
        else:
            st.warning("Feature importance unavailable. Re-run: python models/train_models.py")

        st.subheader("🔬 Feature Importance — Heart Disease Model")
        if S["fi_h"]:
            st.pyplot(plot_feature_importance(
                S["fi_h"], "Heart Disease — Feature Importance (Random Forest)"))
        else:
            st.warning("Feature importance unavailable. Re-run: python models/train_models.py")

        st.info("Features with longer bars contributed more to the prediction. "
                "Glucose and BMI dominate diabetes; cholesterol and age dominate heart disease.")

        st.subheader("📋 Prediction Reasoning")
        bmi = S["bmi"]
        reasons = []
        if bmi >= 30:             reasons.append("⚠️ BMI indicates obesity — key risk factor.")
        if S["glucose"] >= 126:   reasons.append("⚠️ Fasting glucose in diabetic range.")
        if S["cholesterol"] > 240:reasons.append("⚠️ High cholesterol elevates cardiac risk.")
        if S["smoking_num"]:      reasons.append("⚠️ Smoking significantly increases all risks.")
        if S["sleep"] < 6:        reasons.append("⚠️ Poor sleep raises metabolic and cardiac risk.")
        if S["stress"] >= 7:      reasons.append("⚠️ High stress linked to hypertension.")
        if S["exercise_days"] >= 4:reasons.append("✅ Regular exercise is highly protective.")
        if not reasons:            reasons = ["✅ No major individual risk factors detected."]
        for r in reasons:
            st.markdown(r)

    # ── Tab 5: Improvement Simulator ──────────────────────────────────────────
    with tabs[4]:
        st.subheader("⚙️ Lifestyle Improvement Simulator")
        st.caption("Adjust the sliders below, then click **Run Simulation**.")

        # FIX: these sliders use unique keys and live INSIDE the tab.
        # Results are stored in session_state so other slider interactions
        # (sidebar) don't reset the page.
        col1, col2 = st.columns(2)
        with col1:
            sim_sleep = st.slider(
                "Improved Sleep (hrs)", 3, 12,
                min(S["sleep"] + 1, 9), key="sim_sleep")
            sim_stress = st.slider(
                "Reduced Stress Level", 1, 10,
                max(S["stress"] - 2, 1), key="sim_stress")
        with col2:
            sim_exercise = st.slider(
                "Exercise Days/Week", 0, 7,
                min(S["exercise_days"] + 2, 7), key="sim_ex")
            sim_smoking = st.selectbox(
                "Smoking", ["Non-smoker", "Smoker"],
                index=S["smoking_num"], key="sim_smoke")
            sim_smoke_n = 1 if sim_smoking == "Smoker" else 0

        if st.button("▶ Run Simulation", key="run_sim"):
            bmi = S["bmi"]
            sim_score = calculate_health_score(
                bmi, sim_sleep, sim_stress, sim_smoke_n,
                sim_exercise, S["cholesterol"], S["glucose"])
            sim_d = predict_diabetes(
                glucose=S["glucose"], bmi=bmi, age=S["age"],
                family_history=int(S["fam_diabetes"]))
            sim_h = predict_heart(
                age=S["age"], sex=S["sex_num"], cp=1,
                trestbps=S["blood_press"], chol=S["cholesterol"],
                fbs=int(S["glucose"] > 120), restecg=0,
                thalach=S["heart_rate"], exang=0, oldpeak=1.0,
                slope=1, ca=0, thal=2,
                family_history=int(S["fam_heart"]))
            sim_h_age = calculate_health_age(
                S["age"], bmi, sim_sleep, sim_stress, sim_smoke_n,
                sim_exercise, S["cholesterol"], S["heart_rate"])

            before = {
                "health_score": S["h_score"],
                "d_prob": S["d_result"]["adjusted_prob"],
                "h_prob": S["h_result"]["adjusted_prob"],
            }
            after = {
                "health_score": sim_score,
                "d_prob": sim_d["adjusted_prob"],
                "h_prob": sim_h["adjusted_prob"],
            }
            st.pyplot(plot_improvement_comparison(before, after))

            delta_score = sim_score - S["h_score"]
            delta_age   = round(S["h_age"] - sim_h_age, 1)
            ca, cb, cc = st.columns(3)
            ca.metric("New Health Score", f"{sim_score}/100",
                      f"{'↑' if delta_score>=0 else '↓'} {abs(delta_score)} pts")
            cb.metric("New Lifestyle Age", f"{sim_h_age} yrs",
                      f"{'↓' if delta_age>=0 else '↑'} {abs(delta_age)} yrs")
            cc.metric("New Health Category", health_score_category(sim_score))

    # ── Tab 6: Report ─────────────────────────────────────────────────────────
    with tabs[5]:
        st.subheader("📥 Download Health Report")
        user_data = {
            "age": S["age"], "weight": S["weight"],
            "height": S["height"], "waist": S["waist"],
            "heart_rate": S["heart_rate"],
            "cholesterol": S["cholesterol"], "glucose": S["glucose"],
        }
        results = {
            "bmi": S["bmi"], "bmi_category": S["bmi_cat"],
            "health_score": S["h_score"], "health_score_cat": S["h_score_cat"],
            "health_age": S["h_age"], "risk_level": S["risk_level"],
            "diabetes_risk": S["d_result"]["risk_label"],
            "heart_risk":    S["h_result"]["risk_label"],
            "recommendations": S["recs"],
        }
        pdf_bytes = generate_pdf_report(user_data, results)
        st.download_button(
            label="⬇️ Download PDF Report",
            data=pdf_bytes,
            file_name="health_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
        st.caption("Summarises your health profile and personalised recommendations.")

else:
    # ── Landing page ──────────────────────────────────────────────────────────
    st.markdown("""
    # 🏥 HealthGuard AI
    ### Personalized Preventive Healthcare Recommendation System

    **What this app does:**
    - 📊 Calculates BMI, Health Score (0–100), and Lifestyle Age
    - 🤖 Predicts Diabetes & Heart Disease risk (Logistic Regression, Decision Tree, Random Forest)
    - 🧬 Adjusts risk for family history
    - 💡 Personalised diet, exercise, sleep & stress recommendations
    - 🔬 Feature importance explainability
    - ⚙️ Lifestyle improvement simulator
    - 📥 Downloadable PDF health report

    ---
    👈 **Fill in your details in the sidebar and click *Analyse My Health*.**
    """)
    col1, col2, col3 = st.columns(3)
    col1.info("**Inputs**\nAge, vitals, lifestyle, family history")
    col2.success("**ML Models**\nLogistic Regression · Decision Tree · Random Forest")
    col3.warning("**Outputs**\nRisk · Recommendations · PDF Report")
