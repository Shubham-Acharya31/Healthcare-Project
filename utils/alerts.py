"""Emergency alert thresholds for dangerous vitals."""


def check_alerts(glucose, cholesterol, heart_rate, systolic_bp=None):
    """Returns list of (level, message) tuples. level: 'critical' or 'warning'."""
    alerts = []

    if glucose >= 300:
        alerts.append(("critical", f"🚨 Glucose {glucose} mg/dL — CRITICAL. Seek emergency care immediately."))
    elif glucose >= 200:
        alerts.append(("warning", f"⚠️ Glucose {glucose} mg/dL — Dangerously high. Contact your doctor today."))
    elif glucose >= 126:
        alerts.append(("warning", f"⚠️ Fasting glucose {glucose} mg/dL — Diabetic range. Medical review needed."))

    if cholesterol >= 300:
        alerts.append(("critical", f"🚨 Cholesterol {cholesterol} mg/dL — Severely elevated. Immediate medical review."))
    elif cholesterol >= 240:
        alerts.append(("warning", f"⚠️ Cholesterol {cholesterol} mg/dL — High. Lipid panel and lifestyle changes recommended."))

    if heart_rate >= 130:
        alerts.append(("critical", f"🚨 Heart rate {heart_rate} bpm — Dangerously high. Seek medical care."))
    elif heart_rate >= 100:
        alerts.append(("warning", f"⚠️ Resting heart rate {heart_rate} bpm — Elevated (tachycardia). Consult a doctor."))
    elif heart_rate < 50:
        alerts.append(("warning", f"⚠️ Resting heart rate {heart_rate} bpm — Low (bradycardia). Consult a doctor."))

    return alerts
