"""Generates a downloadable PDF health report using ReportLab."""

import datetime
import io
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)


# Colour palette
BLUE   = colors.HexColor("#2980b9")
LBLUE  = colors.HexColor("#d6eaf8")
GREEN  = colors.HexColor("#27ae60")
RED    = colors.HexColor("#e74c3c")
GREY   = colors.HexColor("#7f8c8d")
WHITE  = colors.white
BLACK  = colors.black


def generate_pdf_report(user_data: dict, results: dict) -> bytes:
    """
    user_data : dict of user inputs  (age, weight, height, waist, heart_rate, cholesterol, glucose)
    results   : dict with bmi, bmi_category, health_score, health_score_cat,
                health_age, risk_level, diabetes_risk, heart_risk, recommendations
    Returns PDF as bytes.
    """
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            leftMargin=20*mm, rightMargin=20*mm,
                            topMargin=18*mm, bottomMargin=18*mm)

    styles = getSampleStyleSheet()
    story  = []

    # ── Styles ────────────────────────────────────────────────────────────────
    title_style = ParagraphStyle("title", fontSize=20, textColor=WHITE,
                                 fontName="Helvetica-Bold", alignment=1,
                                 spaceAfter=0)
    h2_style    = ParagraphStyle("h2", fontSize=13, textColor=BLUE,
                                 fontName="Helvetica-Bold", spaceBefore=10, spaceAfter=4)
    body_style  = ParagraphStyle("body", fontSize=10, fontName="Helvetica",
                                 leading=15)
    small_style = ParagraphStyle("small", fontSize=8, textColor=GREY,
                                 fontName="Helvetica-Oblique", alignment=1)

    # ── Title Banner ─────────────────────────────────────────────────────────
    title_table = Table(
        [[Paragraph("Personalized Health Report", title_style)]],
        colWidths=[170*mm]
    )
    title_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), BLUE),
        ("TOPPADDING",    (0,0), (-1,-1), 10),
        ("BOTTOMPADDING", (0,0), (-1,-1), 10),
        ("ROUNDEDCORNERS", [6]),
    ]))
    story.append(title_table)
    story.append(Spacer(1, 4*mm))

    # Date
    now = datetime.datetime.now().strftime("%d %B %Y, %I:%M %p")
    story.append(Paragraph(f"Generated: {now}", small_style))
    story.append(Spacer(1, 4*mm))

    # ── Helper: key-value table ───────────────────────────────────────────────
    def kv_table(rows_data):
        """rows_data: list of (label, value) strings."""
        tbl = Table(
            [[Paragraph(f"<b>{lbl}</b>", body_style),
              Paragraph(str(val), body_style)] for lbl, val in rows_data],
            colWidths=[70*mm, 100*mm]
        )
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), LBLUE),
            ("ROWBACKGROUNDS", (0,0), (-1,-1), [WHITE, LBLUE]),
            ("GRID", (0,0), (-1,-1), 0.3, GREY),
            ("TOPPADDING",    (0,0), (-1,-1), 4),
            ("BOTTOMPADDING", (0,0), (-1,-1), 4),
        ]))
        return tbl

    # ── Personal Information ─────────────────────────────────────────────────
    story.append(Paragraph("Personal Information", h2_style))
    story.append(HRFlowable(width="100%", thickness=1, color=BLUE))
    story.append(Spacer(1, 2*mm))
    story.append(kv_table([
        ("Age",               f"{user_data.get('age')} years"),
        ("Weight",            f"{user_data.get('weight')} kg"),
        ("Height",            f"{user_data.get('height')} cm"),
        ("Waist Circumference", f"{user_data.get('waist', 'N/A')} cm"),
    ]))
    story.append(Spacer(1, 4*mm))

    # ── Vitals ────────────────────────────────────────────────────────────────
    story.append(Paragraph("Vitals & Biomarkers", h2_style))
    story.append(HRFlowable(width="100%", thickness=1, color=BLUE))
    story.append(Spacer(1, 2*mm))
    story.append(kv_table([
        ("Heart Rate",    f"{user_data.get('heart_rate')} bpm"),
        ("Cholesterol",   f"{user_data.get('cholesterol')} mg/dL"),
        ("Glucose",       f"{user_data.get('glucose')} mg/dL"),
    ]))
    story.append(Spacer(1, 4*mm))

    # ── Health Assessment ─────────────────────────────────────────────────────
    story.append(Paragraph("Health Assessment Results", h2_style))
    story.append(HRFlowable(width="100%", thickness=1, color=BLUE))
    story.append(Spacer(1, 2*mm))

    risk = results.get("risk_level", "")
    risk_color = {"High": "#e74c3c", "Medium": "#f39c12", "Low": "#27ae60"}.get(risk, "#000000")

    story.append(kv_table([
        ("BMI",              f"{results.get('bmi')}  ({results.get('bmi_category', '')})"),
        ("Health Score",     f"{results.get('health_score')}/100  — {results.get('health_score_cat', '')}"),
        ("Lifestyle Age",    f"{results.get('health_age')} years"),
        ("Overall Risk",     f'<font color="{risk_color}"><b>{risk.upper()}</b></font>'),
        ("Diabetes Risk",    results.get("diabetes_risk", "")),
        ("Heart Disease Risk", results.get("heart_risk", "")),
    ]))
    story.append(Spacer(1, 4*mm))

    # ── Recommendations ───────────────────────────────────────────────────────
    recs = results.get("recommendations", {})
    if recs:
        story.append(Paragraph("Personalised Recommendations", h2_style))
        story.append(HRFlowable(width="100%", thickness=1, color=BLUE))
        story.append(Spacer(1, 2*mm))

        icons = {"diet": "Diet", "exercise": "Exercise", "sleep": "Sleep",
                 "stress": "Stress Management", "medical": "Medical"}
        for cat, items in recs.items():
            if items:
                story.append(Paragraph(f"<b>{icons.get(cat, cat.title())}</b>", body_style))
                for item in items:
                    # Strip emoji for PDF safety
                    safe = item.encode("ascii", "ignore").decode("ascii").strip()
                    story.append(Paragraph(f"&nbsp;&nbsp;&bull; {safe}", body_style))
                story.append(Spacer(1, 2*mm))

    story.append(Spacer(1, 6*mm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=GREY))
    story.append(Spacer(1, 2*mm))
    story.append(Paragraph(
        "Disclaimer: This report is for educational purposes only and is not a substitute for professional medical advice.",
        small_style
    ))

    doc.build(story)
    return buf.getvalue()
