"""
All chart-generation functions.
Each returns a matplotlib Figure so Streamlit can display it with st.pyplot().
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


PALETTE = {
    "Low":    "#2ecc71",
    "Medium": "#f39c12",
    "High":   "#e74c3c",
    "accent": "#2980b9",
    "bg":     "#f8f9fa",
}


def _base_fig(figsize=(7, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])
    return fig, ax


# ── BMI Gauge ─────────────────────────────────────────────────────────────────

def plot_bmi_gauge(bmi: float):
    fig, ax = _base_fig((6, 3))
    zones = [
        (0, 18.5,  "#3498db", "Underweight"),
        (18.5, 25, "#2ecc71", "Normal"),
        (25, 30,   "#f39c12", "Overweight"),
        (30, 45,   "#e74c3c", "Obese"),
    ]
    for lo, hi, color, label in zones:
        ax.barh(0, hi - lo, left=lo, color=color, edgecolor="white",
                height=0.5, label=label)

    ax.axvline(bmi, color="black", linewidth=3, ymin=0.1, ymax=0.9)
    ax.text(bmi, 0.35, f"{bmi}", ha="center", va="bottom", fontsize=12, fontweight="bold")

    ax.set_xlim(10, 45)
    ax.set_ylim(-0.5, 0.8)
    ax.set_yticks([])
    ax.set_xlabel("BMI", fontsize=11)
    ax.set_title("BMI Gauge", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


# ── Health Score Donut ────────────────────────────────────────────────────────

def plot_health_score_donut(score: int):
    fig, ax = plt.subplots(figsize=(4, 4))
    fig.patch.set_facecolor(PALETTE["bg"])

    color = PALETTE["Low"] if score >= 80 else (PALETTE["Medium"] if score >= 60 else PALETTE["High"])
    remaining = 100 - score
    ax.pie([score, remaining],
           colors=[color, "#dfe6e9"],
           startangle=90,
           counterclock=False,
           wedgeprops={"width": 0.4, "edgecolor": "white"})

    ax.text(0, 0, f"{score}\n/100", ha="center", va="center",
            fontsize=16, fontweight="bold", color=color)
    ax.set_title("Health Score", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


# ── Risk Probability Bar ──────────────────────────────────────────────────────

def plot_risk_bars(diabetes_prob: float, heart_prob: float):
    fig, ax = _base_fig((6, 3))
    labels = ["Diabetes Risk", "Heart Disease Risk"]
    probs  = [diabetes_prob * 100, heart_prob * 100]
    colors = [PALETTE["High"] if p >= 60 else (PALETTE["Medium"] if p >= 35 else PALETTE["Low"])
              for p in probs]

    bars = ax.barh(labels, probs, color=colors, edgecolor="white", height=0.4)
    for bar, p in zip(bars, probs):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                f"{p:.1f}%", va="center", fontsize=11)

    ax.set_xlim(0, 110)
    ax.set_xlabel("Risk Probability (%)", fontsize=11)
    ax.set_title("Disease Risk Assessment", fontsize=13, fontweight="bold")
    ax.axvline(50, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    fig.tight_layout()
    return fig


# ── Feature Importance ────────────────────────────────────────────────────────

def plot_feature_importance(importance_list: list, title="Feature Importance"):
    """importance_list: [(feature_name, importance), ...]"""
    if not importance_list:
        fig, ax = _base_fig()
        ax.text(0.5, 0.5, "Train models first", ha="center", va="center")
        return fig

    names   = [x[0] for x in importance_list[:8]]
    values  = [x[1] for x in importance_list[:8]]
    colors  = [PALETTE["accent"]] * len(names)

    fig, ax = _base_fig((7, 4))
    bars = ax.barh(names[::-1], values[::-1], color=colors[::-1], edgecolor="white")
    ax.set_xlabel("Importance Score", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    for bar, val in zip(bars, values[::-1]):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=9)
    fig.tight_layout()
    return fig


# ── Cholesterol & Glucose Reference ──────────────────────────────────────────

def plot_biomarker_gauge(value: float, label: str, ranges: list):
    """
    ranges: [(lo, hi, color, label), ...]  — ordered zones
    """
    fig, ax = _base_fig((6, 2.5))
    for lo, hi, color, zone_label in ranges:
        ax.barh(0, hi - lo, left=lo, color=color, height=0.4, label=zone_label)

    ax.axvline(value, color="black", linewidth=3, ymin=0.05, ymax=0.95)
    ax.text(value, 0.25, f"{value:.0f}", ha="center", fontsize=11, fontweight="bold")
    ax.set_yticks([])
    ax.set_title(f"{label} Level", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlim(ranges[0][0], ranges[-1][1])
    fig.tight_layout()
    return fig


def plot_cholesterol(cholesterol: float):
    ranges = [
        (100, 200, "#2ecc71", "Desirable"),
        (200, 240, "#f39c12", "Borderline"),
        (240, 400, "#e74c3c", "High"),
    ]
    return plot_biomarker_gauge(cholesterol, "Cholesterol (mg/dL)", ranges)


def plot_glucose(glucose: float):
    ranges = [
        (50,  100, "#2ecc71", "Normal"),
        (100, 126, "#f39c12", "Pre-diabetic"),
        (126, 300, "#e74c3c", "Diabetic Range"),
    ]
    return plot_biomarker_gauge(glucose, "Fasting Glucose (mg/dL)", ranges)


# ── Improvement Simulator Comparison ─────────────────────────────────────────

def plot_improvement_comparison(before: dict, after: dict):
    metrics   = ["Health Score", "Diabetes Risk %", "Heart Risk %"]
    b_vals    = [before["health_score"], before["d_prob"]*100, before["h_prob"]*100]
    a_vals    = [after["health_score"],  after["d_prob"]*100,  after["h_prob"]*100]

    x   = np.arange(len(metrics))
    fig, ax = _base_fig((7, 4))
    w = 0.35
    ax.bar(x - w/2, b_vals, w, label="Before", color="#e74c3c", alpha=0.8)
    ax.bar(x + w/2, a_vals, w, label="After",  color="#2ecc71", alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Value")
    ax.set_title("Improvement Simulator — Before vs After", fontsize=12, fontweight="bold")
    ax.legend()
    for bars in [ax.patches[:3], ax.patches[3:]]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.5,
                    f"{h:.1f}", ha="center", fontsize=9)
    fig.tight_layout()
    return fig
