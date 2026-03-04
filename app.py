"""
╔══════════════════════════════════════════════════════════════════╗
║    CLINICAL AI DECISION SUPPORT SYSTEM — Breast Cancer          ║
║    Streamlit Application  |  Doctor-Facing Interface            ║
╠══════════════════════════════════════════════════════════════════╣
║  CHANGELOG v2.1 (Feedback Fix)                                  ║
║  • All feedback widgets moved inside st.form() — no more        ║
║    premature re-runs on selectbox / slider interaction.         ║
║  • st.session_state initialised at top of script so values      ║
║    survive every re-run.                                        ║
║  • patient_id and report_id stabilised via session_state —      ║
║    they no longer regenerate on every widget interaction.       ║
║  • Post-submission confirmation card replaces the form,         ║
║    with an "Amend" button to reopen it.                         ║
╚══════════════════════════════════════════════════════════════════╝

Run via:  streamlit run app.py
In Colab: Use Cell 4 (pyngrok launcher) to get a public URL.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import joblib
import json
import datetime
import uuid
import os

# ─────────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be the very first Streamlit call)
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ClinicalAI — Breast Tumor Analyzer",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────
# SESSION STATE INITIALISATION
# ─────────────────────────────────────────────────────────────────
# All keys must be seeded here — before any widget is rendered —
# so they exist on the first run and survive every subsequent one.
#
# WHY THIS MATTERS FOR THE FEEDBACK BUG:
#   Without session_state, every widget interaction triggers a full
#   script re-run and local variable values are discarded.
#   Session state is the only data that persists across re-runs.
# ─────────────────────────────────────────────────────────────────
_SESSION_DEFAULTS = {
    # ── Stable identifiers (regenerating each run caused drift) ──
    "patient_id"         : "PT-" + str(np.random.randint(1000, 9999)),
    "current_report_id"  : None,   # set once when analysis is first run

    # ── Feedback form state ───────────────────────────────────────
    "fb_submitted"       : False,  # True once form is successfully submitted
    "fb_report_id"       : None,   # which report this feedback belongs to
    "fb_assessment"      : None,
    "fb_rating"          : 3,
    "fb_notes"           : "",
    "fb_biopsy"          : False,
}
for _key, _val in _SESSION_DEFAULTS.items():
    if _key not in st.session_state:
        st.session_state[_key] = _val


# ─────────────────────────────────────────────────────────────────
# CUSTOM CSS — Clinical theme
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main { background-color: #f7f9fc; }

    .header-banner {
        background: linear-gradient(135deg, #1a3c5e 0%, #2563a8 100%);
        padding: 24px 32px; border-radius: 12px; margin-bottom: 24px;
    }
    .header-banner h1 { color: white; margin: 0; font-size: 1.7rem; font-weight: 700; }
    .header-banner p  { color: #bdd7f5; margin: 0; font-size: 0.9rem; }

    .risk-card-malignant {
        background: linear-gradient(135deg, #fff0f0, #ffe5e5);
        border-left: 6px solid #dc2626; border-radius: 10px;
        padding: 20px 24px; margin: 12px 0;
    }
    .risk-card-benign {
        background: linear-gradient(135deg, #f0fff4, #dcfce7);
        border-left: 6px solid #16a34a; border-radius: 10px;
        padding: 20px 24px; margin: 12px 0;
    }
    .risk-card-borderline {
        background: linear-gradient(135deg, #fffbeb, #fef3c7);
        border-left: 6px solid #d97706; border-radius: 10px;
        padding: 20px 24px; margin: 12px 0;
    }
    .risk-label    { font-size: 1.5rem; font-weight: 700; margin: 0; }
    .risk-sublabel { font-size: 0.9rem; margin-top: 4px; color: #555; }

    /* ── Pure-HTML section cards (no Streamlit widgets inside) ── */
    .section-card {
        background: white; border-radius: 12px; padding: 24px;
        margin-bottom: 20px; border: 1px solid #e8edf2;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }

    /* ── Section title bar used inside BOTH html cards and containers ── */
    .section-title {
        font-size: 1rem; font-weight: 700; color: #1a3c5e;
        text-transform: uppercase; letter-spacing: 0.05em;
        margin-bottom: 16px; padding-bottom: 8px;
        border-bottom: 2px solid #e8edf2;
    }

    /* ── st.container(border=True) — override Streamlit default border
          so widget-bearing sections match the pure-HTML card style.    ── */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: white !important;
        border-radius: 12px !important;
        border: 1px solid #e8edf2 !important;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05) !important;
        padding: 16px 20px 8px 20px !important;
        margin-bottom: 20px !important;
    }
    /* Remove the double-border Streamlit adds inside the wrapper */
    [data-testid="stVerticalBlockBorderWrapper"] > div {
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
    }

    .disclaimer-box {
        background: #f0f4ff; border: 1px solid #93b4e6;
        border-radius: 10px; padding: 16px 20px;
        font-size: 0.82rem; color: #2d4a70; margin-top: 20px;
    }

    .feat-group {
        font-size: 0.78rem; font-weight: 600; text-transform: uppercase;
        color: #2563a8; letter-spacing: 0.08em; margin: 16px 0 4px 0;
    }

    .pill-high     { background:#fee2e2; color:#991b1b; padding:2px 12px; border-radius:999px; font-weight:600; font-size:0.85rem; }
    .pill-moderate { background:#fef3c7; color:#92400e; padding:2px 12px; border-radius:999px; font-weight:600; font-size:0.85rem; }
    .pill-low      { background:#dcfce7; color:#166534; padding:2px 12px; border-radius:999px; font-weight:600; font-size:0.85rem; }

    .metric-row  { display:flex; gap:12px; flex-wrap:wrap; margin-top:12px; }
    .metric-chip { background:#f1f5f9; border-radius:8px; padding:10px 16px; text-align:center; flex:1; min-width:100px; }
    .metric-chip .val { font-size:1.3rem; font-weight:700; color:#1a3c5e; }
    .metric-chip .lbl { font-size:0.75rem; color:#64748b; margin-top:2px; }

    .report-meta { font-size:0.75rem; color:#94a3b8; font-family:monospace; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# CONSTANTS & LOOKUP TABLES
# ─────────────────────────────────────────────────────────────────
FEATURE_META = {
    "mean radius":            {"label": "Average Tumor Radius (mm)",           "group": "Size & Shape (Mean)",        "desc": "average distance from center to boundary"},
    "mean texture":           {"label": "Cell Surface Texture (Mean)",          "group": "Size & Shape (Mean)",        "desc": "variation in grayscale intensity of cell nuclei"},
    "mean perimeter":         {"label": "Average Tumor Perimeter (mm)",         "group": "Size & Shape (Mean)",        "desc": "average outer boundary length"},
    "mean area":              {"label": "Average Tumor Area (mm\u00b2)",        "group": "Size & Shape (Mean)",        "desc": "average cross-sectional area of the tumor"},
    "mean smoothness":        {"label": "Boundary Smoothness (Mean)",           "group": "Size & Shape (Mean)",        "desc": "local variation in radius lengths"},
    "mean compactness":       {"label": "Tumor Compactness (Mean)",             "group": "Shape Irregularity (Mean)",  "desc": "perimeter\u00b2 / area \u2014 measures roundness"},
    "mean concavity":         {"label": "Cell Boundary Concavity (Mean)",       "group": "Shape Irregularity (Mean)",  "desc": "severity of concave portions of the boundary"},
    "mean concave points":    {"label": "Concave Points on Boundary (Mean)",    "group": "Shape Irregularity (Mean)",  "desc": "number of concave portions on the cell boundary"},
    "mean symmetry":          {"label": "Cell Symmetry (Mean)",                 "group": "Shape Irregularity (Mean)",  "desc": "symmetry of the cell nucleus shape"},
    "mean fractal dimension": {"label": "Boundary Complexity (Mean)",           "group": "Shape Irregularity (Mean)",  "desc": "coastline approximation \u2014 complexity of boundary"},
    "radius error":           {"label": "Radius Measurement Variation",         "group": "Measurement Error (SE)",     "desc": "standard error of radius measurements"},
    "texture error":          {"label": "Texture Measurement Variation",        "group": "Measurement Error (SE)",     "desc": "standard error of texture measurements"},
    "perimeter error":        {"label": "Perimeter Measurement Variation",      "group": "Measurement Error (SE)",     "desc": "standard error of perimeter measurements"},
    "area error":             {"label": "Area Measurement Variation",           "group": "Measurement Error (SE)",     "desc": "standard error of area measurements"},
    "smoothness error":       {"label": "Smoothness Measurement Variation",     "group": "Measurement Error (SE)",     "desc": "standard error of smoothness measurements"},
    "compactness error":      {"label": "Compactness Measurement Variation",    "group": "Measurement Error (SE)",     "desc": "standard error of compactness measurements"},
    "concavity error":        {"label": "Concavity Measurement Variation",      "group": "Measurement Error (SE)",     "desc": "standard error of concavity measurements"},
    "concave points error":   {"label": "Concave Points Variation",             "group": "Measurement Error (SE)",     "desc": "standard error of concave points measurements"},
    "symmetry error":         {"label": "Symmetry Measurement Variation",       "group": "Measurement Error (SE)",     "desc": "standard error of symmetry measurements"},
    "fractal dimension error":{"label": "Boundary Complexity Variation",        "group": "Measurement Error (SE)",     "desc": "standard error of fractal dimension"},
    "worst radius":           {"label": "Largest Tumor Radius (mm)",            "group": "Worst-Case Measurements",    "desc": "largest (worst) radius measurement"},
    "worst texture":          {"label": "Worst Cell Surface Texture",           "group": "Worst-Case Measurements",    "desc": "largest texture value observed"},
    "worst perimeter":        {"label": "Largest Tumor Perimeter (mm)",         "group": "Worst-Case Measurements",    "desc": "largest perimeter measurement"},
    "worst area":             {"label": "Largest Tumor Area (mm\u00b2)",        "group": "Worst-Case Measurements",    "desc": "largest area measurement"},
    "worst smoothness":       {"label": "Worst Boundary Smoothness",            "group": "Worst-Case Measurements",    "desc": "largest smoothness value observed"},
    "worst compactness":      {"label": "Worst Tumor Compactness",              "group": "Worst-Case Irregularity",    "desc": "largest compactness value observed"},
    "worst concavity":        {"label": "Worst Cell Boundary Concavity",        "group": "Worst-Case Irregularity",    "desc": "largest concavity value observed"},
    "worst concave points":   {"label": "Worst Concave Points on Boundary",     "group": "Worst-Case Irregularity",    "desc": "largest number of concave points observed"},
    "worst symmetry":         {"label": "Worst Cell Symmetry",                  "group": "Worst-Case Irregularity",    "desc": "largest symmetry value observed"},
    "worst fractal dimension":{"label": "Worst Boundary Complexity",            "group": "Worst-Case Irregularity",    "desc": "largest fractal dimension value observed"},
}

CLINICAL_RANGES = {
    "mean radius":          {"benign": (6.98, 14.1),  "malignant": (11.0, 28.1)},
    "mean texture":         {"benign": (9.71, 24.5),  "malignant": (12.0, 39.3)},
    "mean perimeter":       {"benign": (43.8, 91.0),  "malignant": (71.9, 188.5)},
    "mean area":            {"benign": (143,  655),    "malignant": (362,  2501)},
    "mean concavity":       {"benign": (0.0,  0.14),   "malignant": (0.04, 0.43)},
    "mean concave points":  {"benign": (0.0,  0.072),  "malignant": (0.02, 0.20)},
    "worst radius":         {"benign": (7.9,  18.8),   "malignant": (14.0, 36.0)},
    "worst perimeter":      {"benign": (50.4, 121.0),  "malignant": (92.3, 251.2)},
    "worst area":           {"benign": (185,  1084),   "malignant": (604,  4254)},
    "worst concavity":      {"benign": (0.0,  0.32),   "malignant": (0.11, 1.25)},
    "worst concave points": {"benign": (0.0,  0.12),   "malignant": (0.07, 0.29)},
}

FEATURE_DEFAULTS = {
    "mean radius": 12.0, "mean texture": 18.0, "mean perimeter": 78.0,
    "mean area": 463.0, "mean smoothness": 0.096, "mean compactness": 0.101,
    "mean concavity": 0.088, "mean concave points": 0.048, "mean symmetry": 0.181,
    "mean fractal dimension": 0.063, "radius error": 0.405, "texture error": 1.22,
    "perimeter error": 2.87, "area error": 40.3, "smoothness error": 0.007,
    "compactness error": 0.025, "concavity error": 0.032, "concave points error": 0.012,
    "symmetry error": 0.020, "fractal dimension error": 0.004, "worst radius": 14.1,
    "worst texture": 25.4, "worst perimeter": 92.0, "worst area": 624.0,
    "worst smoothness": 0.132, "worst compactness": 0.254, "worst concavity": 0.272,
    "worst concave points": 0.115, "worst symmetry": 0.290, "worst fractal dimension": 0.084,
}

FEATURE_RANGES_UI = {
    "mean radius": (0.0, 30.0, 0.01),        "mean texture": (0.0, 40.0, 0.01),
    "mean perimeter": (0.0, 200.0, 0.1),     "mean area": (0.0, 2600.0, 1.0),
    "mean smoothness": (0.0, 0.20, 0.001),   "mean compactness": (0.0, 0.35, 0.001),
    "mean concavity": (0.0, 0.45, 0.001),    "mean concave points": (0.0, 0.22, 0.001),
    "mean symmetry": (0.0, 0.35, 0.001),     "mean fractal dimension": (0.0, 0.10, 0.0001),
    "radius error": (0.0, 3.0, 0.01),        "texture error": (0.0, 5.0, 0.01),
    "perimeter error": (0.0, 22.0, 0.1),     "area error": (0.0, 550.0, 1.0),
    "smoothness error": (0.0, 0.032, 0.0001),"compactness error": (0.0, 0.14, 0.001),
    "concavity error": (0.0, 0.40, 0.001),   "concave points error": (0.0, 0.053, 0.0001),
    "symmetry error": (0.0, 0.08, 0.0001),   "fractal dimension error": (0.0, 0.030, 0.0001),
    "worst radius": (0.0, 37.0, 0.01),       "worst texture": (0.0, 50.0, 0.01),
    "worst perimeter": (0.0, 260.0, 0.1),    "worst area": (0.0, 4300.0, 1.0),
    "worst smoothness": (0.0, 0.23, 0.001),  "worst compactness": (0.0, 1.10, 0.001),
    "worst concavity": (0.0, 1.30, 0.001),   "worst concave points": (0.0, 0.30, 0.001),
    "worst symmetry": (0.0, 0.70, 0.001),    "worst fractal dimension": (0.0, 0.21, 0.0001),
}

# Single source of truth for feedback options and rating labels
ASSESSMENT_OPTIONS = [
    "\u2014 Select your assessment \u2014",
    "Agree \u2014 Likely Malignant",
    "Agree \u2014 Likely Benign",
    "Disagree \u2014 I believe Malignant (AI said Benign)",
    "Disagree \u2014 I believe Benign (AI said Malignant)",
    "Inconclusive \u2014 Further Testing Required",
    "Unable to Assess at This Time",
]

RATING_LABELS = {
    1: "\U0001f61e  Not useful",
    2: "\U0001f610  Slightly useful",
    3: "\U0001f642  Moderately useful",
    4: "\U0001f60a  Very useful",
    5: "\U0001f31f  Extremely useful",
}


# ─────────────────────────────────────────────────────────────────
# LOAD MODEL & EXPLAINER (cached across re-runs)
# ─────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading AI model...")
def load_artifacts():
    mdl = joblib.load("rf_model.pkl")
    exp = joblib.load("shap_explainer.pkl")
    with open("calibration_thresholds.json") as f:
        cal = json.load(f)
    with open("shap_percentiles.json") as f:
        pct = json.load(f)
    return mdl, exp, cal, pct

try:
    model, shap_explainer, cal_thresholds, shap_percentiles = load_artifacts()
    MODEL_LOADED = True
except Exception as e:
    MODEL_LOADED = False
    LOAD_ERROR   = str(e)


# ─────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────

def probability_to_risk_tier(prob: float, cal: dict) -> dict:
    if prob >= cal["high_malignant"]:
        return {"tier": "HIGH RISK",          "label": "\u26a0\ufe0f  LIKELY MALIGNANT",
                "card_class": "risk-card-malignant", "color": "#dc2626",
                "confidence": "High Confidence",     "pill_class": "pill-high",
                "action": "Urgent clinical review and biopsy strongly recommended."}
    elif prob >= cal["moderate_malignant"]:
        return {"tier": "MODERATE RISK",       "label": "\u26a0\ufe0f  PROBABLE MALIGNANT",
                "card_class": "risk-card-malignant", "color": "#ea580c",
                "confidence": "Moderate Confidence", "pill_class": "pill-moderate",
                "action": "Clinical review recommended. Consider biopsy or further imaging."}
    elif prob >= cal["borderline_high"]:
        return {"tier": "BORDERLINE \u2014 UNCERTAIN", "label": "\u26a1  BORDERLINE / INCONCLUSIVE",
                "card_class": "risk-card-borderline",  "color": "#d97706",
                "confidence": "Low Confidence",         "pill_class": "pill-moderate",
                "action": "AI assessment is inconclusive. Do NOT rely on this result alone. Specialist review required."}
    elif prob >= cal["borderline_low"]:
        return {"tier": "BORDERLINE \u2014 UNCERTAIN", "label": "\u26a1  BORDERLINE / INCONCLUSIVE",
                "card_class": "risk-card-borderline",  "color": "#d97706",
                "confidence": "Low Confidence",         "pill_class": "pill-moderate",
                "action": "AI assessment is inconclusive. Do NOT rely on this result alone. Specialist review required."}
    elif prob >= cal["moderate_benign"]:
        return {"tier": "LOW RISK", "label": "\u2705  LIKELY BENIGN",
                "card_class": "risk-card-benign", "color": "#16a34a",
                "confidence": "Moderate Confidence", "pill_class": "pill-low",
                "action": "Routine follow-up recommended. Continue standard monitoring protocol."}
    else:
        return {"tier": "LOW RISK", "label": "\u2705  LIKELY BENIGN",
                "card_class": "risk-card-benign", "color": "#16a34a",
                "confidence": "High Confidence", "pill_class": "pill-low",
                "action": "Routine follow-up recommended. Continue standard monitoring protocol."}


def shap_to_impact_tier(abs_val: float, pct: dict) -> str:
    if abs_val >= pct["p90"]:  return "Very High"
    elif abs_val >= pct["p75"]: return "High"
    elif abs_val >= pct["p50"]: return "Moderate"
    elif abs_val >= pct["p25"]: return "Low"
    return "Minimal"


def build_feature_table(shap_vals: np.ndarray, feature_names: list,
                        input_row: pd.DataFrame, pct: dict,
                        prediction: str) -> pd.DataFrame:
    rows = []
    for i, name in enumerate(feature_names):
        sv   = float(shap_vals[i])
        meta = FEATURE_META.get(name, {"label": name, "group": "Other", "desc": ""})
        impact_tier = shap_to_impact_tier(abs(sv), pct)

        if prediction == "Malignant":
            direction = "\u25b2 Increases Risk" if sv > 0 else "\u25bc Reduces Risk"
            dir_color = "#dc2626" if sv > 0 else "#16a34a"
        else:
            direction = "\u25bc Supports Benign" if sv < 0 else "\u25b2 Against Benign"
            dir_color = "#16a34a" if sv < 0 else "#d97706"

        val        = float(input_row[name].values[0])
        range_note = ""
        if name in CLINICAL_RANGES:
            b_lo, b_hi = CLINICAL_RANGES[name]["benign"]
            m_lo, m_hi = CLINICAL_RANGES[name]["malignant"]
            range_note = f"Benign: {b_lo}\u2013{b_hi} | Malignant: {m_lo}\u2013{m_hi}"

        rows.append({"feature": name, "clinical_label": meta["label"],
                     "group": meta["group"], "value": val, "shap": sv,
                     "abs_shap": abs(sv), "direction": direction,
                     "dir_color": dir_color, "impact_tier": impact_tier,
                     "range_note": range_note})

    return (pd.DataFrame(rows)
              .sort_values("abs_shap", ascending=False)
              .reset_index(drop=True))


def generate_summary_paragraph(prob: float, risk: dict,
                                feat_df: pd.DataFrame, prediction: str) -> str:
    top     = feat_df.head(3)
    top_pos = feat_df[feat_df["shap"] > 0].head(3)
    top_neg = feat_df[feat_df["shap"] < 0].head(2)
    conf    = {"High Confidence": "high", "Moderate Confidence": "moderate",
               "Low Confidence": "low"}.get(risk["confidence"], "moderate")

    if prediction == "Malignant":
        drivers = " and ".join(
            r["clinical_label"].split("(")[0].strip().lower()
            for _, r in top_pos.iterrows()
        ) if len(top_pos) else top.iloc[0]["clinical_label"].lower()

        moderators = ""
        if len(top_neg):
            mod_list = ", ".join(
                r["clinical_label"].split("(")[0].strip().lower()
                for _, r in top_neg.iterrows()
            )
            moderators = (f" Moderating factors that slightly reduced the malignancy "
                          f"likelihood include {mod_list}.")
        return (
            f"The AI model assessed this tumor as **likely malignant** with **{conf} confidence** "
            f"({prob*100:.1f}% estimated probability of malignancy). "
            f"The primary characteristics driving this assessment are {drivers}. "
            f"These measurements are significantly elevated compared to typical values observed "
            f"in benign tumors within the reference dataset.{moderators} "
            f"The combination of these features is consistent with patterns seen in confirmed "
            f"malignant cases. {risk['action']}"
        )
    else:
        drivers = " and ".join(
            r["clinical_label"].split("(")[0].strip().lower()
            for _, r in top_neg.iterrows()
        ) if len(top_neg) else top.iloc[0]["clinical_label"].lower()
        return (
            f"The AI model assessed this tumor as **likely benign** with **{conf} confidence** "
            f"({(1-prob)*100:.1f}% estimated probability of benign classification). "
            f"The primary characteristics supporting this assessment are {drivers}, "
            f"which fall within or near the typical ranges observed for benign tumors "
            f"in the reference dataset. "
            f"No strong indicators of malignancy were identified. {risk['action']}"
        )


def build_waterfall_chart(feat_df: pd.DataFrame, prediction: str,
                           top_n: int = 10) -> go.Figure:
    top    = feat_df.head(top_n).copy().iloc[::-1]
    colors = [
        ("#ef4444" if r["shap"] > 0 else "#22c55e") if prediction == "Malignant"
        else ("#22c55e" if r["shap"] < 0 else "#f59e0b")
        for _, r in top.iterrows()
    ]
    labels = [r["clinical_label"][:45] for _, r in top.iterrows()]
    fig = go.Figure(go.Bar(
        x=top["shap"].values, y=labels, orientation="h",
        marker_color=colors,
        text=[f"  {r['impact_tier']}" for _, r in top.iterrows()],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Influence Score: %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(
        xaxis=dict(title="\u2190 Lowers Risk  |  Increases Risk \u2192",
                   title_font=dict(color="#001f5b"),
                   zeroline=True, zerolinewidth=2, zerolinecolor="#94a3b8",
                   tickfont=dict(size=11, color="#001f5b"),
                   showgrid=True, gridcolor="#f1f5f9"),
        yaxis=dict(tickfont=dict(size=11, color="#001f5b"), automargin=True),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(color="#001f5b"),
        margin=dict(l=10, r=60, t=10, b=40), height=380, showlegend=False,
    )
    fig.add_vline(x=0, line_width=2, line_color="#94a3b8")
    return fig


def build_gauge(prob: float, color: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(prob * 100, 1),
        number={"suffix": "%", "font": {"size": 36, "color": color}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1,
                     "tickcolor": "#94a3b8", "tickfont": {"size": 11, "color": "#001f5b"}},
            "bar": {"color": color, "thickness": 0.25},
            "bgcolor": "white", "borderwidth": 2, "bordercolor": "#e2e8f0",
            "steps": [{"range": [0,  45], "color": "#dcfce7"},
                      {"range": [45, 65], "color": "#fef3c7"},
                      {"range": [65,100], "color": "#fee2e2"}],
            "threshold": {"line": {"color": color, "width": 4},
                          "thickness": 0.85, "value": prob * 100},
        },
        title={"text": "Malignancy Probability",
               "font": {"size": 13, "color": "#001f5b"}},
    ))
    fig.update_layout(height=220, margin=dict(t=30, b=0, l=20, r=20),
                      paper_bgcolor="white", font=dict(color="#001f5b"))
    return fig


def build_feature_reference_chart(feat_df: pd.DataFrame,
                                   input_row: pd.DataFrame) -> go.Figure:
    key_feats = [f for f in [
        "worst radius", "worst area", "worst concave points",
        "mean concavity", "worst concavity", "mean radius",
        "worst perimeter", "mean concave points",
    ] if f in feat_df["feature"].values][:6]
    if not key_feats:
        key_feats = feat_df.head(6)["feature"].tolist()

    fig = go.Figure()
    for i, feat in enumerate(key_feats):
        label = FEATURE_META.get(feat, {}).get("label", feat).split("(")[0].strip()[:30]
        val   = float(input_row[feat].values[0])
        if feat in CLINICAL_RANGES:
            b_lo, b_hi = CLINICAL_RANGES[feat]["benign"]
            m_lo, m_hi = CLINICAL_RANGES[feat]["malignant"]
            norm_val   = (val - b_lo) / max(m_hi - b_lo, 0.001)
        else:
            norm_val = 0.5

        first = (i == 0)
        fig.add_trace(go.Bar(name="Benign Range" if first else None, x=[label], y=[1],
                             base=0, marker_color="rgba(34,197,94,0.2)", width=0.5,
                             showlegend=first, legendgroup="benign", hoverinfo="skip"))
        fig.add_trace(go.Bar(name="Malignant Range" if first else None, x=[label], y=[0.3],
                             base=0.7, marker_color="rgba(239,68,68,0.2)", width=0.5,
                             showlegend=first, legendgroup="malignant", hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            name="Patient" if first else None, x=[label],
            y=[min(max(norm_val, 0), 1.3)], mode="markers",
            marker=dict(symbol="diamond", size=14, color="#2563a8",
                        line=dict(width=2, color="white")),
            showlegend=first, legendgroup="patient",
            hovertemplate=f"<b>{label}</b><br>Patient value: {val:.3f}<extra></extra>",
        ))

    fig.update_layout(
        barmode="overlay",
        xaxis=dict(tickfont=dict(size=10, color="#001f5b"), automargin=True),
        yaxis=dict(visible=False),
        plot_bgcolor="white", paper_bgcolor="white", height=240,
        margin=dict(t=10, b=10, l=10, r=10),
        font=dict(color="#001f5b"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                    font=dict(color="#001f5b")),
    )
    return fig


def log_prediction(report_id: str, patient_id: str, clinician: str,
                   input_data: dict, prob: float, prediction: str) -> None:
    entry = {
        "report_id":              report_id,
        "timestamp":              datetime.datetime.utcnow().isoformat() + "Z",
        "patient_id":             patient_id,
        "clinician_id":           clinician,
        "model_version":          "RF-v2.1",
        "prediction":             prediction,
        "malignancy_probability": round(prob, 6),
        "input_features":         {k: round(float(v), 6) for k, v in input_data.items()},
    }
    with open("audit_log.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")


def save_feedback(report_id: str, assessment: str, rating: int,
                  notes: str, biopsy: bool) -> None:
    entry = {
        "report_id":           report_id,
        "feedback_timestamp":  datetime.datetime.utcnow().isoformat() + "Z",
        "clinical_assessment": assessment,
        "usefulness_rating":   rating,
        "notes":               notes,
        "biopsy_ordered":      biopsy,
    }
    with open("clinician_feedback.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")


def reset_feedback_state() -> None:
    """Wipe all feedback keys back to defaults so the form re-opens clean."""
    st.session_state["fb_submitted"]  = False
    st.session_state["fb_report_id"]  = None
    st.session_state["fb_assessment"] = None
    st.session_state["fb_rating"]     = 3
    st.session_state["fb_notes"]      = ""
    st.session_state["fb_biopsy"]     = False


# ─────────────────────────────────────────────────────────────────
# SIDEBAR — Patient Info + Feature Inputs
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
        <div style='text-align:center; padding:8px 0 16px 0;'>
            <span style='font-size:2rem;'>&#129658;</span><br>
            <strong style='color:#1a3c5e; font-size:1rem;'>ClinicalAI</strong><br>
            <span style='color:#64748b; font-size:0.75rem;'>Breast Tumor Decision Support</span>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("#### Patient Information")

    # ── FIX: read from session_state so ID is stable across re-runs ──
    patient_id = st.text_input(
        "Patient ID",
        value=st.session_state["patient_id"],
        help="De-identified patient identifier",
        key="patient_id_input",
    )
    st.session_state["patient_id"] = patient_id   # sync back

    clinician = st.text_input(
        "Clinician ID / Name",
        value="DR-SMITH",
        help="Logged with the audit record",
    )

    st.divider()
    st.markdown("#### Tumor Measurements")
    st.caption("Enter values from FNA cytology report. Hover labels for definitions.")

    input_vals  = {}
    groups_seen = []

    for feat in FEATURE_META:
        meta = FEATURE_META[feat]
        grp  = meta["group"]
        if grp not in groups_seen:
            groups_seen.append(grp)
            st.markdown(f"<div class='feat-group'>{grp}</div>", unsafe_allow_html=True)

        lo, hi, step = FEATURE_RANGES_UI[feat]
        input_vals[feat] = st.number_input(
            label=meta["label"],
            min_value=float(lo), max_value=float(hi),
            value=float(FEATURE_DEFAULTS[feat]), step=float(step),
            format="%.4f",
            help=f"  {meta['desc'].capitalize()}",
            key=feat,
        )

    st.divider()
    analyze_btn = st.button("Run AI Analysis", type="primary",
                             use_container_width=True)


# ─────────────────────────────────────────────────────────────────
# MAIN PANEL
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class='header-banner'>
    <div>
        <h1>&#129658; Breast Tumor Clinical Analysis</h1>
        <p>AI-Assisted Decision Support System &nbsp;|&nbsp; For Clinician Use Only
           &nbsp;|&nbsp; Model: Random Forest &nbsp;|&nbsp; XAI: SHAP TreeExplainer</p>
    </div>
</div>
""", unsafe_allow_html=True)

if not MODEL_LOADED:
    st.error(
        f"Model artifacts not found. Please run Cell 2 in the Colab notebook "
        f"to train and save the model.\n\nError: `{LOAD_ERROR}`"
    )
    st.info("Expected files: `rf_model.pkl`, `shap_explainer.pkl`, "
            "`calibration_thresholds.json`, `shap_percentiles.json`")
    st.stop()

if not analyze_btn:
    c1, c2, c3 = st.columns(3)
    for col, icon, step, desc in [
        (c1, "&#128203;", "Step 1", "Enter patient measurements in the sidebar"),
        (c2, "&#129302;", "Step 2", "Click Run AI Analysis to generate prediction"),
        (c3, "&#128202;", "Step 3", "Review the clinical report and explanations"),
    ]:
        with col:
            st.markdown(f"""
            <div class='section-card' style='text-align:center;'>
                <div style='font-size:2.5rem;'>{icon}</div>
                <strong>{step}</strong><br>
                <span style='color:#64748b; font-size:0.9rem;'>{desc}</span>
            </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class='disclaimer-box'>
        <strong>Important:</strong> This tool is an AI-assisted decision support system.
        It is intended to assist clinicians — not replace clinical judgment.
        All AI assessments must be reviewed and confirmed by a qualified clinician.
        Do not use this output as the sole basis for diagnosis or treatment decisions.
    </div>""", unsafe_allow_html=True)
    st.stop()


# ─────────────────────────────────────────────────────────────────
# RUN ANALYSIS
# ─────────────────────────────────────────────────────────────────
with st.spinner("Running AI analysis..."):
    feature_names = list(FEATURE_META.keys())
    input_df      = pd.DataFrame([input_vals])[feature_names]

    prob       = float(model.predict_proba(input_df)[0, 1])
    prediction = "Malignant" if prob >= 0.5 else "Benign"

    shap_vals_raw = shap_explainer.shap_values(input_df)
    if isinstance(shap_vals_raw, list):
        sv = np.array(shap_vals_raw[1][0])
    elif shap_vals_raw.ndim == 3:
        sv = shap_vals_raw[0, :, 1]
    else:
        sv = shap_vals_raw[0]

    feat_df = build_feature_table(sv, feature_names, input_df,
                                   shap_percentiles, prediction)
    risk    = probability_to_risk_tier(prob, cal_thresholds)
    summary = generate_summary_paragraph(prob, risk, feat_df, prediction)

    # ── FIX: generate report_id once and persist it ──────────────
    # Without this, every widget interaction regenerated a new UUID,
    # silently breaking the feedback-to-report linkage in the audit log.
    if st.session_state["current_report_id"] is None:
        st.session_state["current_report_id"] = "RPT-" + str(uuid.uuid4())[:8].upper()
    report_id = st.session_state["current_report_id"]

    log_prediction(report_id, patient_id, clinician, input_vals, prob, prediction)


# ─────────────────────────────────────────────────────────────────
# RENDER REPORT
# ─────────────────────────────────────────────────────────────────
st.markdown(
    f"<div class='report-meta'>"
    f"Report ID: {report_id} &nbsp;|&nbsp; "
    f"Patient: {patient_id} &nbsp;|&nbsp; "
    f"Clinician: {clinician} &nbsp;|&nbsp; "
    f"Generated: {datetime.datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}"
    f"</div><br>",
    unsafe_allow_html=True,
)

# ── ROW 1 — Risk Card + Gauge + Metrics ──────────────────────────
col_risk, col_gauge, col_metrics = st.columns([2, 1.5, 1.5])

with col_risk:
    st.markdown(f"""
    <div class='{risk["card_class"]}'>
        <div class='risk-label' style='color:{risk["color"]};'>{risk["label"]}</div>
        <div class='risk-sublabel'><strong>{risk["tier"]}</strong></div>
        <div style='margin-top:10px; font-size:0.88rem; color:#444;'>
            Confidence: <span class='{risk["pill_class"]}'>{risk["confidence"]}</span>
        </div>
        <div style='margin-top:10px; font-size:0.88rem; color:#555;'>
            &#9877;&#65039; <em>{risk["action"]}</em>
        </div>
    </div>""", unsafe_allow_html=True)

with col_gauge:
    st.plotly_chart(build_gauge(prob, risk["color"]),
                    use_container_width=True, config={"displayModeBar": False})

with col_metrics:
    n_risk_factors = int((feat_df["shap"] > 0).sum())
    n_moderating   = int((feat_df["shap"] < 0).sum())
    st.markdown(f"""
    <div class='section-card' style='padding:16px;'>
        <div class='section-title'>At a Glance</div>
        <div class='metric-chip' style='margin-bottom:10px;'>
            <div class='val' style='color:{risk["color"]}; font-size:2rem;'>
                {prob*100:.1f}%
            </div>
            <div class='lbl'>Malignancy Probability</div>
        </div>
        <div class='metric-row'>
            <div class='metric-chip'>
                <div class='val' style='color:#dc2626;'>{n_risk_factors}</div>
                <div class='lbl'>Risk Factors</div>
            </div>
            <div class='metric-chip'>
                <div class='val' style='color:#16a34a;'>{n_moderating}</div>
                <div class='lbl'>Moderating</div>
            </div>
        </div>
    </div>""", unsafe_allow_html=True)

# ── ROW 2 — Clinical Summary ──────────────────────────────────────
# st.container(border=True) genuinely wraps all children — the title
# and the summary text are both inside the same rendered card.
with st.container(border=True):
    st.markdown("<div class='section-title'>📋 Clinical Summary</div>",
                unsafe_allow_html=True)
    st.markdown(summary)

# ── ROW 3 — Feature Contributions + Reference Chart ──────────────
# Each column now uses st.container(border=True) so the title,
# caption, and chart are all genuinely inside the same card.
col_bar, col_ref = st.columns([3, 2])

with col_bar:
    with st.container(border=True):
        st.markdown("<div class='section-title'>📊 Top Feature Contributions</div>",
                    unsafe_allow_html=True)
        st.caption("Red bars push toward malignant. Green bars push toward benign. "
                   "Bar length = relative influence on this specific prediction.")
        st.plotly_chart(build_waterfall_chart(feat_df, prediction, top_n=10),
                        use_container_width=True, config={"displayModeBar": False})

with col_ref:
    with st.container(border=True):
        st.markdown("<div class='section-title'>📍 Patient vs. Reference Ranges</div>",
                    unsafe_allow_html=True)
        st.caption("🔷 Diamond = Patient value. "
                   "Green zone = typical benign range. Red zone = typical malignant range.")
        st.plotly_chart(build_feature_reference_chart(feat_df, input_df),
                        use_container_width=True, config={"displayModeBar": False})

# ── ROW 4 — Full Feature Table ────────────────────────────────────
with st.expander("View Full Feature Contribution Table (All 30 Features)",
                 expanded=False):
    display_df = feat_df[["clinical_label", "value", "direction",
                           "impact_tier", "range_note"]].copy()
    display_df.columns = ["Clinical Feature", "Patient Value",
                          "Influence Direction", "Impact Level", "Reference Ranges"]

    def color_direction(val):
        if "Increases" in str(val) or "Against" in str(val):
            return "color: #dc2626; font-weight: 600;"
        elif "Reduces" in str(val) or "Supports" in str(val):
            return "color: #16a34a; font-weight: 600;"
        return ""

    def color_impact(val):
        return {"Very High": "background-color:#fee2e2;",
                "High":      "background-color:#fef3c7;",
                "Moderate":  "background-color:#fefce8;",
                "Low":       "background-color:#f0fdf4;"}.get(str(val), "")

    styled = (display_df.style
              .applymap(color_direction, subset=["Influence Direction"])
              .applymap(color_impact,    subset=["Impact Level"])
              .format({"Patient Value": "{:.4f}"})
              .set_table_styles([
                  {"selector": "th", "props": [("background-color", "#1a3c5e"),
                                               ("color", "white"), ("font-size", "12px"),
                                               ("text-align", "left"), ("padding", "8px")]},
                  {"selector": "td", "props": [("font-size", "12px"),
                                               ("padding", "6px 10px")]},
              ]))
    st.dataframe(styled, use_container_width=True, height=450)

# ── ROW 5 — Key Findings Cards ────────────────────────────────────
# st.container(border=True) wraps the title AND the five finding
# columns so everything renders inside the same card boundary.
with st.container(border=True):
    st.markdown("<div class='section-title'>🔑 Key Clinical Findings</div>",
                unsafe_allow_html=True)

    impact_colors = {
        "Very High": ("#fee2e2", "#dc2626"),
        "High":      ("#fef3c7", "#d97706"),
        "Moderate":  ("#fefce8", "#ca8a04"),
        "Low":       ("#f0fdf4", "#16a34a"),
        "Minimal":   ("#f8fafc", "#64748b"),
    }
    cols5 = st.columns(5)
    for i, (_, row) in enumerate(feat_df.head(5).iterrows()):
        bg, fg      = impact_colors.get(row["impact_tier"], ("#f8fafc", "#64748b"))
        arrow       = "&#9650;" if row["shap"] > 0 else "&#9660;"
        short_label = row["clinical_label"].split("(")[0].strip()
        with cols5[i]:
            st.markdown(f"""
            <div style='background:{bg}; border-radius:10px; padding:14px;
                        border:1px solid {fg}33; text-align:center;'>
                <div style='font-size:1.4rem;'>{arrow}</div>
                <div style='font-weight:700; font-size:0.75rem; color:{fg};
                            text-transform:uppercase; letter-spacing:0.05em;
                            margin:4px 0;'>{row["impact_tier"]}</div>
                <div style='font-size:0.78rem; color:#374151; line-height:1.3;'>
                    {short_label}
                </div>
                <div style='font-size:0.85rem; font-weight:700; color:#1a3c5e;
                            margin-top:6px;'>{row["value"]:.4f}</div>
            </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# ROW 6 — CLINICIAN FEEDBACK  ✅ FIXED
# ══════════════════════════════════════════════════════════════════
#
# THE BUG (original code)
# ────────────────────────
# st.selectbox / st.slider / st.checkbox outside a form each fired
# an independent full script re-run on every interaction. Without
# session_state, partial values were thrown away before Submit was
# ever reached. st.button("Submit") returned True for exactly one
# frame and was reset by the next re-run — the save logic rarely ran.
#
# THE FIX (this code)
# ───────────────────
# 1. st.form()             — batches ALL widget interactions; zero
#                            re-runs fire until form_submit_button.
# 2. st.session_state      — stores submitted values so they survive
#                            the intentional re-run after submission.
# 3. Two-branch UI         — once submitted, the form is replaced by
#                            a confirmation card; "Amend" reopens it.
# 4. Logic after the form  — submission handling lives outside the
#                            with st.form() block to avoid conflicts.
# ══════════════════════════════════════════════════════════════════
with st.expander("Submit Clinician Feedback (Optional)", expanded=False):

    # ── BRANCH A: feedback already submitted for this report ─────
    if (st.session_state["fb_submitted"]
            and st.session_state["fb_report_id"] == report_id):

        assessment = st.session_state["fb_assessment"]
        rating     = st.session_state["fb_rating"]
        notes      = st.session_state["fb_notes"]
        biopsy     = st.session_state["fb_biopsy"]

        agree    = assessment is not None and "Agree" in assessment
        bg_color = "#f0fff4" if agree else "#fff7ed"
        bd_color = "#16a34a" if agree else "#d97706"
        icon     = "&#9989;" if agree else "&#9888;&#65039;"

        st.markdown(f"""
        <div style="background:{bg_color}; border-left:5px solid {bd_color};
                    border-radius:10px; padding:18px 22px; margin-bottom:12px;">
            <div style="font-weight:700; font-size:1rem; color:{bd_color};">
                {icon}&nbsp; Feedback Recorded
            </div>
            <div style="margin-top:10px; font-size:0.88rem; color:#374151;
                        display:grid; grid-template-columns:1fr 1fr; gap:8px;">
                <div><strong>Assessment:</strong><br>{assessment or "&#8212;"}</div>
                <div><strong>Usefulness Rating:</strong><br>
                     {"&#11088;" * rating} ({rating}/5)&nbsp;
                     {RATING_LABELS.get(rating, "")}</div>
                <div><strong>Biopsy Ordered:</strong><br>
                     {"Yes &#8212; biopsy requested" if biopsy else "No"}</div>
                <div><strong>Report ID:</strong><br>
                     <span style="font-family:monospace;">{report_id}</span></div>
            </div>
            {"<div style='margin-top:10px;font-size:0.88rem;'><strong>Notes:</strong><br>" + notes + "</div>" if notes else ""}
        </div>
        """, unsafe_allow_html=True)

        col_amend, _ = st.columns([1, 5])
        with col_amend:
            if st.button("Amend Feedback", key="amend_btn"):
                reset_feedback_state()
                st.rerun()

    # ── BRANCH B: form not yet submitted ─────────────────────────
    else:
        st.caption(
            "Your assessment is recorded alongside the AI report for audit "
            "and model improvement purposes. The assessment selection is required; "
            "all other fields are optional."
        )

        # ── KEY FIX: ALL widgets inside st.form() ────────────────
        # No widget below fires a re-run on interaction.
        # The script only re-runs when form_submit_button is clicked.
        with st.form(key="clinician_feedback_form", clear_on_submit=False):

            col_left, col_right = st.columns(2)

            with col_left:
                # selectbox — was the primary re-run trigger in the old code
                clinical_assessment = st.selectbox(
                    label="Clinical Assessment *",
                    options=ASSESSMENT_OPTIONS,
                    index=0,
                    help="Select your clinical opinion on this AI result.",
                )

                notes = st.text_area(
                    label="Clinical Notes (optional)",
                    placeholder=(
                        "e.g. Patient has family history of breast cancer. "
                        "Recommend urgent follow-up biopsy."
                    ),
                    height=110,
                )

            with col_right:
                # slider — was the secondary re-run trigger in the old code
                rating = st.slider(
                    label="How useful was this AI report?",
                    min_value=1, max_value=5, value=3,
                    help="1 = Not useful at all  |  5 = Extremely useful",
                )
                st.markdown(
                    f"<div style='font-size:0.85rem; color:#475569; "
                    f"margin-top:-8px; margin-bottom:14px;'>"
                    f"{RATING_LABELS.get(rating, '')}</div>",
                    unsafe_allow_html=True,
                )

                # checkbox — was the tertiary re-run trigger in the old code
                biopsy_ordered = st.checkbox(
                    label="Biopsy ordered based on this review",
                    value=False,
                )

                st.markdown(
                    f"<div style='font-size:0.75rem; color:#94a3b8; "
                    f"font-family:monospace; margin-top:16px;'>"
                    f"Report: {report_id}<br>"
                    f"Patient: {patient_id}<br>"
                    f"AI Probability: {prob*100:.1f}%</div>",
                    unsafe_allow_html=True,
                )

            # ── form_submit_button: ONLY trigger that fires a re-run ──
            # Replace st.button with this inside any multi-widget form.
            submitted = st.form_submit_button(
                label="Submit Feedback",
                use_container_width=True,
                type="primary",
            )

        # ── Submission handling OUTSIDE the form block ────────────
        # Validation and state writes live here, not inside the form,
        # to avoid nested state mutation during form processing.
        if submitted:
            if clinical_assessment == ASSESSMENT_OPTIONS[0]:
                # Show validation error without setting fb_submitted,
                # so the form remains visible on the next render.
                st.warning(
                    "Please select a clinical assessment before submitting.",
                    icon="&#9888;&#65039;",
                )
            else:
                # 1. Write to session_state FIRST (before st.rerun())
                st.session_state["fb_submitted"]  = True
                st.session_state["fb_report_id"]  = report_id
                st.session_state["fb_assessment"] = clinical_assessment
                st.session_state["fb_rating"]     = rating
                st.session_state["fb_notes"]      = notes
                st.session_state["fb_biopsy"]     = biopsy_ordered

                # 2. Persist to disk
                save_feedback(report_id, clinical_assessment,
                              rating, notes, biopsy_ordered)

                # 3. Intentional re-run to switch to confirmation view (Branch A)
                st.rerun()


# ── ROW 7 — Disclaimer ───────────────────────────────────────────
st.markdown(f"""
<div class='disclaimer-box'>
    <strong>Regulatory Disclaimer:</strong>
    This report is generated by an AI decision support tool (Random Forest Classifier,
    trained on the Wisconsin Breast Cancer Dataset, n=569).
    It is intended to assist &#8212; not replace &#8212; clinical judgment by qualified
    healthcare professionals. This assessment <strong>must not</strong> be used as the
    sole basis for diagnosis or treatment decisions. All findings require clinical
    correlation and confirmation by a licensed clinician.
    <br><br>
    Model version: RF-v2.1 &nbsp;|&nbsp;
    Explanation method: SHAP TreeExplainer &nbsp;|&nbsp;
    Report ID: {report_id} &nbsp;|&nbsp;
    Audit log: audit_log.jsonl
</div>
""", unsafe_allow_html=True)
