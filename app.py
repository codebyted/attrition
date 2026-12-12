"""
app.py
======
Streamlit dashboard for Employee Attrition Prediction.

Loads model/model.pkl (produced by train.py) once and uses it for inference.
No training logic lives here.

Two tabs
─────────
  Tab 1 – Single Employee  : manual input form → instant prediction
  Tab 2 – Bulk Upload      : upload CSV → batch predictions → downloadable CSV

Prediction honesty
───────────────────
All risk factor suggestions are derived exclusively from the actual input
values for that row.  No generic HR text is shown unless it is supported by
a specific threshold breach in the data.
"""

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path

from preprocess import (
    preprocess, SCHEMA, FEATURE_COLS,
    NUMERIC_COLS, CAT_COLS, CAT_OPTIONS,
)

# ── Paths ──────────────────────────────────────────────────────────────────────
MODEL_PATH = Path(__file__).resolve().parent / "model" / "model.pkl"

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Attrition Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=JetBrains+Mono:wght@500&display=swap');

html, body, [class*="css"]      { font-family:'DM Sans',sans-serif; }
.stApp                          { background:#0f1117; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { background:#161b27; border-radius:12px; padding:4px; gap:4px; }
.stTabs [data-baseweb="tab"]      { border-radius:8px; color:#718096; font-weight:500; }
.stTabs [aria-selected="true"]    { background:#6366f1 !important; color:white !important; }

/* Generic card */
.card { background:#161b27; border:1px solid #1e2535; border-radius:14px; padding:22px 26px; margin-bottom:16px; }
.card-title { font-size:.7rem; color:#6366f1; text-transform:uppercase; letter-spacing:1.5px; font-weight:600; margin-bottom:14px; }

/* Gauge */
.gauge-wrap  { text-align:center; padding:24px 0 10px; }
.gauge-pct   { font-size:3.5rem; font-weight:700; font-family:'JetBrains Mono',monospace; }
.gauge-label { font-size:.85rem; color:#718096; margin-top:4px; }

/* Risk badge */
.badge        { display:inline-block; border-radius:999px; padding:6px 22px; font-weight:700; font-size:1rem; margin-top:10px; letter-spacing:.5px; }
.badge-green  { background:#1a3a26; color:#68d391; border:1px solid #38a169; }
.badge-yellow { background:#2d2a14; color:#f6e05e; border:1px solid #d69e2e; }
.badge-red    { background:#2d1515; color:#fc8181; border:1px solid #e53e3e; }

/* Probability bar */
.prob-track { background:#1e2535; border-radius:999px; height:12px; width:100%; overflow:hidden; margin:8px 0 2px; }

/* Mini metric card */
.metric-card  { background:#161b27; border:1px solid #1e2535; border-radius:12px; padding:18px 20px; text-align:center; }
.metric-label { font-size:.72rem; color:#718096; text-transform:uppercase; letter-spacing:1px; }
.metric-value { font-size:1.9rem; font-weight:700; font-family:'JetBrains Mono',monospace; }

/* Factor card */
.factor-card { background:#1a2035; border:1px solid #2d3748; border-left:3px solid #f6ad55; border-radius:10px; padding:12px 16px; margin-bottom:10px; color:#e2e8f0; font-size:.9rem; line-height:1.55; }

/* Predict button */
.stButton > button { background:linear-gradient(135deg,#6366f1,#8b5cf6); color:white !important; border:none; border-radius:10px; font-weight:600; font-size:1rem; padding:.7rem 2.2rem; transition:all .2s ease; width:100%; }
.stButton > button:hover { transform:translateY(-2px); box-shadow:0 8px 25px rgba(99,102,241,.45); }

label         { color:#a0aec0 !important; font-size:.85rem !important; }
hr            { border-color:#1e2535 !important; }
h1,h2,h3      { color:#e2e8f0 !important; }
p, li         { color:#a0aec0; }
.stDataFrame  { border-radius:10px; overflow:hidden; }
</style>
""", unsafe_allow_html=True)


# ── Model loading (cached) ────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def load_model() -> dict | None:
    """
    Load model/model.pkl exactly once.  Returns the package dict or None.
    The package contains: model, features, medians, cat_cols, metrics.
    """
    if not MODEL_PATH.exists():
        return None
    try:
        return joblib.load(MODEL_PATH)
    except Exception as e:
        st.error(f"❌ Failed to load model: `{e}`")
        return None


# ── Colour helpers ────────────────────────────────────────────────────────────
def pct_color(p: float) -> str:
    return "#68d391" if p < 0.3 else ("#f6e05e" if p < 0.7 else "#fc8181")

def bar_color(p: float) -> str:
    return "#38a169" if p < 0.3 else ("#d69e2e" if p < 0.7 else "#e53e3e")

def risk_label(p: float) -> str:
    return "LOW" if p < 0.3 else ("MEDIUM" if p < 0.7 else "HIGH")

def risk_badge_html(p: float) -> str:
    cls = "badge-green" if p < 0.3 else ("badge-yellow" if p < 0.7 else "badge-red")
    icon = "🟢" if p < 0.3 else ("🟡" if p < 0.7 else "🔴")
    return f'<span class="badge {cls}">{icon} {risk_label(p)} RISK</span>'


# ── Grounded risk factor analysis ─────────────────────────────────────────────
def get_risk_factors(row: dict) -> list[str]:
    """
    Return a list of retention tips derived ONLY from the input values.
    Every tip is gated by a concrete threshold — nothing generic is shown.

    This keeps predictions honest: if the data doesn't show a problem,
    no suggestion for that area is generated.
    """
    tips = []

    if row.get("OverTime") == "Yes":
        tips.append("⏰ **Overtime = Yes.** Employee regularly works beyond contracted hours — a leading cause of burnout and attrition.")

    if row.get("JobSatisfaction", 4) <= 2:
        tips.append(f"😐 **Job Satisfaction = {row['JobSatisfaction']}/4.** Below average — consider a role review or enrichment conversation.")

    if row.get("EnvironmentSatisfaction", 4) <= 2:
        tips.append(f"🏢 **Environment Satisfaction = {row['EnvironmentSatisfaction']}/4.** Low comfort with the work environment.")

    if row.get("WorkLifeBalance", 4) <= 2:
        tips.append(f"⚖️ **Work-Life Balance = {row['WorkLifeBalance']}/4.** Below average — consider flexible hours or workload audit.")

    if row.get("JobInvolvement", 4) <= 2:
        tips.append(f"🔗 **Job Involvement = {row['JobInvolvement']}/4.** Low engagement — consider assigning higher-visibility projects.")

    ysp = row.get("YearsSinceLastPromotion", 0)
    if ysp >= 4:
        tips.append(f"📈 **{ysp} years since last promotion.** Long gap — define a clear career-path plan.")

    yac = row.get("YearsAtCompany", 0)
    yir = row.get("YearsInCurrentRole", 0)
    if yir >= 4 and yir >= yac * 0.6:
        tips.append(f"🔄 **{yir} years in same role** (out of {yac} at company). Role stagnation is a common attrition driver.")

    ncw = row.get("NumCompaniesWorked", 0)
    if ncw >= 5:
        tips.append(f"🏃 **{ncw} companies worked at.** High mobility history — invest in early-tenure engagement.")

    mi = row.get("MonthlyIncome", 99999)
    if mi < 3000:
        tips.append(f"💰 **Monthly Income = ${mi:,}.** Below $3,000 — benchmark against market rates.")

    dfh = row.get("DistanceFromHome", 0)
    if dfh >= 20:
        tips.append(f"🚗 **Distance from home = {dfh} km.** Long commute — consider hybrid/remote options.")

    sol = row.get("StockOptionLevel", 1)
    if sol == 0:
        tips.append("💹 **Stock Option Level = 0.** No equity stake — consider offering a level-1 option grant.")

    ttly = row.get("TrainingTimesLastYear", 99)
    if ttly <= 1:
        tips.append(f"🎓 **Training times last year = {ttly}.** Minimal development investment signals low growth opportunity.")

    rs = row.get("RelationshipSatisfaction", 4)
    if rs <= 2:
        tips.append(f"🤝 **Relationship Satisfaction = {rs}/4.** Poor interpersonal relationships — explore team/manager dynamics.")

    return tips


# ── Manual input form builder ─────────────────────────────────────────────────
def build_input_form() -> dict:
    """
    Render one widget per schema feature, laid out in a 3-column grid.
    Returns a dict {feature: value} ready to be turned into a DataFrame.
    Uses CAT_OPTIONS for selectboxes and SCHEMA min/max for sliders.
    """
    inputs = {}
    col_widgets = st.columns(3)
    idx = 0

    for feature, meta in SCHEMA.items():
        label = feature.replace("_", " ")

        with col_widgets[idx % 3]:
            if meta["kind"] == "categorical":
                options = CAT_OPTIONS.get(feature, [meta["default"]])
                default_idx = options.index(meta["default"]) if meta["default"] in options else 0
                inputs[feature] = st.selectbox(label, options=options, index=default_idx, key=f"inp_{feature}")

            else:  # numeric
                # Derive slider bounds from SCHEMA default; use fixed reasonable ranges
                RANGES = {
                    "Age":                    (18, 65, 1),
                    "DailyRate":              (100, 1500, 10),
                    "DistanceFromHome":       (1, 60, 1),
                    "Education":              (1, 5, 1),
                    "EnvironmentSatisfaction":(1, 4, 1),
                    "HourlyRate":             (10, 100, 1),
                    "JobInvolvement":         (1, 4, 1),
                    "JobLevel":               (1, 5, 1),
                    "JobSatisfaction":        (1, 4, 1),
                    "MonthlyIncome":          (1000, 20000, 100),
                    "MonthlyRate":            (2000, 27000, 100),
                    "NumCompaniesWorked":     (0, 10, 1),
                    "PercentSalaryHike":      (10, 25, 1),
                    "PerformanceRating":      (1, 4, 1),
                    "RelationshipSatisfaction":(1, 4, 1),
                    "StockOptionLevel":       (0, 3, 1),
                    "TotalWorkingYears":      (0, 40, 1),
                    "TrainingTimesLastYear":  (0, 6, 1),
                    "WorkLifeBalance":        (1, 4, 1),
                    "YearsAtCompany":         (0, 40, 1),
                    "YearsInCurrentRole":     (0, 18, 1),
                    "YearsSinceLastPromotion":(0, 15, 1),
                    "YearsWithCurrManager":   (0, 17, 1),
                }
                lo, hi, step = RANGES.get(feature, (0, 100, 1))
                default = int(meta["default"])
                default = max(lo, min(hi, default))  # clamp to range
                inputs[feature] = st.slider(label, min_value=lo, max_value=hi,
                                            value=default, step=step, key=f"inp_{feature}")
        idx += 1

    return inputs


# ── Single Employee tab ───────────────────────────────────────────────────────
def tab_single(pkg: dict):
    model   = pkg["model"]
    medians = pkg["medians"]

    st.markdown('<div class="card"><div class="card-title">Employee Details</div>', unsafe_allow_html=True)
    inputs = build_input_form()
    st.markdown('</div>', unsafe_allow_html=True)

    _, btn_col, _ = st.columns([2, 1, 2])
    with btn_col:
        clicked = st.button("🔮 Predict Attrition")

    if not clicked:
        st.markdown(
            '<div style="text-align:center;color:#4a5568;margin-top:20px;font-size:.88rem">'
            'Fill in the employee details above and click '
            '<b style="color:#6366f1">Predict Attrition</b>.</div>',
            unsafe_allow_html=True,
        )
        return

    try:
        # Build a single-row DataFrame and run it through the identical
        # preprocessing pipeline used at training time
        raw_df = pd.DataFrame([inputs])
        X, _, _ = preprocess(raw_df, medians=medians, is_training=False)
        prob = float(model.predict_proba(X)[0][1])
    except Exception as e:
        st.error(f"❌ Prediction failed: `{e}`")
        return

    # ── Result display ────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns([1, 2])

    with left:
        st.markdown(
            f'<div class="card gauge-wrap">'
            f'<div class="gauge-pct" style="color:{pct_color(prob)}">{prob:.0%}</div>'
            f'<div class="gauge-label">Probability of Leaving</div>'
            f'{risk_badge_html(prob)}'
            f'</div>',
            unsafe_allow_html=True,
        )

    with right:
        bc = bar_color(prob)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">Risk Breakdown</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div style="color:#a0aec0;font-size:.8rem;margin-bottom:4px">ATTRITION PROBABILITY</div>'
            f'<div class="prob-track"><div style="background:{bc};width:{prob:.1%};height:12px;border-radius:999px"></div></div>'
            f'<div style="display:flex;justify-content:space-between;font-size:.72rem;color:#4a5568">'
            f'<span>0%</span><span style="color:{bc};font-weight:700">{prob:.1%}</span><span>100%</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        for col, lbl, val, color in [
            (m1, "Leave Prob",  f"{prob:.1%}",    pct_color(prob)),
            (m2, "Stay Prob",   f"{1-prob:.1%}",  "#68d391"),
            (m3, "Risk Level",  risk_label(prob), pct_color(prob)),
        ]:
            with col:
                st.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-label">{lbl}</div>'
                    f'<div class="metric-value" style="color:{color}">{val}</div>'
                    f'</div>', unsafe_allow_html=True,
                )
        st.markdown('</div>', unsafe_allow_html=True)

    # Advisory message
    if prob >= 0.7:
        st.error("⚠️ **High attrition risk.** Immediate HR attention is recommended.")
    elif prob >= 0.3:
        st.warning("🟡 **Medium attrition risk.** Schedule a check-in conversation.")
    else:
        st.success("✅ **Low attrition risk.** Employee appears stable and engaged.")

    # Grounded risk factor suggestions
    tips = get_risk_factors(inputs)
    if tips and prob >= 0.3:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<div style="color:#e2e8f0;font-weight:600;font-size:.95rem;margin-bottom:8px">'
            '📌 Risk Factors Detected (based on this employee\'s inputs)</div>',
            unsafe_allow_html=True,
        )
        for tip in tips:
            st.markdown(f'<div class="factor-card">{tip}</div>', unsafe_allow_html=True)

    with st.expander("🔍 Full Input Summary"):
        st.dataframe(
            pd.DataFrame(list(inputs.items()), columns=["Feature", "Value"]),
            width="stretch", hide_index=True,
        )


# ── Bulk Upload tab ───────────────────────────────────────────────────────────
def tab_bulk(pkg: dict):
    model   = pkg["model"]
    medians = pkg["medians"]

    st.markdown(
        '<div class="card"><div class="card-title">Batch Attrition Scoring</div>'
        '<p style="color:#718096;font-size:.88rem;margin-bottom:0">'
        'Upload a CSV. Column names are auto-normalised — headers do not need '
        'to match exactly.</p></div>',
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded is None:
        return

    try:
        df_raw = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"❌ Could not read file: `{e}`")
        return

    st.markdown(f"**Preview** ({len(df_raw):,} rows loaded):")
    st.dataframe(df_raw.head(), width="stretch")

    try:
        # Same preprocessing as training — medians come from the saved package
        X, _, _ = preprocess(df_raw, medians=medians, is_training=False)
        probs = model.predict_proba(X)[:, 1]
    except Exception as e:
        st.error(f"❌ Prediction failed: `{e}`")
        st.caption("Make sure the CSV contains recognisable employee feature columns.")
        return

    # Build result DataFrame
    result_df = df_raw.copy()
    result_df["Attrition_Probability"] = np.round(probs, 4)
    result_df["Risk_Level"] = pd.cut(
        result_df["Attrition_Probability"],
        bins=[-np.inf, 0.3, 0.7, np.inf],
        right=False,  # [0.3, 0.7) is Medium, matching the counts and colours
        labels=["Low", "Medium", "High"],
    )

    # Summary metrics
    st.markdown("<br>", unsafe_allow_html=True)
    high  = (probs >= 0.7).sum()
    med   = ((probs >= 0.3) & (probs < 0.7)).sum()
    low   = (probs < 0.3).sum()
    avg_p = float(probs.mean())

    c1, c2, c3, c4, c5 = st.columns(5)
    for col, lbl, val, color in [
        (c1, "Total Employees", f"{len(df_raw):,}", "#a0aec0"),
        (c2, "High Risk",       f"{high:,}",        "#fc8181"),
        (c3, "Medium Risk",     f"{med:,}",         "#f6e05e"),
        (c4, "Low Risk",        f"{low:,}",         "#68d391"),
        (c5, "Avg Attrition",   f"{avg_p:.1%}",     pct_color(avg_p)),
    ]:
        with col:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-label">{lbl}</div>'
                f'<div class="metric-value" style="color:{color}">{val}</div>'
                f'</div>', unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # Conditional row styling — same bands as Risk_Level (Low < 0.3 <= Medium < 0.7 <= High)
    def style_rows(row):
        p  = row["Attrition_Probability"]
        bg = ("background-color:#2d1515;color:#fc8181" if p >= 0.7
              else "background-color:#2d2a14;color:#f6e05e" if p >= 0.3
              else "background-color:#142d1e;color:#68d391")
        return [bg] * len(row)

    st.dataframe(
        result_df.style.apply(style_rows, axis=1),
        width="stretch",
        height=420,
    )

    # Download
    csv_bytes = result_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Results CSV",
        data=csv_bytes,
        file_name="attrition_predictions.csv",
        mime="text/csv",
    )


# ── Model metrics sidebar ─────────────────────────────────────────────────────
def show_metrics_sidebar(pkg: dict):
    metrics = pkg.get("metrics")
    if not metrics:
        return
    with st.sidebar:
        st.markdown("### 📊 Model Performance (Test Set)")
        for cls in ["Stay (0)", "Leave (1)"]:
            if cls in metrics:
                m = metrics[cls]
                st.markdown(f"**{cls}**")
                st.markdown(
                    f"Precision: `{m['precision']:.2f}` | "
                    f"Recall: `{m['recall']:.2f}` | "
                    f"F1: `{m['f1-score']:.2f}`"
                )
        acc = metrics.get("accuracy")
        if acc:
            st.markdown(f"**Overall Accuracy:** `{acc:.2f}`")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    st.markdown(
        '<h1 style="font-size:2rem;font-weight:700;color:#e2e8f0;margin-bottom:0">'
        '🧠 Employee Attrition Predictor</h1>'
        '<p style="color:#718096;margin-top:4px;font-size:.9rem">'
        'Powered by CatBoost · Multi-company dataset · Honest, grounded predictions</p>',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    # Fail gracefully if model file is absent
    if not MODEL_PATH.exists():
        st.error(
            "❌ **Model not found:** `model/model.pkl` does not exist.\n\n"
            "Run `python train.py` first to train and save the model."
        )
        st.info("**Quick start:**\n```\npython train.py\nstreamlit run app.py\n```")
        return

    pkg = load_model()
    if pkg is None:
        return  # error already shown by load_model()

    show_metrics_sidebar(pkg)

    tab1, tab2 = st.tabs(["👤  Single Employee", "📂  Bulk Upload"])

    with tab1:
        tab_single(pkg)
    with tab2:
        tab_bulk(pkg)


if __name__ == "__main__":
    main()
