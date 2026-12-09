"""
STEP 6: Interactive JobSignal App
------------------------------------
A live, interactive tool: paste a job posting, get an instant Trust Score
with a visual gauge, verdict, and the specific red-flag words that drove
the score.

Run:
    streamlit run 06_app.py

Then open the local URL it prints (usually http://localhost:8501).
"""

import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "models", "fraud_classifier.joblib")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.joblib")
DATA_PATH = os.path.join(BASE_DIR, "data", "clean_job_postings.csv")

WEIGHT_FRAUD_MODEL = 0.65
WEIGHT_SALARY = 0.35

st.set_page_config(page_title="JobSignal — Trust Score", page_icon="🛡️", layout="centered")

# ---------------- Styling ----------------
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .big-title {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00c6ff, #7d5fff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .subtitle { color: #9aa0a6; font-size: 1.05rem; margin-top: 0; }
    .flag-chip {
        display: inline-block;
        background: #2b1f1f;
        color: #ff8a80;
        border: 1px solid #ff5252;
        border-radius: 20px;
        padding: 4px 14px;
        margin: 4px 6px 4px 0;
        font-size: 0.9rem;
    }
    .verdict-box {
        border-radius: 14px;
        padding: 18px 24px;
        margin-top: 10px;
        text-align: center;
        font-size: 1.4rem;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model_artifacts():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


@st.cache_data
def load_industry_benchmarks():
    df = pd.read_csv(DATA_PATH)

    def parse_salary(s):
        if pd.isna(s):
            return None
        try:
            parts = str(s).split("-")
            low, high = float(parts[0]), float(parts[1])
            if low <= 0 or high < low:
                return None
            return (low + high) / 2
        except Exception:
            return None

    df["salary_mid"] = df["salary_range"].apply(parse_salary)
    valid = df.dropna(subset=["salary_mid", "industry"])
    benchmarks = valid.groupby("industry")["salary_mid"].agg(["median", "std", "count"])
    benchmarks = benchmarks[benchmarks["count"] >= 5]
    industries = sorted(benchmarks.index.tolist())
    return benchmarks, industries


def salary_realism_score(salary_mid, industry, benchmarks):
    if salary_mid is None or salary_mid <= 0:
        return 55, "No salary provided — mild flag, vagueness is common in scams but also common in real postings"
    if industry == "(none / not sure)" or industry not in benchmarks.index:
        return 65, "No industry benchmark available to compare against"

    median = benchmarks.loc[industry, "median"]
    std = benchmarks.loc[industry, "std"] or 1
    z = (salary_mid - median) / std

    if z > 2:
        return 15, f"Salary is {z:.1f} std devs ABOVE the {industry} median (₹{median:,.0f}) — classic bait pricing"
    elif z > 1:
        return 50, f"Salary is notably above the {industry} median (₹{median:,.0f}) — worth double-checking"
    else:
        return 95, f"Salary is consistent with the {industry} median (₹{median:,.0f})"


def get_top_red_flags(text, model, vectorizer, top_n=6):
    """Find which words/phrases IN THIS SPECIFIC POSTING most strongly
    pushed the model toward 'fraudulent'."""
    X = vectorizer.transform([text])
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefficients = model.coef_[0]

    present_indices = X.nonzero()[1]
    if len(present_indices) == 0:
        return []

    present_words = feature_names[present_indices]
    present_weights = coefficients[present_indices]

    order = present_weights.argsort()[::-1]
    top_indices = order[:top_n]

    flags = [(present_words[i], present_weights[i]) for i in top_indices if present_weights[i] > 0.3]
    return flags


def make_gauge(score):
    if score >= 75:
        color = "#2ecc71"
    elif score >= 45:
        color = "#f1c40f"
    else:
        color = "#e74c3c"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": " / 100", "font": {"size": 40, "color": "white"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "white", "tickfont": {"color": "white"}},
            "bar": {"color": color, "thickness": 0.35},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 45], "color": "#3a1f1f"},
                {"range": [45, 75], "color": "#3a331a"},
                {"range": [75, 100], "color": "#1a3320"},
            ],
        },
    ))
    fig.update_layout(
        height=280,
        margin=dict(l=20, r=20, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "white"},
    )
    return fig


# ---------------- Header ----------------
st.markdown('<p class="big-title">🛡️ JobSignal</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Paste a job posting. Get an instant Trust Score.</p>', unsafe_allow_html=True)
st.write("")

model, vectorizer = load_model_artifacts()
benchmarks, industries = load_industry_benchmarks()

# ---------------- Input ----------------
job_text = st.text_area(
    "Job title + description",
    height=200,
    placeholder="Paste the job title and full description here...\n\ne.g. 'Payroll Data Entry Clerk - Earn $100-200 Daily! No experience needed, work from home, click the link below to apply now...'"
)

col1, col2 = st.columns(2)
with col1:
    industry = st.selectbox("Industry (optional)", ["(none / not sure)"] + industries)
with col2:
    salary_input = st.text_input("Salary range (optional)", placeholder="e.g. 50000-65000")

analyze = st.button("🔍 Analyze Trust Score", use_container_width=True, type="primary")

# ---------------- Analysis ----------------
if analyze:
    if not job_text.strip():
        st.warning("Paste a job description first.")
    else:
        salary_mid = None
        if salary_input.strip():
            try:
                parts = salary_input.split("-")
                salary_mid = (float(parts[0]) + float(parts[1])) / 2
            except Exception:
                st.info("Couldn't parse salary — expected format like '50000-65000'. Continuing without it.")

        X = vectorizer.transform([job_text])
        fraud_proba = model.predict_proba(X)[0][1]
        fraud_text_score = (1 - fraud_proba) * 100

        salary_score, salary_reason = salary_realism_score(salary_mid, industry, benchmarks)

        trust_score = round(WEIGHT_FRAUD_MODEL * fraud_text_score + WEIGHT_SALARY * salary_score, 1)

        if trust_score >= 75:
            verdict, vcolor = "✅ Likely Genuine", "#1a3320"
        elif trust_score >= 45:
            verdict, vcolor = "⚠️ Worth a Closer Look", "#3a331a"
        else:
            verdict, vcolor = "🚨 High Risk", "#3a1f1f"

        st.plotly_chart(make_gauge(trust_score), use_container_width=True)
        st.markdown(
            f'<div class="verdict-box" style="background:{vcolor};">{verdict}</div>',
            unsafe_allow_html=True,
        )

        st.write("")
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Text/Language Signal", f"{fraud_text_score:.0f}/100",
                       help="Based on scam-pattern language detected by the trained classifier")
        with c2:
            st.metric("Salary Realism", f"{salary_score:.0f}/100", help=salary_reason)

        flags = get_top_red_flags(job_text, model, vectorizer)
        if flags:
            st.write("")
            st.subheader("🚩 Words/phrases that raised suspicion")
            chips = "".join(f'<span class="flag-chip">{w}</span>' for w, _ in flags)
            st.markdown(chips, unsafe_allow_html=True)
        else:
            st.write("")
            st.success("No strong red-flag language detected in this posting.")

        with st.expander("Why this salary score?"):
            st.write(salary_reason)

st.write("")
st.caption("Model: Logistic Regression trained on the EMSCAD dataset (17,880 real job postings, 90% fraud recall, 0.98 ROC-AUC). Educational project — not a substitute for your own judgement.")
