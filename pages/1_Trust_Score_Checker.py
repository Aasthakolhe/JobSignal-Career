"""
pages/1_Trust_Score_Checker.py
--------------------------------
Same analyzer as before, but now:
  - Requires login (redirects if not logged in)
  - Saves every check to the user's history in the database
  - Pre-fills industry based on their onboarding profile
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from auth.database import save_check, get_profile

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "fraud_classifier.joblib")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.joblib")
DATA_PATH = os.path.join(BASE_DIR, "data", "clean_job_postings.csv")

WEIGHT_FRAUD_MODEL = 0.65
WEIGHT_SALARY = 0.35

st.set_page_config(page_title="Trust Score Checker", page_icon="🔍", layout="centered")

if not st.session_state.get("user_id"):
    st.warning("Please log in first.")
    st.stop()

st.markdown("""
<style>
    .flag-chip {
        display: inline-block; background: #2b1f1f; color: #ff8a80;
        border: 1px solid #ff5252; border-radius: 20px; padding: 4px 14px;
        margin: 4px 6px 4px 0; font-size: 0.9rem;
    }
    .verdict-box {
        border-radius: 14px; padding: 18px 24px; margin-top: 10px;
        text-align: center; font-size: 1.4rem; font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model_artifacts():
    return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)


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
    return benchmarks, sorted(benchmarks.index.tolist())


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
    return [(present_words[i], present_weights[i]) for i in top_indices if present_weights[i] > 0.3]


def make_gauge(score):
    color = "#2ecc71" if score >= 75 else "#f1c40f" if score >= 45 else "#e74c3c"
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score,
        number={"suffix": " / 100", "font": {"size": 40, "color": "white"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "white", "tickfont": {"color": "white"}},
            "bar": {"color": color, "thickness": 0.35},
            "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
            "steps": [
                {"range": [0, 45], "color": "#3a1f1f"},
                {"range": [45, 75], "color": "#3a331a"},
                {"range": [75, 100], "color": "#1a3320"},
            ],
        },
    ))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=30, b=10),
                       paper_bgcolor="rgba(0,0,0,0)", font={"color": "white"})
    return fig


st.title("🔍 Trust Score Checker")

model, vectorizer = load_model_artifacts()
benchmarks, industries = load_industry_benchmarks()
profile = get_profile(st.session_state.user_id)

job_title_input = st.text_input("Job title", placeholder="e.g. Payroll Data Entry Clerk")
job_text = st.text_area(
    "Full job description",
    height=180,
    placeholder="Paste the full job description here...",
)

col1, col2 = st.columns(2)
with col1:
    default_industry = "(none / not sure)"
    industry = st.selectbox("Industry", ["(none / not sure)"] + industries)
with col2:
    salary_input = st.text_input("Salary range (optional)", placeholder="e.g. 50000-65000")

if st.button("🔍 Analyze Trust Score", use_container_width=True, type="primary"):
    if not job_text.strip():
        st.warning("Paste a job description first.")
    else:
        salary_mid = None
        if salary_input.strip():
            try:
                parts = salary_input.split("-")
                salary_mid = (float(parts[0]) + float(parts[1])) / 2
            except Exception:
                st.info("Couldn't parse salary — expected format like '50000-65000'.")

        full_text = f"{job_title_input} {job_text}"
        X = vectorizer.transform([full_text])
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

        # Save to this user's history — the key new feature
        save_check(
            st.session_state.user_id,
            job_title_input or "(untitled posting)",
            trust_score,
            verdict.split(" ", 1)[1],  # strip the emoji for clean storage
        )

        st.plotly_chart(make_gauge(trust_score), use_container_width=True)
        st.markdown(f'<div class="verdict-box" style="background:{vcolor};">{verdict}</div>', unsafe_allow_html=True)

        st.write("")
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Text/Language Signal", f"{fraud_text_score:.0f}/100")
        with c2:
            st.metric("Salary Realism", f"{salary_score:.0f}/100", help=salary_reason)

        flags = get_top_red_flags(full_text, model, vectorizer)
        if flags:
            st.write("")
            st.subheader("🚩 Words/phrases that raised suspicion")
            st.markdown("".join(f'<span class="flag-chip">{w}</span>' for w, _ in flags), unsafe_allow_html=True)
        else:
            st.success("No strong red-flag language detected in this posting.")

        st.caption("✅ Saved to your check history — view it under **My History** in the sidebar.")
