"""
STEP 5: Composite Trust Score + Summary Analytics
-----------------------------------------------------
Combines:
  - Pillar 1: Fraud probability from the trained classifier (Step 2)
  - Pillar 2: Salary Realism Score (Step 3)
into ONE Trust Score (0-100) per job posting, plus a plain-English
verdict label. Also generates summary analytics and charts — this is
the final, presentable output of the whole project.

Input : data/with_salary_scores.csv   (from Step 3)
        models/fraud_classifier.joblib, models/tfidf_vectorizer.joblib (from Step 2)
Output: data/final_trust_scores.csv
        outputs/trust_score_distribution.png
        outputs/industry_risk_breakdown.png

Run:
    python 05_composite_trust_score.py
"""

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # no GUI needed, just save PNG files
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "data", "with_salary_scores.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "fraud_classifier.joblib")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.joblib")
OUTPUT_CSV = os.path.join(BASE_DIR, "data", "final_trust_scores.csv")
CHARTS_DIR = os.path.join(BASE_DIR, "outputs")

# How much each pillar contributes to the final score.
# Fraud text-pattern signal is weighted higher since it directly reads
# scam language; salary realism is a supporting signal.
WEIGHT_FRAUD_MODEL = 0.65
WEIGHT_SALARY = 0.35


def load_everything():
    df = pd.read_csv(DATA_PATH)
    df["full_text"] = df["full_text"].fillna("")
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    print(f"Loaded {len(df):,} postings, model, and vectorizer")
    return df, model, vectorizer


def add_fraud_probability(df, model, vectorizer):
    """Run every posting through the trained classifier to get a
    fraud probability (0.0-1.0), then convert to a 0-100 'genuineness'
    score where 100 = looks genuine, 0 = looks fraudulent."""
    X = vectorizer.transform(df["full_text"])
    fraud_proba = model.predict_proba(X)[:, 1]  # probability of being fraudulent
    df["fraud_probability"] = fraud_proba
    df["fraud_text_score"] = (1 - fraud_proba) * 100  # invert: high score = genuine-looking text
    return df


def compute_composite_trust_score(df):
    """Weighted combination of the two pillars into one final score."""
    df["trust_score"] = (
        WEIGHT_FRAUD_MODEL * df["fraud_text_score"] +
        WEIGHT_SALARY * df["salary_realism_score"]
    ).round(1)

    def verdict(score):
        if score >= 75:
            return "Likely Genuine"
        elif score >= 45:
            return "Worth a Closer Look"
        else:
            return "High Risk"

    df["trust_verdict"] = df["trust_score"].apply(verdict)
    return df


def print_summary(df):
    print("\n--- Trust Verdict Breakdown (all postings) ---")
    print(df["trust_verdict"].value_counts())

    print("\n--- Model Sanity Check: does Trust Score actually separate real fraud? ---")
    actual_fraud = df[df["fraudulent"] == 1]
    actual_genuine = df[df["fraudulent"] == 0]
    print(f"Avg Trust Score for ACTUAL fraudulent postings : {actual_fraud['trust_score'].mean():.1f}/100")
    print(f"Avg Trust Score for ACTUAL genuine postings    : {actual_genuine['trust_score'].mean():.1f}/100")
    print("(Big gap between these two numbers = the score is working correctly)")

    print("\n--- Top 10 Riskiest Postings (lowest Trust Score) ---")
    riskiest = df.nsmallest(10, "trust_score")[["title", "trust_score", "trust_verdict", "fraudulent"]]
    print(riskiest.to_string(index=False))

    print("\n--- Industries with Highest Average Risk (lowest avg trust score) ---")
    industry_risk = (
        df.dropna(subset=["industry"])
        .groupby("industry")["trust_score"]
        .agg(["mean", "count"])
    )
    industry_risk = industry_risk[industry_risk["count"] >= 20]  # need enough samples
    industry_risk = industry_risk.sort_values("mean").head(10)
    print(industry_risk.round(1).to_string())


def make_charts(df):
    os.makedirs(CHARTS_DIR, exist_ok=True)

    # Chart 1: Trust Score distribution, genuine vs fraudulent
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df[df["fraudulent"] == 0]["trust_score"], bins=30, alpha=0.6,
            label="Actual Genuine", color="#2E7D32")
    ax.hist(df[df["fraudulent"] == 1]["trust_score"], bins=30, alpha=0.6,
            label="Actual Fraudulent", color="#C62828")
    ax.set_xlabel("Trust Score (0-100)")
    ax.set_ylabel("Number of Postings")
    ax.set_title("Trust Score Distribution: Genuine vs Fraudulent Postings")
    ax.legend()
    fig.tight_layout()
    path1 = os.path.join(CHARTS_DIR, "trust_score_distribution.png")
    fig.savefig(path1, dpi=150)
    plt.close(fig)
    print(f"\nSaved chart: {path1}")

    # Chart 2: Riskiest industries
    industry_risk = (
        df.dropna(subset=["industry"])
        .groupby("industry")["trust_score"]
        .agg(["mean", "count"])
    )
    industry_risk = industry_risk[industry_risk["count"] >= 20].sort_values("mean").head(10)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(industry_risk.index, industry_risk["mean"], color="#C62828")
    ax.set_xlabel("Average Trust Score (lower = riskier)")
    ax.set_title("Top 10 Highest-Risk Industries (min 20 postings)")
    ax.invert_yaxis()
    fig.tight_layout()
    path2 = os.path.join(CHARTS_DIR, "industry_risk_breakdown.png")
    fig.savefig(path2, dpi=150)
    plt.close(fig)
    print(f"Saved chart: {path2}")


if __name__ == "__main__":
    df, model, vectorizer = load_everything()
    df = add_fraud_probability(df, model, vectorizer)
    df = compute_composite_trust_score(df)

    print_summary(df)
    make_charts(df)

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved final dataset with Trust Scores to: {OUTPUT_CSV}")
