"""
STEP 1: Load & Explore the Job Postings Dataset
-------------------------------------------------
Dataset: EMSCAD (Employment Scam Aegean Dataset)
Source : 17,880 real job postings, labeled genuine (0) / fraudulent (1)
Goal   : Load the raw CSV, inspect it, and save a lightly cleaned
         version to data/clean_job_postings.csv for the next step.

Run:
    python src/01_load_explore_data.py
"""

import pandas as pd
import os

RAW_PATH = os.path.join(os.path.dirname(__file__), "data", "fake_job_postings.csv")
CLEAN_PATH = os.path.join(os.path.dirname(__file__), "data", "clean_job_postings.csv")


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} rows, {len(df.columns)} columns")
    return df


def explore_data(df: pd.DataFrame) -> None:
    print("\n--- Class balance (fraudulent) ---")
    print(df["fraudulent"].value_counts())
    print(f"Fraud rate: {df['fraudulent'].mean()*100:.2f}%")

    print("\n--- Missing values ---")
    print(df.isnull().sum().sort_values(ascending=False).head(10))

    print("\n--- Sample fraudulent posting ---")
    fake_example = df[df["fraudulent"] == 1].iloc[0]
    print("Title:", fake_example["title"])
    print("Description (first 300 chars):", str(fake_example["description"])[:300])

    print("\n--- Sample genuine posting ---")
    real_example = df[df["fraudulent"] == 0].iloc[0]
    print("Title:", real_example["title"])
    print("Description (first 300 chars):", str(real_example["description"])[:300])


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Light cleaning: fill missing text fields, combine text columns,
    keep only what we need for modeling later."""
    text_cols = ["company_profile", "description", "requirements", "benefits"]
    for col in text_cols:
        df[col] = df[col].fillna("")

    # Combine all text into a single field — this is what our NLP model
    # will read in Step 2 (feature engineering).
    df["full_text"] = (
        df["title"].fillna("") + " " +
        df["company_profile"] + " " +
        df["description"] + " " +
        df["requirements"] + " " +
        df["benefits"]
    ).str.strip()

    keep_cols = [
        "job_id", "title", "location", "salary_range", "full_text",
        "telecommuting", "has_company_logo", "has_questions",
        "employment_type", "required_experience", "required_education",
        "industry", "fraudulent",
    ]
    clean_df = df[keep_cols].copy()
    return clean_df


if __name__ == "__main__":
    df = load_data(RAW_PATH)
    explore_data(df)
    clean_df = clean_data(df)
    clean_df.to_csv(CLEAN_PATH, index=False)
    print(f"\nSaved cleaned dataset to: {CLEAN_PATH}")
    print(f"Clean shape: {clean_df.shape}")
