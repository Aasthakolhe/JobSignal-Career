"""
STEP 2: Train the "Red Flag" Fraud Classifier
-----------------------------------------------
Input : data/clean_job_postings.csv (produced by Step 1)
Goal  : Turn job text into numeric features (TF-IDF), train a classifier
        that outputs a fraud probability, evaluate it properly (the
        dataset is imbalanced: only 4.84% fraud), and save the trained
        model + vectorizer so Step 4 (the live API) can reuse them.

Run:
    python 02_train_model.py
"""

import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

CLEAN_PATH = os.path.join(os.path.dirname(__file__), "data", "clean_job_postings.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "fraud_classifier.joblib")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib")


def load_clean_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["full_text"] = df["full_text"].fillna("")
    print(f"Loaded {len(df):,} cleaned rows")
    return df


def build_features(df: pd.DataFrame):
    """Convert job text into TF-IDF numeric features.
    TF-IDF weighs words by how distinctive they are to a document,
    not just how often they appear — e.g. 'salary' appears everywhere
    so it gets a low weight, but 'wire transfer' is rare and distinctive
    so it gets a high weight when it does appear."""
    vectorizer = TfidfVectorizer(
        max_features=5000,   # keep the 5000 most informative words/phrases
        ngram_range=(1, 2),  # single words AND two-word phrases (e.g. "no experience")
        stop_words="english",
        min_df=3,            # ignore words that appear in fewer than 3 postings
    )
    X = vectorizer.fit_transform(df["full_text"])
    y = df["fraudulent"]
    return X, y, vectorizer


def train_model(X_train, y_train):
    """class_weight='balanced' is the key line here — it automatically
    up-weights the rare fraud class during training so the model doesn't
    just learn to always predict 'genuine' and coast to 95% accuracy."""
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=["Genuine", "Fraudulent"]))

    print("--- Confusion Matrix ---")
    cm = confusion_matrix(y_test, y_pred)
    print(f"                Predicted Genuine   Predicted Fraudulent")
    print(f"Actual Genuine       {cm[0][0]:>6}              {cm[0][1]:>6}")
    print(f"Actual Fraudulent    {cm[1][0]:>6}              {cm[1][1]:>6}")

    auc = roc_auc_score(y_test, y_proba)
    print(f"\nROC-AUC Score: {auc:.4f}  (1.0 = perfect, 0.5 = random guessing)")


def show_top_fraud_words(model, vectorizer, n=15):
    """Interpretability: which words push the model most strongly
    toward predicting 'fraudulent'? Good for your report/demo."""
    feature_names = vectorizer.get_feature_names_out()
    coefficients = model.coef_[0]
    top_indices = coefficients.argsort()[-n:][::-1]
    print(f"\n--- Top {n} words/phrases that signal FRAUD ---")
    for idx in top_indices:
        print(f"  {feature_names[idx]:<25} weight={coefficients[idx]:.3f}")


if __name__ == "__main__":
    df = load_clean_data(CLEAN_PATH)
    X, y, vectorizer = build_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train size: {X_train.shape[0]:,} | Test size: {X_test.shape[0]:,}")

    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test)
    show_top_fraud_words(model, vectorizer)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"\nSaved model to: {MODEL_PATH}")
    print(f"Saved vectorizer to: {VECTORIZER_PATH}")
