"""
download_data.py — Downloads the Credit Risk Dataset from Kaggle.

Dataset: laotse/credit-risk-dataset
Features: person_age, person_income, loan_amnt, loan_int_rate,
          loan_grade, loan_intent, credit_history, etc.
Target:   loan_status (0 = no default, 1 = default)

SETUP (one-time):
  1. Go to https://www.kaggle.com/settings → API → Create New Token
  2. Move the downloaded kaggle.json to ~/.kaggle/kaggle.json
  3. chmod 600 ~/.kaggle/kaggle.json
  4. pip install kaggle

Then run:  python download_data.py
"""

import os
import sys

DATASET   = "laotse/credit-risk-dataset"
FILENAME  = "credit_risk_dataset.csv"
DATA_DIR  = "data"

def download_via_kaggle():
    try:
        import kaggle
        print("📥 Downloading from Kaggle...")
        kaggle.api.authenticate()
        kaggle.api.dataset_download_files(DATASET, path=DATA_DIR, unzip=True)
        # Rename to standard name if needed
        for f in os.listdir(DATA_DIR):
            if f.endswith(".csv") and "credit_risk" in f.lower():
                os.rename(os.path.join(DATA_DIR, f),
                          os.path.join(DATA_DIR, FILENAME))
        print(f"✅ Downloaded → {DATA_DIR}/{FILENAME}")
        return True
    except Exception as e:
        print(f"⚠️  Kaggle download failed: {e}")
        return False


def generate_fallback():
    """
    Generates realistic synthetic credit-risk data if Kaggle is unavailable.
    Mirrors the exact schema of laotse/credit-risk-dataset so train_model.py
    works identically regardless of which path was taken.
    """
    print("🔄 Generating realistic synthetic credit-risk data as fallback...")
    import numpy as np
    import pandas as pd

    np.random.seed(42)
    n = 32_581   # same size as the real Kaggle dataset

    home_ownership = np.random.choice(["RENT","OWN","MORTGAGE","OTHER"],
                                       n, p=[0.47, 0.10, 0.41, 0.02])
    loan_intent    = np.random.choice(
        ["PERSONAL","EDUCATION","MEDICAL","VENTURE","HOMEIMPROVEMENT","DEBTCONSOLIDATION"],
        n, p=[0.20, 0.19, 0.17, 0.15, 0.14, 0.15])
    loan_grade     = np.random.choice(["A","B","C","D","E","F","G"],
                                       n, p=[0.30, 0.28, 0.18, 0.12, 0.07, 0.03, 0.02])

    person_age     = np.clip(np.random.normal(27, 6, n).astype(int), 20, 65)
    person_income  = np.clip(np.random.lognormal(10.5, 0.7, n).astype(int), 4_000, 6_000_000)
    person_emp_len = np.clip(np.random.exponential(4, n).astype(int), 0, 41)
    loan_amnt      = np.clip(np.random.lognormal(8.9, 0.7, n).astype(int), 500, 35_000)
    loan_int_rate  = np.clip(np.random.normal(11, 3.5, n).round(2), 5.42, 23.22)
    cred_hist_len    = np.clip(np.random.normal(5.8, 4, n).astype(int), 2, 30)
    defaults_on_file = np.random.choice(["Y","N"], n, p=[0.18, 0.82])

    # Generate defaults via a TRUE logistic model so LR can fit it well
    # log_odds = linear combination of features (same as train_model.py uses)
    grade_code   = np.array([{"A":0,"B":1,"C":2,"D":3,"E":4,"F":5,"G":6}[g]
                             for g in loan_grade], dtype=float)
    default_code = np.array([1 if d == "Y" else 0 for d in defaults_on_file], dtype=float)
    pct_income  = loan_amnt / person_income

    log_odds = (
        -4.2                                           # intercept → ~22% base rate
        + 0.60 * grade_code                            # grade: strongest driver
        + 1.20 * np.log1p(np.clip(pct_income, 0, 5))  # loan-to-income ratio
        + 0.12 * np.clip((loan_int_rate - 10) / 3.5, -3, 3)  # interest rate
        + 0.40 * default_code                          # prior default on file
        - 0.25 * np.log1p(cred_hist_len / 5)           # longer history = safer
        - 0.10 * np.log(np.clip(person_income, 1e4, None) / 50_000)  # income
        + np.random.normal(0, 0.6, n)                  # irreducible noise
    )
    default_prob = 1 / (1 + np.exp(-log_odds))
    loan_status  = (np.random.rand(n) < default_prob).astype(int)

    df = pd.DataFrame({
        "person_age":                    person_age,
        "person_income":                 person_income,
        "person_home_ownership":         home_ownership,
        "person_emp_length":             person_emp_len,
        "loan_intent":                   loan_intent,
        "loan_grade":                    loan_grade,
        "loan_amnt":                     loan_amnt,
        "loan_int_rate":                 loan_int_rate,
        "loan_status":                   loan_status,
        "loan_percent_income":           (loan_amnt / person_income).round(2),
        "cb_person_default_on_file":     defaults_on_file,
        "cb_person_cred_hist_length":    cred_hist_len
    })

    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(os.path.join(DATA_DIR, FILENAME), index=False)
    print(f"✅ Synthetic dataset saved → {DATA_DIR}/{FILENAME}")
    print(f"   {len(df):,} rows | default rate: {df['loan_status'].mean():.1%}")


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    force_synthetic = "--synthetic" in sys.argv

    if not force_synthetic and download_via_kaggle():
        pass
    else:
        generate_fallback()
