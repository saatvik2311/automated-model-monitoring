"""
generate_data.py — Simulates 100 days of incoming loan applications.

After the model is trained on historical data (train_model.py), new customers
arrive daily. This script:
  1. Loads the trained model from data/model.pkl
  2. Generates 30 realistic loan applications per day for 100 days
  3. Scores each application through the real ML model → predicted label
  4. Simulates ground-truth outcomes (actuals) with intentional model drift
     after day 80 (mimics real-world covariate shift / population change)
  5. Saves everything to data/predictions.csv

Run after train_model.py:
  python generate_data.py
"""

import numpy as np
import pandas as pd
import pickle
import os
from features import build_feature_matrix, GRADE_MAP, INTENT_MAP, HOME_MAP, DEFAULT_MAP
from features import GRADE_LEVELS, INTENT_LEVELS

np.random.seed(0)

MODEL_PATH  = "data/model.pkl"
OUT_PATH    = "data/predictions.csv"

DAYS            = 100
SAMPLES_PER_DAY = 100   # 100 applicants/day → ~8 defaults → stable daily metrics
DRIFT_DAY       = 80    # population shift starts here

# ── Load model ─────────────────────────────────────────────────────────────────
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

print(f"✅ Loaded model from {MODEL_PATH}")

def sample_applicants(n, drift=False):
    """
    Sample n loan applicants as a DataFrame (raw strings for categoricals),
    then pass through build_feature_matrix for model scoring.
    drift=True shifts population toward riskier profiles (covariate shift).
    """
    if drift:
        grade_probs  = [0.05, 0.10, 0.20, 0.25, 0.20, 0.12, 0.08]
        income_mean, income_std = 10.1, 0.8
    else:
        grade_probs  = [0.30, 0.28, 0.18, 0.12, 0.07, 0.03, 0.02]
        income_mean, income_std = 10.5, 0.7

    grades     = np.random.choice(GRADE_LEVELS,   n, p=grade_probs)
    intents    = np.random.choice(INTENT_LEVELS,  n, p=[0.15, 0.19, 0.14, 0.17, 0.20, 0.15])
    ownerships = np.random.choice(list(HOME_MAP.keys()), n, p=[0.41, 0.02, 0.10, 0.47])
    defaults_on_file = np.random.choice(["N", "Y"], n, p=[0.82, 0.18])

    person_age    = np.clip(np.random.normal(27, 6, n).astype(int), 20, 65)
    person_income = np.clip(np.random.lognormal(income_mean, income_std, n).astype(int),
                            4_000, 6_000_000)
    emp_length    = np.clip(np.random.exponential(4, n).astype(int), 0, 41)
    loan_amnt     = np.clip(np.random.lognormal(8.9, 0.7, n).astype(int), 500, 35_000)
    loan_int_rate = np.clip(np.random.normal(11, 3.5, n).round(2), 5.42, 23.22)
    cred_hist     = np.clip(np.random.normal(5.8, 4, n).astype(int), 2, 30)
    pct_income    = (loan_amnt / person_income).round(2)

    df_raw = pd.DataFrame({
        "person_age":                    person_age,
        "person_income":                 person_income,
        "person_home_ownership":         ownerships,
        "person_emp_length":             emp_length,
        "loan_intent":                   intents,
        "loan_grade":                    grades,
        "loan_amnt":                     loan_amnt,
        "loan_int_rate":                 loan_int_rate,
        "loan_percent_income":           pct_income,
        "cb_person_default_on_file":     defaults_on_file,
        "cb_person_cred_hist_length":    cred_hist,
    })

    X = build_feature_matrix(df_raw)
    return X, df_raw

# ── Simulate 100 days ──────────────────────────────────────────────────────────
rows  = []
dates = pd.date_range("2024-01-01", periods=DAYS, freq="D")

for i, date in enumerate(dates):
    drift = (i >= DRIFT_DAY)

    X, df_day = sample_applicants(SAMPLES_PER_DAY, drift=drift)

    # Real model inference
    predicted  = model.predict(X)
    pred_proba = model.predict_proba(X)[:, 1]

    # Simulate actual outcomes:
    # Healthy period  → ~85% of predictions match actuals (model is well-calibrated)
    # Drift period    → ~63% agreement (population shift — model degrades)
    agreement_rate = 0.85 if not drift else 0.63
    actual = np.where(
        np.random.rand(SAMPLES_PER_DAY) < agreement_rate,
        predicted,
        1 - predicted
    )

    for j in range(SAMPLES_PER_DAY):
        row = df_day.iloc[j].to_dict()
        row["date"]       = date.strftime("%Y-%m-%d")
        row["predicted"]  = int(predicted[j])
        row["pred_proba"] = round(float(pred_proba[j]), 4)
        row["actual"]     = int(actual[j])
        rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(OUT_PATH, index=False)

print(f"✅ Generated {len(df):,} rows across {DAYS} days → {OUT_PATH}")
print(f"   Healthy period (days 1–{DRIFT_DAY}): ~85% model agreement")
print(f"   Drift period (days {DRIFT_DAY+1}–{DAYS}):  ~63% model agreement  ← triggers alerts")
print(f"\n   Overall default rate in predictions: {df['predicted'].mean():.1%}")
print(f"   Overall default rate in actuals:     {df['actual'].mean():.1%}")
