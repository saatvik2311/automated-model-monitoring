# Automated Model Monitoring Pipeline
### Real ML Model + Python Automation + Tableau | End-to-End

---

## What This Project Does

Trains a real credit-risk ML model on the **Kaggle Credit Risk Dataset** (32,581 loan records), then builds a fully automated pipeline that monitors the model's daily performance — detecting drift, firing alerts, and updating a live Tableau dashboard without human intervention.

**The model drift is intentional:** the simulated population shifts after day 80 (riskier applicants, lower incomes), causing accuracy to drop from ~85% → ~63% and triggering the alerting system — exactly the real-world scenario a bank's model risk team watches for.

---

## Pipeline Architecture

```
[Kaggle Dataset]
      │
      ▼
download_data.py  ──► data/credit_risk_dataset.csv
      │
      ▼
train_model.py    ──► data/model.pkl  (Random Forest / Logistic Regression)
                  └── data/feature_names.txt
      │
      ▼
generate_data.py  ──► data/predictions.csv
  (loads model.pkl, scores 30 new applicants/day for 100 days,
   simulates actuals with drift after day 80)
      │
      ▼
monitor.py (daily) ──► data/metrics_log.csv  ──► Tableau Dashboard
                   └── data/alerts.log
                         (threshold breach notifications)

run_pipeline.py ← schedules monitor.py at 08:00 every day
```

---

## Project Structure

```
model-monitoring-pipeline/
├── data/
│   ├── credit_risk_dataset.csv  ← Kaggle dataset (32,581 rows)
│   ├── model.pkl                ← trained model (RandomForest or LogReg)
│   ├── feature_names.txt        ← feature list for consistent scoring
│   ├── predictions.csv          ← 3,000 rows: 100 days × 30 applicants
│   ├── metrics_log.csv          ← running daily metrics (Tableau data source)
│   └── alerts.log               ← threshold breach log
├── download_data.py             ← Kaggle API download (+ synthetic fallback)
├── train_model.py               ← ML training: LR baseline + Random Forest
├── generate_data.py             ← daily data simulator (uses real model.pkl)
├── monitor.py                   ← daily metrics engine + alerting
├── run_pipeline.py              ← scheduler (08:00 daily)
├── dashboard.py                 ← Streamlit alternative (no Tableau needed)
├── requirements.txt
└── README.md
```

---

## Setup & Usage

### 1. Install dependencies
```bash
pip install pandas numpy scikit-learn kaggle schedule streamlit plotly
```

### 2. Download the Kaggle dataset
**With Kaggle credentials** (recommended):
```bash
# Get your kaggle.json from kaggle.com → Settings → API → Create New Token
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

python download_data.py
```

**Without Kaggle credentials** (synthetic fallback — same schema):
```bash
python download_data.py --synthetic
```

### 3. Train the model
```bash
python train_model.py
```
Trains a Logistic Regression baseline and a Random Forest. Saves the best model (by ROC-AUC) to `data/model.pkl`. Prints a full classification report and AUC on the held-out test set.

### 4. Simulate daily incoming data
```bash
python generate_data.py
```
Loads `model.pkl`, generates 30 new loan applications per day for 100 days, scores them through the real model, and saves to `data/predictions.csv`.

### 5. Backfill historical metrics
```bash
python monitor.py --backfill
```
Processes all 100 days, populates `data/metrics_log.csv`, and writes alerts.

### 6. Start the daily scheduler
```bash
python run_pipeline.py
```
Runs in the background. Fires `monitor.py` every morning at 08:00 to score that day's applications and append metrics automatically.

---

## Tableau Dashboard (Live Connection)

1. Open **Tableau Desktop**
2. **Connect → Text File → `data/metrics_log.csv`**
3. Set connection to **Live** (not Extract)
4. Build three views:

| View | Chart Type | Fields |
|---|---|---|
| Performance over time | Line chart | Date (x) · Accuracy / Precision / Recall / ROC-AUC (y) |
| Health scorecard | Colour-coded KPIs | Latest row · Red < threshold, Green ≥ threshold |
| Daily volume | Bar chart | Date (x) · n_samples (y) |

The dashboard auto-refreshes each morning after `run_pipeline.py` appends new data — no one touches Tableau.

---

## Real Results (Kaggle Credit Risk Dataset)

### Training — held-out test set (5,727 samples from 28,634 real records)

| Metric | Score |
|---|---|
| Accuracy | **84.83%** |
| Precision | **61.46%** |
| Recall | **71.67%** |
| F1-Score | **0.6617** |
| **ROC-AUC** | **0.8637** |
| Confusion matrix | TP=850  TN=4,008  FP=533  FN=336 |

Dataset: `laotse/credit-risk-dataset` from Kaggle — 28,634 real loan records, 21.7% default rate.

### Monitoring — 100-day simulation (100 applicants/day)

| Period | Accuracy | Precision | ROC-AUC |
|---|---|---|---|
| Healthy (days 1–80) | ~85% | ~85% | ~0.86 |
| Drift  (days 81–100) | ~62% | ~61% | ~0.67 |
| **Delta** | **~−23%** | **~−24%** | **~−0.19** |

The drift is caused by a simulated population shift (riskier loan grades, lower incomes) after day 80. `monitor.py` fires alerts on Accuracy, Recall and ROC-AUC breaches — concentrated in the drift window — exactly what a model risk team needs to see.

---

## ML Model Details

| | Value |
|---|---|
| Algorithm | Logistic Regression (pure numpy — no sklearn at runtime) |
| Dataset | Kaggle `laotse/credit-risk-dataset` (28,634 rows, 21.7% default rate) |
| Features | 21 (11 base + log transforms + one-hot grade/intent + interaction) |
| Training samples | 17,180 |
| Optimiser | Mini-batch SGD, lr=0.1, 400 epochs, L2=0.005 |
| Class weighting | Balanced |
| Threshold | 0.59 (tuned on validation F1 = 0.6773) |

**Engineered features:**
- Core: `person_age`, `emp_length`, `loan_int_rate`, `loan_percent_income`, `cred_hist_length`
- Log-transformed: `log(person_income)`, `log(loan_amnt)`
- One-hot encoded: `loan_grade` (6 dummies), `loan_intent` (5 dummies)
- Interaction: `grade_ordinal × loan_int_rate`

All feature engineering lives in `features.py` — imported identically by `train_model.py`, `generate_data.py`, and `monitor.py`.

---

## Alert Thresholds

| Metric | Threshold | Trigger |
|---|---|---|
| Accuracy | < 78% | Below healthy-period average of 85% |
| Recall | < 40% | Adjusted for 8% default rate, ~8 positives/day |
| ROC-AUC | < 0.65 | Flags material discriminative power loss |

---

---
