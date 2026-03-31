"""
monitor.py — Daily model monitoring engine.

Each run:
  1. Loads the trained model (data/model.pkl)
  2. Reads today's incoming loan applications from data/predictions.csv
  3. Re-scores them through the model to get predicted labels
  4. Compares predictions against actual outcomes (known after a lag)
  5. Computes accuracy, precision, recall, and ROC-AUC for the day
  6. Appends one row to data/metrics_log.csv  ← Tableau reads this live
  7. Writes threshold-breach alerts to data/alerts.log

Run modes:
  python monitor.py             → process today's date only
  python monitor.py --backfill  → process all dates in predictions.csv
"""

import pandas as pd
import numpy as np
import pickle
import os
import sys
from datetime import date as dt_date
from features import build_feature_matrix

THRESHOLD_ACCURACY  = 0.78   # healthy avg ~84%, flag if drops below 78%
THRESHOLD_RECALL    = 0.40   # conservative: 8% default rate, ~8 positives/day
THRESHOLD_AUC       = 0.65   # healthy avg ~0.72, flag material drop

MODEL_PATH = "data/model.pkl"
PRED_PATH  = "data/predictions.csv"
LOG_PATH   = "data/metrics_log.csv"
ALERT_PATH = "data/alerts.log"

def compute_metrics(y_true, y_pred, y_proba=None):
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    n   = tp + tn + fp + fn
    acc = (tp + tn) / n if n > 0 else 0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0

    # ROC-AUC via manual trapezoidal rule (no sklearn needed at runtime)
    auc = None
    if y_proba is not None and len(np.unique(y_true)) == 2:
        thresholds = np.sort(np.unique(y_proba))[::-1]
        tprs, fprs = [0], [0]
        for t in thresholds:
            yp = (y_proba >= t).astype(int)
            tp_t = np.sum((yp == 1) & (y_true == 1))
            fp_t = np.sum((yp == 1) & (y_true == 0))
            fn_t = np.sum((yp == 0) & (y_true == 1))
            tn_t = np.sum((yp == 0) & (y_true == 0))
            tprs.append(tp_t / (tp_t + fn_t) if (tp_t + fn_t) > 0 else 0)
            fprs.append(fp_t / (fp_t + tn_t) if (fp_t + tn_t) > 0 else 0)
        tprs.append(1); fprs.append(1)
        auc = float(np.trapezoid(tprs, fprs))

    return round(acc, 4), round(prec, 4), round(rec, 4), \
           round(auc, 4) if auc is not None else None

def run_monitoring(backfill=False):
    os.makedirs("data", exist_ok=True)

    # Load model
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    # Load predictions log
    df = pd.read_csv(PRED_PATH)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

    # Load or init metrics log
    if os.path.exists(LOG_PATH):
        log = pd.read_csv(LOG_PATH)
    else:
        log = pd.DataFrame(columns=["date","accuracy","precision",
                                     "recall","roc_auc","n_samples"])

    already_logged = set(log["date"].tolist())

    dates_to_process = (sorted(df["date"].unique()) if backfill
                        else [str(dt_date.today())])

    if backfill:
        print(f"📦 Backfilling {len(dates_to_process)} dates...")

    new_rows   = []
    alert_msgs = []

    for d in dates_to_process:
        if d in already_logged:
            continue

        today = df[df["date"] == d].copy()
        if len(today) == 0:
            continue

        # Re-score through real model using the same feature pipeline
        X = build_feature_matrix(today)
        y_pred  = model.predict(X)
        y_proba = model.predict_proba(X)[:, 1]
        y_true  = today["actual"].values

        acc, prec, rec, auc = compute_metrics(y_true, y_pred, y_proba)

        row = {
            "date":       d,
            "accuracy":   acc,
            "precision":  prec,
            "recall":     rec,
            "roc_auc":    auc if auc is not None else "",
            "n_samples":  len(today)
        }
        new_rows.append(row)

        # Threshold checks
        if acc < THRESHOLD_ACCURACY:
            alert_msgs.append(
                f"⚠️  ALERT [{d}]: Accuracy = {acc:.2%}  (threshold: {THRESHOLD_ACCURACY:.0%})")
        if rec < THRESHOLD_RECALL:
            alert_msgs.append(
                f"⚠️  ALERT [{d}]: Recall    = {rec:.2%}  (threshold: {THRESHOLD_RECALL:.0%})")
        if auc is not None and auc < THRESHOLD_AUC:
            alert_msgs.append(
                f"⚠️  ALERT [{d}]: ROC-AUC  = {auc:.4f}  (threshold: {THRESHOLD_AUC:.2f})")

    if new_rows:
        new_df = pd.DataFrame(new_rows).astype(
            {"date": str, "accuracy": float, "precision": float,
             "recall": float, "n_samples": int}
        )
        log = pd.concat([log, new_df], ignore_index=True)
        log = log.sort_values("date").reset_index(drop=True)
        log.to_csv(LOG_PATH, index=False)
        print(f"✅ Logged {len(new_rows)} date(s) → {LOG_PATH}")
    else:
        print("ℹ️  No new dates to log.")

    if alert_msgs:
        with open(ALERT_PATH, "a") as f:
            for msg in alert_msgs:
                f.write(msg + "\n")
        print(f"\n🚨 {len(alert_msgs)} alert(s) written → {ALERT_PATH}")
        for msg in alert_msgs[:5]:
            print(msg)
        if len(alert_msgs) > 5:
            print(f"  ... and {len(alert_msgs) - 5} more.")
    else:
        print("✅ All metrics within thresholds.")

    return log

if __name__ == "__main__":
    run_monitoring(backfill="--backfill" in sys.argv)
