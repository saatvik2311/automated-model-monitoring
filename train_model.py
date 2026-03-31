"""
train_model.py — Trains a credit-risk classification model.

Implements Logistic Regression from scratch (pure numpy) so it runs with
zero dependencies beyond pandas and numpy. In production, swap the
LogisticRegressionScratch class for sklearn's RandomForestClassifier.

Steps:
  1. Load + clean  data/credit_risk_dataset.csv
  2. Encode categoricals, standardise numerics
  3. Train Logistic Regression (mini-batch SGD, L2 regularisation,
     class-weighted loss to handle 22% default imbalance)
  4. Find optimal decision threshold on validation set (max F1)
  5. Evaluate on held-out test set — prints full classification report
  6. Save model as  data/model.pkl
  7. Save feature list as  data/feature_names.txt

Run after download_data.py:
  python train_model.py
"""

import numpy as np
import pandas as pd
import pickle, os

from features import build_feature_matrix, get_feature_names, LogisticRegressionScratch

DATA_PATH  = "data/credit_risk_dataset.csv"
MODEL_PATH = "data/model.pkl"
FEAT_PATH  = "data/feature_names.txt"


# LogisticRegressionScratch is defined in features.py and imported above.
# It lives there so generate_data.py and monitor.py can also unpickle it.


# ═══════════════════════════════════════════════════════════════════════════════
#  Metrics helpers (pure numpy)
# ═══════════════════════════════════════════════════════════════════════════════
def classification_metrics(y_true, y_pred, y_proba):
    tp = np.sum((y_pred == 1) & (y_true == 1))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))

    acc   = (tp + tn) / len(y_true)
    prec  = tp / (tp + fp) if (tp + fp) else 0
    rec   = tp / (tp + fn) if (tp + fn) else 0
    f1    = 2 * prec * rec / (prec + rec) if (prec + rec) else 0

    # ROC-AUC (trapezoidal)
    thresholds     = np.sort(np.unique(y_proba))[::-1]
    tprs, fprs     = [0.0], [0.0]
    for t in thresholds:
        yp  = (y_proba >= t).astype(int)
        tp_ = np.sum((yp == 1) & (y_true == 1))
        fp_ = np.sum((yp == 1) & (y_true == 0))
        fn_ = np.sum((yp == 0) & (y_true == 1))
        tn_ = np.sum((yp == 0) & (y_true == 0))
        tprs.append(tp_ / (tp_ + fn_) if (tp_ + fn_) else 0)
        fprs.append(fp_ / (fp_ + tn_) if (fp_ + tn_) else 0)
    tprs.append(1.0); fprs.append(1.0)
    auc = float(np.trapz(tprs, fprs))

    return dict(accuracy=acc, precision=prec, recall=rec, f1=f1, roc_auc=auc,
                tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn))


def find_best_threshold(y_true, y_proba):
    """Find threshold that maximises F1 on the given set."""
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.2, 0.8, 0.01):
        yp  = (y_proba >= t).astype(int)
        tp  = np.sum((yp == 1) & (y_true == 1))
        fp  = np.sum((yp == 1) & (y_true == 0))
        fn  = np.sum((yp == 0) & (y_true == 1))
        prec = tp / (tp + fp) if (tp + fp) else 0
        rec  = tp / (tp + fn) if (tp + fn) else 0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return round(best_t, 2), round(best_f1, 4)


# ═══════════════════════════════════════════════════════════════════════════════
#  Main training script
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    # ── 1. Load ────────────────────────────────────────────────────────────────
    print("📂 Loading data...")
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["loan_int_rate", "person_emp_length"])
    df = df[df["person_age"] < 100].copy()
    print(f"   Shape after cleaning: {df.shape}")
    print(f"   Default rate: {df['loan_status'].mean():.1%}")

    # ── 2. Feature engineering ─────────────────────────────────────────────────
    X = build_feature_matrix(df)
    feat_names = get_feature_names()
    y = df["loan_status"].values.astype(int)
    print(f"   Feature matrix: {X.shape}  ({len(feat_names)} features after engineering)")

    # ── 3. Train / val / test split (60 / 20 / 20) ────────────────────────────
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(X))
    n   = len(X)
    t1, t2 = int(0.6 * n), int(0.8 * n)

    X_train, y_train = X[idx[:t1]],  y[idx[:t1]]
    X_val,   y_val   = X[idx[t1:t2]], y[idx[t1:t2]]
    X_test,  y_test  = X[idx[t2:]],  y[idx[t2:]]

    print(f"\n   Train: {len(X_train):,}  |  Val: {len(X_val):,}  |  Test: {len(X_test):,}")

    # ── 4. Train ───────────────────────────────────────────────────────────────
    print("\n🏋️  Training Logistic Regression (mini-batch SGD, class-weighted)...")
    model = LogisticRegressionScratch(
        lr=0.1, n_epochs=400, l2=0.005, batch_size=256, verbose=True
    )
    model.fit(X_train, y_train, class_weight="balanced")

    # ── 5. Tune threshold on validation set ────────────────────────────────────
    val_proba = model.predict_proba(X_val)[:, 1]
    best_t, best_val_f1 = find_best_threshold(y_val, val_proba)
    model.threshold = best_t
    print(f"\n🎯 Optimal threshold (val F1={best_val_f1:.4f}): {best_t}")

    # ── 6. Evaluate on held-out test set ───────────────────────────────────────
    test_pred  = model.predict(X_test)
    test_proba = model.predict_proba(X_test)[:, 1]
    m = classification_metrics(y_test, test_pred, test_proba)

    print("\n" + "═"*55)
    print("  TEST SET RESULTS")
    print("═"*55)
    print(f"  Accuracy   : {m['accuracy']:.4f}  ({m['accuracy']:.2%})")
    print(f"  Precision  : {m['precision']:.4f}  ({m['precision']:.2%})")
    print(f"  Recall     : {m['recall']:.4f}  ({m['recall']:.2%})")
    print(f"  F1-Score   : {m['f1']:.4f}")
    print(f"  ROC-AUC    : {m['roc_auc']:.4f}")
    print("─"*55)
    print(f"  TP={m['tp']}  TN={m['tn']}  FP={m['fp']}  FN={m['fn']}")
    print(f"\n  Confusion matrix:")
    print(f"                 Predicted")
    print(f"                 No Default   Default")
    print(f"  Actual  No Def   {m['tn']:>6}     {m['fp']:>6}")
    print(f"          Default  {m['fn']:>6}     {m['tp']:>6}")
    print("═"*55)

    # ── 7. Save ────────────────────────────────────────────────────────────────
    os.makedirs("data", exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(FEAT_PATH, "w") as f:
        f.write("\n".join(feat_names))

    print(f"\n✅ Model saved   → {MODEL_PATH}")
    print(f"✅ Features saved → {FEAT_PATH}  ({len(feat_names)} features)")
    print(f"\n   Model type  : LogisticRegression (pure numpy, no sklearn)")
    print(f"   Threshold   : {model.threshold}")
    print(f"   Parameters  : {len(model.weights)} weights + 1 bias")


if __name__ == "__main__":
    main()
