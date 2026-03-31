"""
features.py — Shared feature engineering + model class.

Imported by train_model.py, generate_data.py, and monitor.py so:
  - all stages use identical feature construction
  - LogisticRegressionScratch can be unpickled by any script
"""

import numpy as np
import time


# ═══════════════════════════════════════════════════════════════════════════════
#  Logistic Regression — pure numpy, sklearn-compatible interface
# ═══════════════════════════════════════════════════════════════════════════════
class LogisticRegressionScratch:
    """
    Binary logistic regression via mini-batch SGD with L2 regularisation.
    Supports class-weighted cross-entropy for imbalanced targets.
    API matches sklearn: .fit(), .predict(), .predict_proba()
    """
    def __init__(self, lr=0.05, n_epochs=200, l2=0.01,
                 batch_size=512, threshold=0.5, verbose=True):
        self.lr, self.n_epochs, self.l2 = lr, n_epochs, l2
        self.batch_size, self.threshold, self.verbose = batch_size, threshold, verbose
        self.weights = self.bias = self.mean_ = self.scale_ = None

    @staticmethod
    def _sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    def _standardise(self, X, fit=False):
        if fit:
            self.mean_  = X.mean(axis=0)
            self.scale_ = X.std(axis=0) + 1e-8
        return (X - self.mean_) / self.scale_

    def fit(self, X, y, class_weight=None):
        X = self._standardise(X, fit=True)
        n, d = X.shape
        rng  = np.random.default_rng(42)
        self.weights = np.zeros(d)
        self.bias    = 0.0
        w = (np.where(y == 1, n / (2 * np.sum(y == 1)),
                               n / (2 * np.sum(y == 0)))
             if class_weight == "balanced" else np.ones(n))
        t0 = time.time()
        for epoch in range(self.n_epochs):
            for bi in [idx := rng.permutation(n),
                       *[idx[s:s+self.batch_size]
                         for s in range(0, n, self.batch_size)]][1:]:
                Xb, yb, wb = X[bi], y[bi], w[bi]
                err = (self._sigmoid(Xb @ self.weights + self.bias) - yb) * wb
                self.weights -= self.lr * ((Xb.T @ err) / len(bi) + self.l2 * self.weights)
                self.bias    -= self.lr * err.mean()
            if self.verbose and (epoch + 1) % 50 == 0:
                pred = self._sigmoid(X @ self.weights + self.bias)
                loss = -np.mean(w*(y*np.log(pred+1e-8)+(1-y)*np.log(1-pred+1e-8)))
                print(f"  epoch {epoch+1:>3}/{self.n_epochs}  "
                      f"loss={loss:.4f}  ({time.time()-t0:.1f}s)")
        return self

    def predict_proba(self, X):
        prob = self._sigmoid(self._standardise(X) @ self.weights + self.bias)
        return np.column_stack([1 - prob, prob])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)

# ── Encoding maps ─────────────────────────────────────────────────────────────
HOME_MAP    = {"MORTGAGE": 0, "OTHER": 1, "OWN": 2, "RENT": 3}
INTENT_MAP  = {"DEBTCONSOLIDATION": 0, "EDUCATION": 1, "HOMEIMPROVEMENT": 2,
               "MEDICAL": 3, "PERSONAL": 4, "VENTURE": 5}
GRADE_MAP   = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5, "G": 6}
DEFAULT_MAP = {"N": 0, "Y": 1}

GRADE_LEVELS  = ["A", "B", "C", "D", "E", "F", "G"]
INTENT_LEVELS = ["DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT",
                 "MEDICAL", "PERSONAL", "VENTURE"]

BASE_FEATURES = [
    "person_age", "person_income", "person_home_ownership",
    "person_emp_length", "loan_intent", "loan_grade",
    "loan_amnt", "loan_int_rate", "loan_percent_income",
    "cb_person_default_on_file", "cb_person_cred_hist_length"
]


def build_feature_matrix(df_raw):
    """
    Transforms a DataFrame (with raw string categoricals) into a numpy
    feature matrix for model training/inference.

    Engineered features (21 total):
      - 7 core numerics (age, home_ownership_enc, emp_length, int_rate,
                         pct_income, default_on_file_enc, cred_hist)
      - log(income), log(loan_amnt)                    [2]
      - One-hot: loan_grade (6 dummies, drop G)        [6]
      - One-hot: loan_intent (5 dummies, drop VENTURE) [5]
      - grade_ordinal × loan_int_rate interaction      [1]
    """
    import pandas as pd
    df = df_raw.copy()

    # Ordinal encode two categoricals kept as numeric
    home_enc    = df["person_home_ownership"].map(HOME_MAP).fillna(0).values.astype(float)
    default_enc = df["cb_person_default_on_file"].map(DEFAULT_MAP).fillna(0).values.astype(float)
    grade_ord   = df["loan_grade"].map(GRADE_MAP).fillna(0).values.astype(float)

    # Log-transform skewed numerics
    log_income    = np.log1p(df["person_income"].values.astype(float))
    log_loan_amnt = np.log1p(df["loan_amnt"].values.astype(float))

    # One-hot: loan_grade (drop G = last level)
    grade_ohe = np.array(
        [[1.0 if str(g) == lvl else 0.0 for lvl in GRADE_LEVELS[:-1]]
         for g in df["loan_grade"]],
        dtype=float
    )

    # One-hot: loan_intent (drop VENTURE = last level)
    intent_ohe = np.array(
        [[1.0 if str(i) == lvl else 0.0 for lvl in INTENT_LEVELS[:-1]]
         for i in df["loan_intent"]],
        dtype=float
    )

    # Interaction feature
    grade_rate = (grade_ord * df["loan_int_rate"].values.astype(float)).reshape(-1, 1)

    # Core numeric block
    numeric = np.column_stack([
        df["person_age"].values.astype(float),
        home_enc,
        df["person_emp_length"].values.astype(float),
        df["loan_int_rate"].values.astype(float),
        df["loan_percent_income"].values.astype(float),
        default_enc,
        df["cb_person_cred_hist_length"].values.astype(float),
    ])

    X = np.hstack([
        numeric,
        log_income.reshape(-1, 1),
        log_loan_amnt.reshape(-1, 1),
        grade_ohe,
        intent_ohe,
        grade_rate
    ])
    return X.astype(float)


def get_feature_names():
    return (
        ["person_age", "home_ownership_enc", "person_emp_length",
         "loan_int_rate", "loan_percent_income",
         "default_on_file_enc", "cb_person_cred_hist_length",
         "log_income", "log_loan_amnt"]
        + [f"grade_{g}" for g in GRADE_LEVELS[:-1]]
        + [f"intent_{i[:6]}" for i in INTENT_LEVELS[:-1]]
        + ["grade_x_rate"]
    )
