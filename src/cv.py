"""Fixed CV scheme and shared helpers. Do not change folds without logging in handoffs/revision_log.md."""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

SEED = 42
N_SPLITS = 5
TARGET = "attrition"
DATA = "data"
REPORTS = "reports/models"


def load_train() -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(f"{DATA}/train.csv")
    y = df[TARGET].map({"Yes": 1, "No": 0}).to_numpy()
    if np.isnan(y.astype(float)).any():
        raise ValueError("unmapped target values")
    return df.drop(columns=[TARGET]), y.astype(int)


def load_test() -> pd.DataFrame:
    return pd.read_csv(f"{DATA}/test.csv")


def get_folds(y, n_splits: int = N_SPLITS, seed: int = SEED):
    """The official folds: StratifiedKFold(5, shuffle=True, random_state=42)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def stratified_sample(X, y, n: int, seed: int = SEED):
    """Stratified row subsample; returns reset-index frame and labels."""
    if n >= len(y):
        return X.reset_index(drop=True), y
    idx, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=seed)
    idx = np.sort(idx)
    return X.iloc[idx].reset_index(drop=True), y[idx]


def auc(y, p) -> float:
    return float(roc_auc_score(y, p))


def run_cv(make_model, X, y, folds, X_test=None):
    """Fit a fresh model per fold on the training part only (the model is a Pipeline that calls
    fit_transform on the train part and transform on held-out/test).
    Returns dict: oof, fold_aucs, pooled_auc, test_pred (mean over fold models), seconds."""
    t0 = time.time()
    oof = np.zeros(len(y))
    test_pred = np.zeros(len(X_test)) if X_test is not None else None
    fold_aucs = []
    for tr, va in folds:
        m = make_model()
        m.fit(X.iloc[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        fold_aucs.append(auc(y[va], oof[va]))
        if X_test is not None:
            test_pred += m.predict_proba(X_test)[:, 1] / len(folds)
    covered = np.zeros(len(y), bool)
    for _, va in folds:
        covered[va] = True
    return dict(oof=oof, fold_aucs=fold_aucs, pooled_auc=auc(y[covered], oof[covered]),
                mean=float(np.mean(fold_aucs)), std=float(np.std(fold_aucs, ddof=1)) if len(fold_aucs) > 1 else 0.0,
                test_pred=test_pred, seconds=time.time() - t0)
