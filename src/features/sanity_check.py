"""Quick feature-idea sanity checks on a stratified sample (NOT the official CV / not modeling).

Pipeline is refit inside every fold. Folds here are local to this script (src/cv.py does not
exist yet and is owned by the Modeler). Output: reports/features/sanity_check.txt
Run: source .venv/bin/activate && python -m src.features.sanity_check
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.features.pipeline import ALL_GROUPS, GROUPS, SEED, build_pipeline

N = 40_000
OUT = "reports/features/sanity_check.txt"
lines: list[str] = []


def log(s=""):
    print(s)
    lines.append(s)


def load():
    d = pd.read_csv("data/train.csv")
    d["y"] = (d["attrition"] == "Yes").astype(int)
    s, _ = train_test_split(d, train_size=N, stratify=d["y"], random_state=SEED)
    return s.reset_index(drop=True)


def cv_auc(df, y, family, groups, model_fn, drop=(), n_splits=5):
    aucs = []
    for tr, va in StratifiedKFold(n_splits, shuffle=True, random_state=SEED).split(df, y):
        pipe = build_pipeline(family, groups)
        Xtr = pipe.fit_transform(df.iloc[tr], y[tr]).drop(columns=list(drop))
        Xva = pipe.transform(df.iloc[va]).drop(columns=list(drop))
        m = model_fn().fit(Xtr, y[tr])
        aucs.append(roc_auc_score(y[va], m.predict_proba(Xva)[:, 1]))
    return np.array(aucs)


def hgb():
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15,
                                          random_state=SEED)


def lr():
    return LogisticRegression(C=0.5, max_iter=500)


def report(name, a, base=None):
    s = f"{name:<38} AUC {a.mean():.4f} (fold sd {a.std():.4f})"
    if base is not None:
        d = a - base
        s += f"   paired diff vs base {d.mean():+.4f} (sd {d.std():.4f})"
    log(s)


def main():
    t0 = time.time()
    df = load()
    y = df["y"].to_numpy()
    df = df.drop(columns=["y"])
    log(f"Sample: {len(df)} rows, attrition rate {y.mean():.4f}, 5-fold stratified, seed {SEED}")
    log("Model: HistGradientBoosting(150 iters, lr .08, 15 leaves); pipeline refit per fold.\n")

    log("== Tree family: group ablation ==")
    base = cv_auc(df, y, "tree", (), hgb)
    report("base (raw cols, no derived groups)", base)
    for g in GROUPS:
        report(f"base + {g}", cv_auc(df, y, "tree", (g,), hgb), base)
    full = cv_auc(df, y, "tree", ALL_GROUPS, hgb)
    report("base + all groups", full, base)
    report("all groups, drop job_role TE", cv_auc(df, y, "tree", ALL_GROUPS, hgb, drop=["job_role"]), base)
    weak = ["uses_ai_tools_at_work", "gender_Female", "gender_Male", "gender_Other"]
    report("all groups, drop AI-tools + gender", cv_auc(df, y, "tree", ALL_GROUPS, hgb, drop=weak), base)

    log("\n== Linear family (winsorize + scale) ==")
    lb = cv_auc(df, y, "linear", (), lr)
    report("base", lb)
    for g in GROUPS:
        report(f"base + {g}", cv_auc(df, y, "linear", (g,), lr), lb)
    report("base + all groups", cv_auc(df, y, "linear", ALL_GROUPS, lr), lb)

    log("\n== Leakage control: shuffled labels (expect AUC ~ 0.50) ==")
    ys = np.random.default_rng(SEED).permutation(y)
    report("tree, all groups, permuted y", cv_auc(df, ys, "tree", ALL_GROUPS, hgb))
    report("linear, all groups, permuted y", cv_auc(df, ys, "linear", ALL_GROUPS, lr))

    log("\n== Target-encoding check: job_role ==")
    tr, va = next(StratifiedKFold(5, shuffle=True, random_state=SEED).split(df, y))
    pipe = build_pipeline("tree")
    Xtr = pipe.fit_transform(df.iloc[tr], y[tr])
    Xva = pipe.transform(df.iloc[va])
    naive = df.iloc[tr].assign(y=y[tr]).groupby("job_role")["y"].mean()
    naive_tr = df.iloc[tr]["job_role"].map(naive)
    log(f"train-fold AUC of job_role TE (cross-fitted, as used): {roc_auc_score(y[tr], Xtr['job_role']):.4f}")
    log(f"train-fold AUC of naive in-sample role mean (leaky):  {roc_auc_score(y[tr], naive_tr):.4f}")
    log(f"held-out AUC of job_role TE:                          {roc_auc_score(y[va], Xva['job_role']):.4f}")
    log(f"\nElapsed {time.time() - t0:.0f}s")
    import os
    os.makedirs("reports/features", exist_ok=True)
    open(OUT, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
