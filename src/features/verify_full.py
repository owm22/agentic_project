"""One-time full-data verification of the feature pipeline (not modeling).

Fits on 80% of train only, transforms the 20% holdout and the full test set, and checks shapes,
NaN/inf, column parity, determinism, and that flag counts match the EDA report.
Output: reports/features/verify_full.txt
Run: source .venv/bin/activate && python -m src.features.verify_full
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.features.pipeline import ALL_GROUPS, DEFAULT_GROUPS, SEED, build_pipeline

lines: list[str] = []


def log(s=""):
    print(s)
    lines.append(s)


def main():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    y = (train["attrition"] == "Yes").astype(int).to_numpy()
    log(f"train {train.shape}, test {test.shape}; dtypes of gender/bool: "
        f"{train['gender'].dtype}/{train['uses_ai_tools_at_work'].dtype}")
    tr, va = train_test_split(np.arange(len(train)), test_size=0.2, stratify=y, random_state=SEED)

    for fam in ("tree", "linear"):
        for groups in (DEFAULT_GROUPS, ALL_GROUPS):
            t = time.time()
            pipe = build_pipeline(fam, groups)
            Xtr = pipe.fit_transform(train.iloc[tr], y[tr])      # fit on train part only
            Xva = pipe.transform(train.iloc[va])
            Xte = pipe.transform(test)                           # test never used in fit
            ok_cols = list(Xtr.columns) == list(Xva.columns) == list(Xte.columns)
            bad = int(np.isnan(Xtr.to_numpy(float)).sum() + np.isnan(Xva.to_numpy(float)).sum()
                      + np.isnan(Xte.to_numpy(float)).sum() + np.isinf(Xte.to_numpy(float)).sum())
            Xva2 = build_pipeline(fam, groups).fit(train.iloc[tr], y[tr]).transform(train.iloc[va])
            same = bool(np.allclose(Xva.to_numpy(float), Xva2.to_numpy(float)))
            log(f"[{fam:6s} groups={'+'.join(groups):<28}] shapes {Xtr.shape} {Xva.shape} {Xte.shape} "
                f"cols_match={ok_cols} nan_or_inf={bad} deterministic={same} ({time.time() - t:.0f}s)")

    # flag counts vs EDA (02_quality_checks.txt)
    f = build_pipeline("tree", DEFAULT_GROUPS).named_steps["build"].fit(train).transform(train)
    log("\nConsistency flag counts on full train (EDA: 2065 / 876 / 3342 / 17):")
    for c in ["flag_tenure_gt_career", "flag_promo_gt_tenure", "flag_prior_no_pretenure",
              "flag_career_start_too_young"]:
        log(f"  {c:<30} {int(f[c].sum())}")
    log(f"  rows with >=1 flag: {int((f['n_consistency_flags'] > 0).sum())}")
    log("  attrition rate flagged vs not: "
        f"{y[(f['n_consistency_flags'] > 0).to_numpy()].mean():.4f} vs "
        f"{y[(f['n_consistency_flags'] == 0).to_numpy()].mean():.4f}")

    # one smoke fit per family on the holdout: proves the matrices are usable, NOT a model result
    log("\nSmoke fits on the 20% holdout (pipeline check only, not tuned, not a reported score):")
    for fam, mk in (("tree", lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08,
                                                                     max_leaf_nodes=15, random_state=SEED)),
                    ("linear", lambda: LogisticRegression(C=0.5, max_iter=500))):
        pipe = build_pipeline(fam)
        Xtr = pipe.fit_transform(train.iloc[tr], y[tr])
        m = mk().fit(Xtr, y[tr])
        auc = roc_auc_score(y[va], m.predict_proba(pipe.transform(train.iloc[va]))[:, 1])
        log(f"  {fam:6s} holdout AUC {auc:.4f}")

    os.makedirs("reports/features", exist_ok=True)
    open("reports/features/verify_full.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
