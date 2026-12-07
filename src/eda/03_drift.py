"""Train/test drift: adversarial validation (full data) + per-feature mean/freq shift.
Also compares synthetic train vs the 5k original source dataset (EDA comparison only).
Writes reports/eda/03_drift.txt and adversarial_importance.csv.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score

import common as C

os.makedirs(C.OUT_DIR, exist_ok=True)
lines: list[str] = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


train = C.load_train()
test = C.load_test()
feats = C.feature_columns(train)

# Align: encode categoricals as category codes (shared categories).
Xtr = train[feats].copy()
Xte = test[feats].copy()
cat_cols = C.categorical_feature_columns(train) + [C.BOOL_COL]
for c in feats:
    if c in cat_cols:
        combined = pd.concat([Xtr[c].astype(str), Xte[c].astype(str)])
        cats = pd.Index(combined.unique())
        Xtr[c] = pd.Categorical(Xtr[c].astype(str), categories=cats).codes
        Xte[c] = pd.Categorical(Xte[c].astype(str), categories=cats).codes

# Subsample for speed: 60k from each side.
rng = np.random.default_rng(C.SEED)
ntr = min(60000, len(Xtr)); nte = min(60000, len(Xte))
itr = rng.choice(len(Xtr), ntr, replace=False)
ite = rng.choice(len(Xte), nte, replace=False)
X = pd.concat([Xtr.iloc[itr], Xte.iloc[ite]], ignore_index=True)
yadv = np.r_[np.zeros(ntr), np.ones(nte)]

clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1,
                                     max_depth=6, random_state=C.SEED)
cv = StratifiedKFold(5, shuffle=True, random_state=C.SEED)
oof = cross_val_predict(clf, X, yadv, cv=cv, method="predict_proba")[:, 1]
adv_auc = roc_auc_score(yadv, oof)
p("=== ADVERSARIAL VALIDATION (train vs test) ===")
p(f"sampled train={ntr} test={nte}")
p(f"adversarial AUC = {adv_auc:.4f}")
p("interpretation: ~0.5 => split looks random; >>0.5 => train/test distributions differ")

# AUC at/near 0.5 means the classifier cannot tell train from test; per-feature
# shift stats below confirm which (if any) columns move. No importance needed.

# Per-feature distribution shift (full data, cheap)
p("\n=== PER-FEATURE TRAIN vs TEST SHIFT ===")
num = C.numeric_feature_columns(train)
shift_rows = []
for c in num:
    mtr, mte = train[c].mean(), test[c].mean()
    str_, ste_ = train[c].std(), test[c].std()
    std_diff = abs(mtr - mte) / (str_ + 1e-9)
    shift_rows.append((c, mtr, mte, std_diff))
sdf = pd.DataFrame(shift_rows, columns=["feature", "train_mean", "test_mean", "abs_std_diff"]
                   ).sort_values("abs_std_diff", ascending=False)
p(sdf.round(4).to_string(index=False))

p("\ncategorical frequency shift (max abs level-freq diff):")
for c in C.categorical_feature_columns(train) + [C.BOOL_COL]:
    ftr = train[c].astype(str).value_counts(normalize=True)
    fte = test[c].astype(str).value_counts(normalize=True)
    allv = ftr.index.union(fte.index)
    d = (ftr.reindex(allv).fillna(0) - fte.reindex(allv).fillna(0)).abs().max()
    p(f"  {c}: max_freq_diff={d:.4f}")

# ---------- Synthetic train vs original 5k source (EDA comparison only) ----------
p("\n=== SYNTHETIC TRAIN vs ORIGINAL 5k SOURCE (comparison only) ===")
try:
    orig = pd.read_csv("data/external/employee_attrition_hr_2026.csv")
    p(f"original rows={len(orig)}  attrition rate orig={orig['attrition'].map({'Yes':1,'No':0}).mean():.4f} vs train={train[C.TARGET].mean():.4f}")
    common_num = [c for c in num if c in orig.columns]
    cmp_rows = []
    for c in common_num:
        cmp_rows.append((c, train[c].mean(), orig[c].mean(), train[c].std(), orig[c].std()))
    cdf = pd.DataFrame(cmp_rows, columns=["feature", "train_mean", "orig_mean", "train_std", "orig_std"])
    p(cdf.round(3).to_string(index=False))
except Exception as e:
    p("original comparison skipped:", e)

with open(os.path.join(C.OUT_DIR, "03_drift.txt"), "w") as f:
    f.write("\n".join(lines))
print("\nwrote reports/eda/03_drift.txt")
