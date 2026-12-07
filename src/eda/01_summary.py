"""Dataset summary, dtypes, memory, duplicates, ID uniqueness, target, missingness.
Full-data where cheap. Writes reports/eda/01_summary.txt and CSV artifacts.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss

import common as C

os.makedirs(C.OUT_DIR, exist_ok=True)
lines: list[str] = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


train = C.load_train()
test = C.load_test()

p("=== SHAPES ===")
p("train", train.shape, "test", test.shape)
p("train memory (MB)", round(train.memory_usage(deep=True).sum() / 1e6, 1))
p("test  memory (MB)", round(test.memory_usage(deep=True).sum() / 1e6, 1))

p("\n=== DTYPES (train) ===")
p(train.dtypes.to_string())

cols_shared = [c for c in test.columns]
p("\ntest has target?", C.TARGET in test.columns)
p("columns only in train:", sorted(set(train.columns) - set(test.columns)))

# ID uniqueness & relationship
p("\n=== ID ===")
p("train id unique:", train[C.ID_COL].is_unique, "n=", train[C.ID_COL].nunique())
p("test  id unique:", test[C.ID_COL].is_unique, "n=", test[C.ID_COL].nunique())
p("train id min/max:", train[C.ID_COL].min(), train[C.ID_COL].max())
p("test  id min/max:", test[C.ID_COL].min(), test[C.ID_COL].max())
p("id overlap train/test:", len(set(train[C.ID_COL]) & set(test[C.ID_COL])))
p("train id contiguous 0..n-1:", (train[C.ID_COL].values == np.arange(len(train))).all())
p("test id contiguous after train:",
  (test[C.ID_COL].values == np.arange(len(train), len(train) + len(test))).all())

# id vs target: correlation and binned rate
idcorr = np.corrcoef(train[C.ID_COL].values, train[C.TARGET].values)[0, 1]
p("corr(id, target):", round(float(idcorr), 5))
train["_idbin"] = pd.qcut(train[C.ID_COL], 10, labels=False)
rate_by_idbin = train.groupby("_idbin")[C.TARGET].mean()
p("attrition rate by id decile:")
p(rate_by_idbin.round(4).to_string())
train.drop(columns="_idbin", inplace=True)

# Duplicates
p("\n=== DUPLICATES ===")
feat = C.feature_columns(train)
dup_full = train.duplicated(subset=feat + [C.TARGET]).sum()
dup_feat = train.duplicated(subset=feat).sum()
p("exact dup rows incl. target:", int(dup_full))
p("dup rows on features only:", int(dup_feat))

# Conflicting-label duplicates (label noise): same features, >1 distinct target
grp = train.groupby(feat)[C.TARGET]
nun = grp.nunique()
conflict_groups = (nun > 1).sum()
# rows involved in conflicting groups
dupe_feat_mask = train.duplicated(subset=feat, keep=False)
if dupe_feat_mask.any():
    sub = train.loc[dupe_feat_mask, feat + [C.TARGET]]
    g = sub.groupby(feat)[C.TARGET]
    conflict_rows = g.transform("nunique") > 1
    n_conflict_rows = int(conflict_rows.sum())
    # label-noise lower bound: within conflicting groups, minority fraction
    minority = sub.loc[conflict_rows.values].groupby(feat)[C.TARGET].agg(
        lambda s: min(s.mean(), 1 - s.mean()) * len(s))
    noise_rows = float(minority.sum())
else:
    n_conflict_rows = 0
    noise_rows = 0.0
p("feature-groups with conflicting labels:", int(conflict_groups))
p("rows in conflicting-label groups:", n_conflict_rows)
p("est. minimum mislabeled rows (minority in conflicts):", round(noise_rows, 1))
p("=> label-noise lower bound (% of train):", round(100 * noise_rows / len(train), 3))

# Target
p("\n=== TARGET ===")
vc = train[C.TARGET].value_counts()
rate = train[C.TARGET].mean()
p("counts:", vc.to_dict())
p("attrition rate (P(y=1)):", round(float(rate), 5))
p("class balance: minority=1 fraction", round(float(rate), 5))
# Trivial baselines on ROC AUC and logloss
const = np.full(len(train), rate)
p("constant predictor ROC AUC:", round(roc_auc_score(train[C.TARGET], const), 5), "(by definition 0.5)")
p("constant predictor logloss:", round(log_loss(train[C.TARGET], const), 5))
p("sample_submission constant value corresponds to rate? check 0.17792 vs", round(float(rate), 5))

# Missingness full data
p("\n=== MISSINGNESS ===")
mtr = train.isna().mean().sort_values(ascending=False)
mte = test.isna().mean().reindex([c for c in train.columns if c in test.columns]).sort_values(ascending=False)
miss_tr = mtr[mtr > 0]
p("columns with missing (train):", len(miss_tr))
if len(miss_tr):
    p(miss_tr.round(5).to_string())
else:
    p("no missing values in train")
miss_te = mte[mte > 0]
p("columns with missing (test):", len(miss_te) if miss_te is not None else 0)
if miss_te is not None and len(miss_te):
    p(miss_te.round(5).to_string())

# Missingness vs target (if any)
if len(miss_tr):
    p("\nmissingness vs target (attrition rate where missing vs present):")
    for c in miss_tr.index:
        m = train[c].isna()
        r_miss = train.loc[m, C.TARGET].mean()
        r_pres = train.loc[~m, C.TARGET].mean()
        p(f"  {c}: missing_rate_tr={mtr[c]:.4f} attr|miss={r_miss:.4f} attr|present={r_pres:.4f} diff={r_miss-r_pres:+.4f}")

# save missingness table
pd.DataFrame({"train_missing_rate": mtr}).join(
    pd.DataFrame({"test_missing_rate": mte})
).to_csv(os.path.join(C.OUT_DIR, "missingness.csv"))

with open(os.path.join(C.OUT_DIR, "01_summary.txt"), "w") as f:
    f.write("\n".join(lines))
print("\nwrote reports/eda/01_summary.txt and missingness.csv")
