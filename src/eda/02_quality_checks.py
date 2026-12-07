"""Synthetic-data logical consistency, value ranges, ordinal-vs-nominal evidence,
univariate AUC ranking. Full-data for counts/AUC. Writes TXT + CSV artifacts.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import common as C

os.makedirs(C.OUT_DIR, exist_ok=True)
lines: list[str] = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


train = C.load_train()
y = train[C.TARGET].values
n = len(train)

# ---------- VALUE RANGES ----------
p("=== NUMERIC RANGES (train, full) ===")
num = C.numeric_feature_columns(train)
desc = train[num].describe(percentiles=[.01, .5, .99]).T
p(desc.round(2).to_string())

p("\n=== NEGATIVE / IMPOSSIBLE VALUES ===")
for c in num:
    neg = int((train[c] < 0).sum())
    if neg:
        p(f"  {c}: {neg} negative values")
p("  (none listed above = no negatives)")

# Score columns expected roughly 0..10 (1..10). Check bounds.
score_cols = ["manager_support_score", "burnout_score", "engagement_score",
              "work_life_balance_score", "last_review_score", "perceived_ai_job_risk"]
p("\n=== SCORE COLUMN BOUNDS ===")
for c in score_cols:
    p(f"  {c}: min={train[c].min()} max={train[c].max()}")
p("performance_rating values:", sorted(train["performance_rating"].unique().tolist()))
p("salary_hike_pct range:", train["salary_hike_pct"].min(), train["salary_hike_pct"].max())

# ---------- LOGICAL CONSISTENCY (synthetic) ----------
p("\n=== LOGICAL CONSISTENCY CHECKS ===")
c1 = (train["years_at_company"] > train["total_working_years"]).sum()
p(f"years_at_company > total_working_years: {int(c1)} ({100*c1/n:.3f}%)")
# total_working_years should be <= age - ~16 (min working age); flag > age-14 as impossible
c2 = (train["total_working_years"] > (train["age"] - 14)).sum()
p(f"total_working_years > age-14 (implausible start age): {int(c2)} ({100*c2/n:.3f}%)")
c2b = (train["total_working_years"] > train["age"]).sum()
p(f"total_working_years > age (impossible): {int(c2b)} ({100*c2b/n:.3f}%)")
c3 = (train["years_since_promotion"] > train["years_at_company"]).sum()
p(f"years_since_promotion > years_at_company: {int(c3)} ({100*c3/n:.3f}%)")
# derived gap: career before this company
train["_pre_company_years"] = train["total_working_years"] - train["years_at_company"]
p(f"pre-company years (twy-yac) min={train['_pre_company_years'].min():.1f} "
  f"<0 count={int((train['_pre_company_years']<0).sum())}")
# num_prior_companies vs pre-company years sanity
inc = ((train["num_prior_companies"] > 0) & (train["_pre_company_years"] <= 0)).sum()
p(f"num_prior_companies>0 but no pre-company tenure: {int(inc)} ({100*inc/n:.3f}%)")
zero_prior = ((train["num_prior_companies"] == 0) & (train["_pre_company_years"] > 1)).sum()
p(f"num_prior_companies==0 but >1yr pre-company tenure: {int(zero_prior)} ({100*zero_prior/n:.3f}%)")

# ---------- ORDINAL-LOOKING COLUMNS: evidence for treatment ----------
p("\n=== ORDINAL-LOOKING COLUMNS: monotonicity of attrition rate ===")
for c in C.ORDINAL_LOOKING + [C.BOOL_COL]:
    rate = train.groupby(c)[C.TARGET].mean()
    cnt = train.groupby(c).size()
    p(f"\n{c}: levels={rate.index.tolist()}")
    p("  attrition rate: " + ", ".join(f"{k}={v:.4f}(n={cnt[k]})" for k, v in rate.items()))
    # Spearman between level and rate (monotonic?) -- numeric levels only
    numeric_levels = pd.api.types.is_numeric_dtype(rate.index) or pd.api.types.is_bool_dtype(rate.index)
    if numeric_levels and len(rate) > 2:
        levels = np.array(rate.index, dtype=float)
        sp = np.corrcoef(np.argsort(np.argsort(levels)), np.argsort(np.argsort(rate.values)))[0, 1]
        p(f"  rank-corr(level, rate)={sp:+.3f}  (near +-1 => ordinal signal monotone)")

# ---------- UNIVARIATE AUC ----------
p("\n=== UNIVARIATE AUC (full train) ===")
auc_rows = []
# numeric: AUC of raw value vs target (handles sign via max(a,1-a))
for c in num:
    a = roc_auc_score(y, train[c].values)
    auc_rows.append((c, "numeric", max(a, 1 - a), a))
# boolean
a = roc_auc_score(y, train[C.BOOL_COL].astype(int).values)
auc_rows.append((C.BOOL_COL, "bool", max(a, 1 - a), a))
# categoricals + ordinal-looking: target-rate encoding (full-data, EDA-only ranking)
cat_like = C.categorical_feature_columns(train)
for c in cat_like:
    enc = train.groupby(c)[C.TARGET].transform("mean")
    a = roc_auc_score(y, enc.values)
    auc_rows.append((c, "cat(mean-enc)", max(a, 1 - a), a))

auc_df = pd.DataFrame(auc_rows, columns=["feature", "type", "auc_abs", "auc_raw"]).sort_values(
    "auc_abs", ascending=False).reset_index(drop=True)
p(auc_df.round(4).to_string())
auc_df.to_csv(os.path.join(C.OUT_DIR, "univariate_auc.csv"), index=False)

# ---------- CARDINALITY ----------
p("\n=== CATEGORICAL CARDINALITY ===")
for c in cat_like + [C.BOOL_COL]:
    p(f"  {c}: {train[c].nunique()} levels")

with open(os.path.join(C.OUT_DIR, "02_quality_checks.txt"), "w") as f:
    f.write("\n".join(lines))
print("\nwrote reports/eda/02_quality_checks.txt and univariate_auc.csv")
