"""Validator Gate 1 independent checks (read-only w.r.t. src/ and data/).

Run from workspace root:
  source .venv/bin/activate && PYTHONDONTWRITEBYTECODE=1 python reports/validation/checks/gate1_checks.py
Output: reports/validation/gate1_checks.txt
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, ".")
from src.features.pipeline import (ALL_GROUPS, DEFAULT_GROUPS, GROUPS, ONEHOT_CATS, RAW_COLUMNS,
                                   SEED, build_pipeline)

OUT = "reports/validation/gate1_checks.txt"
L: list[str] = []


def log(s=""):
    print(s, flush=True)
    L.append(str(s))


t0 = time.time()
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
sub = pd.read_csv("data/sample_submission.csv")
y = (train["attrition"] == "Yes").astype(int).to_numpy()

# ---------- C1: ID / row integrity ----------
log("== C1 ID and row integrity ==")
log(f"train {train.shape} test {test.shape} sample_sub {sub.shape} cols={list(sub.columns)}")
log(f"train id unique={train.id.is_unique} test id unique={test.id.is_unique} "
    f"overlap={len(set(train.id) & set(test.id))}")
log(f"sample_sub ids == test ids in order: {np.array_equal(sub.iloc[:, 0].to_numpy(), test.id.to_numpy())}")
log(f"attrition values: {train.attrition.value_counts().to_dict()}")
log(f"missing cells train={int(train.isna().sum().sum())} test={int(test.isna().sum().sum())}")

# ---------- C2: full-data fit on 80%, check TE cross-fit and index alignment ----------
log("\n== C2 full-data transform: index alignment, dtypes, TE behaviour ==")
tr, va = train_test_split(np.arange(len(train)), test_size=0.2, stratify=y, random_state=SEED)
pipe = build_pipeline("tree")
Xtr = pipe.fit_transform(train.iloc[tr], y[tr])
Xva = pipe.transform(train.iloc[va])
Xte = pipe.transform(test)
log(f"shapes {Xtr.shape} {Xva.shape} {Xte.shape}; n_cols default={Xtr.shape[1]}")
log(f"Xte index == test index: {Xte.index.equals(test.index)}; Xtr index == train.iloc[tr] index: "
    f"{Xtr.index.equals(train.iloc[tr].index)}")
log(f"output dtypes: {Xtr.dtypes.value_counts().to_dict()}")
te_step = pipe.named_steps["prep"].named_transformers_["te"].named_steps["te"]
log(f"TargetEncoder cv object: {te_step.cv!r}; categories={len(te_step.categories_[0])}")
Xtr_insample = pipe.transform(train.iloc[tr])  # what you get if you call transform() on the fit data
log(f"TE train-fold cross-fitted AUC={roc_auc_score(y[tr], Xtr['job_role']):.4f}  "
    f"in-sample transform(train) AUC={roc_auc_score(y[tr], Xtr_insample['job_role']):.4f}  "
    f"held-out AUC={roc_auc_score(y[va], Xva['job_role']):.4f}")
diff = np.abs(Xtr['job_role'].to_numpy() - Xtr_insample['job_role'].to_numpy())
log(f"cross-fitted vs in-sample TE differ: max|diff|={diff.max():.5f} (nonzero => cross-fitting active)")
other_cols = [c for c in Xtr.columns if c != "job_role"]
log(f"non-TE columns identical fit_transform vs transform(train): "
    f"{np.allclose(Xtr[other_cols].to_numpy(float), Xtr_insample[other_cols].to_numpy(float))}")
# determinism of the cross-fitted output itself
Xtr2 = build_pipeline("tree").fit_transform(train.iloc[tr], y[tr])
log(f"fit_transform(train) deterministic across runs: {np.array_equal(Xtr.to_numpy(float), Xtr2.to_numpy(float))}")
log(f"one-hot columns: {[c for c in Xtr.columns if any(c.startswith(k + '_') for k in ONEHOT_CATS)]}")
for c in ONEHOT_CATS + ["job_role"]:
    lv = set(train[c].astype(str).unique())
    if "Other" in lv:
        log(f"WARNING: natural level 'Other' exists in {c}")
log(f"natural 'Other' level collisions checked on {ONEHOT_CATS + ['job_role']}")
# flag prevalence train vs test
fb = pipe.named_steps["build"]
ftr, fte = fb.transform(train), fb.transform(test)
for c in GROUPS["consistency"][:5]:
    log(f"  {c:<28} train mean {ftr[c].mean():.5f} test mean {fte[c].mean():.5f} "
        f"(train sum {int(ftr[c].sum())})")
flagged = (ftr["n_consistency_flags"] > 0).to_numpy()
log(f"rows >=1 flag: {flagged.sum()}  rate flagged {y[flagged].mean():.4f} vs {y[~flagged].mean():.4f}")
# EDA item: num_prior_companies==0 with >1yr pre-tenure (10.73%) -> not flagged by spec
npc0 = ((train.num_prior_companies == 0) & (train.total_working_years - train.years_at_company > 1))
log(f"EDA '0 prior companies but >1yr pre-tenure' rows: {int(npc0.sum())} ({npc0.mean():.4f}); "
    f"rate {y[npc0.to_numpy()].mean():.4f} vs {y[~npc0.to_numpy()].mean():.4f}")

# ---------- C3: linear family - winsorizer on rare binary columns ----------
log("\n== C3 linear family: effect of Winsorizer on binary / rare columns ==")
lp = build_pipeline("linear", ALL_GROUPS)
Ltr = lp.fit_transform(train.iloc[tr], y[tr])
w = lp.named_steps["prep"].named_transformers_["num"].named_steps["clip"]
bounds = pd.DataFrame({"lo": w.lower_, "hi": w.upper_}, index=w.columns_)
for c in GROUPS["consistency"][:5] + ["uses_ai_tools_at_work"]:
    raw = fb.transform(train.iloc[tr])[c] if c in GROUPS["consistency"] else None
    log(f"  {c:<28} clip=[{bounds.loc[c, 'lo']:.3g},{bounds.loc[c, 'hi']:.3g}] "
        f"post-transform std={Ltr[c].std():.4f} n_unique={Ltr[c].nunique()}")
const = [c for c in Ltr.columns if Ltr[c].nunique() <= 1]
log(f"constant columns after linear transform (full 80% fit): {const}")
# same on a 32k fold (what sanity_check used)
s_idx, _ = train_test_split(np.arange(len(train)), train_size=32_000, stratify=y, random_state=SEED)
Ls = build_pipeline("linear", ALL_GROUPS).fit_transform(train.iloc[s_idx], y[s_idx])
log(f"constant columns after linear transform (32k fit): {[c for c in Ls.columns if Ls[c].nunique() <= 1]}")

# ---------- C4: unseen / missing values at prediction time ----------
log("\n== C4 unseen and missing values at prediction time ==")
probe = test.head(6).copy()
probe.loc[probe.index[0], "department"] = "Space Program"     # unseen nominal
probe.loc[probe.index[1], "job_role"] = "Chief Vibes Officer"  # unseen TE level
probe.loc[probe.index[2], "gender"] = "Non-binary"            # rare -> Other
probe["department"] = probe["department"].astype(object)
probe["job_role"] = probe["job_role"].astype(object)
P = pipe.transform(probe)
dept_cols = [c for c in P.columns if c.startswith("department_")]
log(f"unseen department row one-hot sum={P.iloc[0][dept_cols].sum()} (0 => all-zero, handled)")
log(f"unseen job_role TE={P.iloc[1]['job_role']:.4f}; train prior={y[tr].mean():.4f}")
log(f"rare gender row: gender_Other={P.iloc[2].get('gender_Other')}")
for col, val in [("department", np.nan), ("monthly_income", np.nan), ("uses_ai_tools_at_work", np.nan)]:
    q = test.head(3).copy()
    q[col] = q[col].astype(object)
    q.loc[q.index[0], col] = val
    try:
        r = pipe.transform(q)
        log(f"NaN in {col}: OK, output NaN count={int(r.isna().sum().sum())}")
    except Exception as e:  # noqa: BLE001
        log(f"NaN in {col}: raises {type(e).__name__}: {str(e)[:90]}")
    try:
        r = build_pipeline("linear").fit(train.iloc[s_idx], y[s_idx]).transform(q)
        log(f"   linear family NaN in {col}: output NaN count={int(r.isna().sum().sum())}")
    except Exception as e:  # noqa: BLE001
        log(f"   linear family NaN in {col}: raises {type(e).__name__}: {str(e)[:90]}")
try:
    build_pipeline("tree").fit(train.drop(columns=["age"]).head(100), y[:100])
    log("missing column: no error (BAD)")
except ValueError as e:
    log(f"missing column at fit: ValueError ({str(e)[:60]})")
try:
    pipe.transform(test.drop(columns=["age"]).head(5))
    log("missing column at transform: no error (BAD)")
except Exception as e:  # noqa: BLE001
    log(f"missing column at transform: {type(e).__name__}")

# ---------- C5: independent ablation + permutation on a DIFFERENT sample/fold seed ----------
log("\n== C5 independent re-check on a different 40k sample (seed 2024, folds seed 7) ==")
s2, _ = train_test_split(np.arange(len(train)), train_size=40_000, stratify=y, random_state=2024)
d2, y2 = train.iloc[s2].reset_index(drop=True), y[s2]


def cv(df, yy, fam, groups, mk, seed=7):
    out = []
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(df, yy):
        p = build_pipeline(fam, groups)
        m = mk().fit(p.fit_transform(df.iloc[a], yy[a]), yy[a])
        out.append(roc_auc_score(yy[b], m.predict_proba(p.transform(df.iloc[b]))[:, 1]))
    return np.array(out)


def hgb():
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15, random_state=SEED)


def lr():
    return LogisticRegression(C=0.5, max_iter=500)


res = {}
for name, fam, g, mk in [("tree base", "tree", (), hgb), ("tree default", "tree", DEFAULT_GROUPS, hgb),
                         ("tree all", "tree", ALL_GROUPS, hgb), ("linear base", "linear", (), lr),
                         ("linear default", "linear", DEFAULT_GROUPS, lr), ("linear all", "linear", ALL_GROUPS, lr)]:
    res[name] = cv(d2, y2, fam, g, mk)
for name, a in res.items():
    base = res["tree base"] if name.startswith("tree") else res["linear base"]
    d = a - base
    log(f"  {name:<16} AUC {a.mean():.4f} (sd {a.std():.4f}) paired diff vs base {d.mean():+.4f} (sd {d.std():.4f})")
yp = np.random.default_rng(123).permutation(y2)
log(f"  permuted y, tree all:   {cv(d2, yp, 'tree', ALL_GROUPS, hgb).mean():.4f}")
log(f"  permuted y, linear all: {cv(d2, yp, 'linear', ALL_GROUPS, lr).mean():.4f}")

# ---------- C6: full-data job_role TE inner-fold behaviour vs one-hot alternative (quick) ----------
log("\n== C6 TE cross-fit AUC by training size (anti-correlation check) ==")
for n in (32_000, 160_000, len(tr)):
    idx = tr[:n]
    p = build_pipeline("tree")
    Xa = p.fit_transform(train.iloc[idx], y[idx])
    Xb = p.transform(train.iloc[va])
    log(f"  n_train={n:>7}: cross-fitted train AUC {roc_auc_score(y[idx], Xa['job_role']):.4f}  "
        f"held-out AUC {roc_auc_score(y[va], Xb['job_role']):.4f}  "
        f"corr(train TE, held-out-style TE) {np.corrcoef(Xa['job_role'], p.transform(train.iloc[idx])['job_role'])[0,1]:.3f}")

log(f"\nElapsed {time.time() - t0:.0f}s")
open(OUT, "w").write("\n".join(L) + "\n")
