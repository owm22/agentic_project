"""Gate 2 independent checks (Validator). Read-only w.r.t. src/, data/, submissions/, reports/models/.
Run: python -m reports.validation.checks.gate2_checks  (or python reports/validation/checks/gate2_checks.py from root)
Outputs: reports/validation/gate2/*.json / .npy, log to stdout."""
from __future__ import annotations
import json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src import cv
from src.models.zoo import make_model

np.random.seed(42)
OUT = "reports/validation/gate2"; os.makedirs(OUT, exist_ok=True)
R = "reports/models"
res = {}
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def save():
    json.dump(res, open(f"{OUT}/gate2_results.json", "w"), indent=1, default=float)

X, y = cv.load_train(); Xt = cv.load_test()
# my own folds, built independently of cv.get_folds, then compared
my_folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
off = cv.get_folds(y)
res["folds_identical"] = all((a[1] == b[1]).all() for a, b in zip(my_folds, off))
res["n_train"], res["n_test"], res["prior"] = len(y), len(Xt), float(y.mean())
log("folds identical", res["folds_identical"], len(y), len(Xt))

# ---- 1. recompute from saved OOF
models = ["logreg_baseline", "logreg_spline", "hgb", "mlp", "blend"]
oof = {m: np.load(f"{R}/oof_{m}.npy") for m in models}
rec = {}
for m in models:
    o = oof[m]
    fa = [roc_auc_score(y[va], o[va]) for _, va in my_folds]
    rec[m] = dict(n=len(o), nan=int(np.isnan(o).sum()), pooled=roc_auc_score(y, o), fold_aucs=fa,
                  fold_mean=float(np.mean(fa)), fold_std=float(np.std(fa, ddof=1)),
                  pooled_minus_mean=roc_auc_score(y, o) - float(np.mean(fa)))
    rep = json.load(open(f"{R}/final_{m}.json"))
    rec[m]["reported_pooled"] = rep["pooled_auc"]; rec[m]["abs_diff_pooled"] = abs(rep["pooled_auc"] - rec[m]["pooled"])
    log("recompute", m, round(rec[m]["pooled"], 6), round(rec[m]["fold_mean"], 6), round(rec[m]["fold_std"], 6),
        "diff", rec[m]["abs_diff_pooled"])
res["recompute"] = rec; save()

# ---- 2. naive baseline: train-fold prior as a constant
naive = []
for tr, va in my_folds:
    naive.append(roc_auc_score(y[va], np.full(len(va), y[tr].mean())))
res["naive_fold_aucs"] = naive; log("naive", naive)

# ---- 3. independent logistic regression baseline on raw columns
num = [c for c in X.columns if c != "id" and X[c].dtype.kind in "if"]
cat = [c for c in X.columns if c != "id" and c not in num]
res["lr_cols"] = dict(num=num, cat=cat)
def mk_lr():
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat)])
    return Pipeline([("pre", pre), ("lr", LogisticRegression(C=1.0, max_iter=1000, random_state=42))])
Xc = X.copy()
for c in cat: Xc[c] = Xc[c].astype(str)
lr_oof = np.zeros(len(y)); lr_fa = []; lr_tr = []
t0 = time.time()
for tr, va in my_folds:
    m = mk_lr().fit(Xc.iloc[tr], y[tr])
    lr_oof[va] = m.predict_proba(Xc.iloc[va])[:, 1]
    lr_fa.append(roc_auc_score(y[va], lr_oof[va]))
    lr_tr.append(roc_auc_score(y[tr], m.predict_proba(Xc.iloc[tr])[:, 1]))
np.save(f"{OUT}/oof_validator_lr.npy", lr_oof)
res["validator_lr"] = dict(pooled=roc_auc_score(y, lr_oof), fold_aucs=lr_fa, fold_mean=float(np.mean(lr_fa)),
                           fold_std=float(np.std(lr_fa, ddof=1)), train_aucs=lr_tr, seconds=time.time() - t0)
log("validator LR", res["validator_lr"]["pooled"], lr_fa); save()

# fold-wise comparison final (blend) and hgb vs both baselines
def cmp(a, b):
    d = np.array(rec[a]["fold_aucs"]) - np.array(b)
    return dict(diffs=d.tolist(), mean=float(d.mean()), std=float(d.std(ddof=1)), min=float(d.min()),
                wins=int((d > 0).sum()))
res["cmp"] = {f"{a}_vs_{bn}": cmp(a, b) for a in ["blend", "hgb", "logreg_spline", "mlp"]
              for bn, b in [("naive", naive), ("validator_lr", lr_fa),
                            ("logreg_baseline", rec["logreg_baseline"]["fold_aucs"])]}
res["cmp"]["blend_vs_hgb"] = cmp("blend", rec["hgb"]["fold_aucs"])
save()

# ---- 4. nested blend weights (fit on 4 folds of OOF ranks, score on 5th)
names = ["logreg_spline", "hgb", "mlp"]
rk = lambda v: (rankdata(v) - 1) / (len(v) - 1)
O = np.column_stack([rk(oof[n]) for n in names])
sm = lambda z: np.exp(z) / np.exp(z).sum()
simplex = np.vstack([np.zeros(3)] + [np.eye(3)[i] * 1.5 for i in range(3)])
nested = []; nested_w = []
for tr, va in my_folds:
    r = minimize(lambda z: -roc_auc_score(y[tr], O[tr] @ sm(z)), np.zeros(3), method="Nelder-Mead",
                 options=dict(maxiter=300, xatol=1e-3, fatol=1e-7, initial_simplex=simplex))
    w = sm(r.x); nested_w.append(w.tolist())
    nested.append(roc_auc_score(y[va], O[va] @ w))
d = np.array(nested) - np.array(rec["hgb"]["fold_aucs"])
res["nested_blend"] = dict(fold_aucs=nested, mean=float(np.mean(nested)), weights=nested_w,
                           minus_hgb=d.tolist(), minus_hgb_mean=float(d.mean()), minus_hgb_std=float(d.std(ddof=1)),
                           in_sample_minus_nested=float(rec["blend"]["fold_mean"] - np.mean(nested)))
log("nested blend", res["nested_blend"]); save()

# ---- 5. tune-sample overlap optimism: HGB OOF AUC on rows inside vs outside the 150k tune sample
idx, _ = train_test_split(np.arange(len(y)), train_size=150_000, stratify=y, random_state=42)
ins = np.zeros(len(y), bool); ins[idx] = True
res["tune_overlap"] = {m: dict(in_tune=roc_auc_score(y[ins], oof[m][ins]), out_tune=roc_auc_score(y[~ins], oof[m][~ins]))
                       for m in ["hgb", "mlp", "logreg_spline", "logreg_baseline"]}
log("tune overlap", res["tune_overlap"]); save()

# ---- 6. submission checks
sub = pd.read_csv("submissions/submission.csv"); ss = pd.read_csv("data/sample_submission.csv")
tb = np.load(f"{R}/test_blend.npy")
s = sub.iloc[:, 1]
res["submission"] = dict(columns=list(sub.columns), ss_columns=list(ss.columns), rows=len(sub), ss_rows=len(ss),
                         id_order_equal=bool((sub["id"].to_numpy() == ss["id"].to_numpy()).all()) if len(sub) == len(ss) else False,
                         id_equal_test=bool((sub["id"].to_numpy() == Xt["id"].to_numpy()).all()),
                         dup_ids=int(sub["id"].duplicated().sum()), nan=int(sub.isna().sum().sum()),
                         min=float(s.min()), max=float(s.max()), n_unique=int(s.nunique()),
                         equals_test_blend=float(np.abs(s.to_numpy() - tb).max()),
                         test_ids_follow_train=bool(Xt["id"].min() == X["id"].max() + 1),
                         test_ids_contiguous=bool((np.diff(np.sort(Xt["id"].to_numpy())) == 1).all()))
# test predictions of components vs blend: spearman, and component prob ranges
tp = {m: np.load(f"{R}/test_{m}.npy") for m in ["logreg_spline", "hgb", "mlp"]}
res["submission"]["test_components"] = {m: dict(min=float(v.min()), max=float(v.max()), mean=float(v.mean()),
                                               oof_mean=float(oof[m].mean()), nan=int(np.isnan(v).sum()))
                                        for m, v in tp.items()}
w_used = np.array([json.load(open(f"{R}/final_blend.json"))["weights_used"][n] for n in names])
res["submission"]["rebuild_blend_maxdiff"] = float(np.abs(np.column_stack([rk(tp[n]) for n in names]) @ w_used - s.to_numpy()).max())
log("submission", res["submission"]); save()

# ---- 7. reproduce HGB final CV from saved code (full data, official folds)
p = json.load(open(f"{R}/best_hgb.json"))["params"]
t0 = time.time()
r = cv.run_cv(lambda: make_model("hgb", p), X, y, off)
np.save(f"{OUT}/oof_hgb_rerun.npy", r["oof"])
res["hgb_rerun"] = dict(pooled=r["pooled_auc"], fold_aucs=r["fold_aucs"], max_abs_oof_diff=float(np.abs(r["oof"] - oof["hgb"]).max()),
                        seconds=time.time() - t0)
log("hgb rerun", res["hgb_rerun"]); save()

# train vs CV gap for HGB on fold 0
tr, va = off[0]
m = make_model("hgb", p).fit(X.iloc[tr], y[tr])
res["hgb_train_vs_cv_fold0"] = dict(train=roc_auc_score(y[tr], m.predict_proba(X.iloc[tr])[:, 1]),
                                    valid=roc_auc_score(y[va], m.predict_proba(X.iloc[va])[:, 1]),
                                    n_iter=int(m.named_steps["model"].n_iter_))
log("hgb train/cv", res["hgb_train_vs_cv_fold0"]); save()

# ---- 8. permutation test through the actual pipeline (100k stratified sample, shuffled y, 5 folds)
Xs, ys = cv.stratified_sample(X, y, 100_000)
rng = np.random.default_rng(42)
perm = {}
for seed in [0, 1]:
    yp = np.random.default_rng(seed).permutation(ys)
    fs = cv.get_folds(yp)
    for mname, prm in [("hgb", p), ("logreg_spline", json.load(open(f"{R}/best_logreg_spline.json"))["params"]),
                       ("mlp", json.load(open(f"{R}/best_mlp.json"))["params"])]:
        if mname != "hgb" and seed == 1: continue
        rr = cv.run_cv(lambda: make_model(mname, prm), Xs, yp, fs)
        perm[f"{mname}_perm{seed}"] = dict(pooled=rr["pooled_auc"], fold_aucs=rr["fold_aucs"])
        log("perm", mname, seed, rr["pooled_auc"], rr["fold_aucs"])
# true-label reference on same sample for hgb
rr = cv.run_cv(lambda: make_model("hgb", p), Xs, ys, cv.get_folds(ys))
perm["hgb_true_labels_100k"] = dict(pooled=rr["pooled_auc"], fold_aucs=rr["fold_aucs"])
res["permutation"] = perm; log("perm true", rr["pooled_auc"]); save()
log("done")
