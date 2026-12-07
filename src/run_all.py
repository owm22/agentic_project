"""End-to-end: python -m src.run_all [stage ...]   stages: screen tune final blend (default: all).
Single model for a stage:  python -m src.run_all final --model hgb"""
from __future__ import annotations
import argparse, json, os, time
import numpy as np, pandas as pd, optuna
from scipy.optimize import minimize
from scipy.stats import rankdata
from src import cv
from src.models.zoo import DEFAULTS, make_model, suggest

R = cv.REPORTS
os.makedirs(R, exist_ok=True)
SCREEN_MODELS = ["logreg", "logreg_spline", "hgb", "et", "mlp"]
TUNE_TRIALS, TUNE_SECONDS = 20, int(os.environ.get("TUNE_SECONDS", 300))


def _log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def screen():
    X, y = cv.load_train()
    Xs, ys = cv.stratified_sample(X, y, 100_000)
    folds = cv.get_folds(ys, n_splits=3)
    rows = []
    for m in SCREEN_MODELS:
        r = cv.run_cv(lambda: make_model(m), Xs, ys, folds)
        rows.append(dict(model=m, cv_mean=r["mean"], cv_std=r["std"], pooled=r["pooled_auc"], seconds=r["seconds"]))
        _log("screen", rows[-1])
        pd.DataFrame(rows).to_csv(f"{R}/screen.csv", index=False)


def top_models(k=3):
    s = pd.read_csv(f"{R}/screen.csv")
    lin = s[s.model.isin(["logreg", "logreg_spline"])].sort_values("cv_mean", ascending=False).iloc[:1]
    s = pd.concat([lin, s[~s.model.isin(["logreg", "logreg_spline"])]]).sort_values("cv_mean", ascending=False)
    return list(s.model[:k])


def tune(model):
    X, y = cv.load_train()
    Xs, ys = cv.stratified_sample(X, y, 150_000)
    folds = cv.get_folds(ys, n_splits=3)
    rows = []

    def obj(trial):
        p = suggest(model, trial)
        t0 = time.time()
        r = cv.run_cv(lambda: make_model(model, p), Xs, ys, folds)
        rows.append({**p, "trial": trial.number, "cv_mean": r["mean"], "cv_std": r["std"], "seconds": time.time() - t0})
        pd.DataFrame(rows).to_csv(f"{R}/trials_{model}.csv", index=False)
        _log("tune", model, trial.number, round(r["mean"], 5))
        return r["mean"]

    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    st.optimize(obj, n_trials=TUNE_TRIALS, timeout=TUNE_SECONDS)
    best = {**suggest(model, optuna.trial.FixedTrial(st.best_params)), }
    json.dump(dict(params=best, tune_cv=st.best_value, n_trials=len(st.trials)), open(f"{R}/best_{model}.json", "w"))


def final(model, params=None, tag=None):
    tag = tag or model
    if params is None:
        pth = f"{R}/best_{model}.json"
        params = json.load(open(pth))["params"] if os.path.exists(pth) else {}
    if model == "et":
        params = {**params, "n_estimators": 200}
    X, y = cv.load_train()
    Xt = cv.load_test()
    r = cv.run_cv(lambda: make_model(model, params), X, y, cv.get_folds(y), Xt)
    np.save(f"{R}/oof_{tag}.npy", r["oof"]); np.save(f"{R}/test_{tag}.npy", r["test_pred"])
    out = dict(model=tag, params={**DEFAULTS[model], **params}, pooled_auc=r["pooled_auc"], fold_mean=r["mean"],
               fold_std=r["std"], fold_aucs=r["fold_aucs"], seconds=r["seconds"])
    json.dump(out, open(f"{R}/final_{tag}.json", "w"), indent=1, default=str)
    _log("final", tag, out["pooled_auc"], out["fold_mean"], out["fold_std"], round(out["seconds"]))


def _rk(v):
    return (rankdata(v) - 1) / (len(v) - 1)


def blend(names):
    X, y = cv.load_train()
    oofs = np.column_stack([_rk(np.load(f"{R}/oof_{n}.npy")) for n in names])
    tests = np.column_stack([_rk(np.load(f"{R}/test_{n}.npy")) for n in names])
    folds = cv.get_folds(y)
    def score(w):
        return cv.auc(y, oofs @ w)
    k = len(names)
    eq = np.full(k, 1 / k); s_eq = score(eq)
    sm = lambda z: np.exp(z) / np.exp(z).sum()
    simplex = np.vstack([np.zeros(k)] + [np.eye(k)[i] * 1.5 for i in range(k)])  # default zero-start step is ~0.0003: stalls
    res = minimize(lambda z: -score(sm(z)), np.zeros(k), method="Nelder-Mead",
                   options=dict(maxiter=300, xatol=1e-3, fatol=1e-7, initial_simplex=simplex))
    w_opt = sm(res.x); s_opt = score(w_opt)
    use_w = s_opt - s_eq > 0.0003
    w = w_opt if use_w else eq
    fold_aucs = [cv.auc(y[va], (oofs @ w)[va]) for _, va in folds]
    final_test = np.clip(tests @ w, 0, 1)
    sub = pd.read_csv(f"{cv.DATA}/sample_submission.csv")
    te = cv.load_test()
    assert (sub["id"].to_numpy() == te["id"].to_numpy()).all(), "id order mismatch"
    sub[sub.columns[1]] = final_test
    assert sub.notna().all().all() and sub.iloc[:, 1].between(0, 1).all()
    os.makedirs("submissions", exist_ok=True)
    sub.to_csv("submissions/submission.csv", index=False)
    np.save(f"{R}/oof_blend.npy", oofs @ w); np.save(f"{R}/test_blend.npy", final_test)
    out = dict(models=names, equal_auc=s_eq, weighted_auc=s_opt, weights_opt=dict(zip(names, w_opt.tolist())),
               used="weighted" if use_w else "equal", weights_used=dict(zip(names, w.tolist())),
               pooled_auc=score(w), fold_mean=float(np.mean(fold_aucs)), fold_std=float(np.std(fold_aucs, ddof=1)),
               corr=np.corrcoef(oofs.T).round(4).tolist())
    json.dump(out, open(f"{R}/final_blend.json", "w"), indent=1)
    _log("blend", out["used"], s_eq, s_opt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="*", default=["screen", "tune", "final", "blend"])
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    np.random.seed(42)
    tuned = [a.model] if a.model else None
    for st in a.stages:
        if st == "screen": screen()
        elif st == "tune":
            for m in tuned or top_models(): tune(m)
        elif st == "final":
            ms = tuned or top_models()
            for m in ms: final(m)
            if not a.model: final("logreg", params=dict(C=1.0, spline=False), tag="logreg_baseline")
        elif st == "blend":
            blend(tuned or top_models())
