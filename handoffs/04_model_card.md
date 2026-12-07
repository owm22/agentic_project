# 04 Model card (Modeler)

Metric: ROC AUC. Folds: `StratifiedKFold(5, shuffle=True, random_state=42)` on all 699,689 train rows (`src/cv.py`). All numbers below come from `reports/models/` (screen.csv, final_*.json, trials_*.csv, log_*.txt).

## Candidates table

Final runs (5-fold, full 699,689 rows). "Pooled" = roc_auc_score on pooled OOF predictions. "Fold mean/std" = per-fold AUC (std with ddof=1).

| Model | Family | Key params | Pooled OOF AUC | Fold mean | Fold std | Seconds (5 folds + test) |
|---|---|---|---|---|---|---|
| naive baseline | constant prediction | none | 0.5000 (by construction; ties) | 0.5000 | 0 | n/a |
| logreg_baseline | logistic regression (family="linear") | C=1.0, no splines | 0.83108 | 0.83108 | 0.00047 | 10 |
| logreg_spline | logistic regression + SplineTransformer on 8 numeric cols | C=1.99, 5 knots, degree 3 | 0.83183 | 0.83183 | 0.00060 | 22 |
| hgb | HistGradientBoostingClassifier (family="tree") | lr=0.0361, max_leaf_nodes=9, min_samples_leaf=253, l2=10.64, max_iter=400 with early stopping | 0.83486 | 0.83487 | 0.00059 | 60 |
| mlp | MLPClassifier (family="linear") | (128,16), alpha=0.0625, lr=0.00454, batch 1024, early stopping | 0.83127 | 0.83147 | 0.00041 | 35 |
| **blend (final)** | weighted rank blend of logreg_spline, hgb, mlp | weights 0.0000056 / 0.8643 / 0.1357 | **0.83496** | 0.83497 | 0.00058 | n/a |
| equal-weight blend (not used) | same three, equal weights | 1/3 each | 0.83387 | n/a | n/a | n/a |

The naive baseline was not run through a script. A constant prediction has AUC 0.5 by definition.

Screen (stratified 100k rows, 3 folds, default params; `reports/models/screen.csv`):

| Model | CV mean | CV std | Seconds |
|---|---|---|---|
| logreg | 0.82830 | 0.00137 | 0.7 |
| logreg_spline | 0.82871 | 0.00125 | 1.2 |
| hgb | 0.82766 | 0.00133 | 3.5 |
| et (ExtraTrees, 100 trees, min_samples_leaf=30, max_features=0.5) | 0.82515 | 0.00124 | 5.8 |
| mlp | 0.82583 | 0.00133 | 2.4 |

## Tuning protocol
- Screen: all 5 configurations on a 100k stratified sample, 3 folds (seed 42). Top 3 families were picked automatically (`top_models()`; logreg and logreg_spline count as one linear family, the better variant wins): logreg_spline, hgb, mlp. ExtraTrees ranked fourth and was **not tuned and not run on full data**.
- Tuning: Optuna `TPESampler(seed=42)`, 20 trials per model (all 20 completed, none hit the 300 s cap), evaluated on a 150k stratified sample with 3 folds. Every trial (params, mean, std, seconds) is in `reports/models/trials_<model>.csv`. Best params in `best_<model>.json`.
- Tune-sample best scores: hgb 0.83127, logreg_spline 0.82991, mlp 0.82809. These are on 150k rows and are not comparable to the full-data numbers.
- Leakage control (Validator F1-1, F1-2): every model is one `sklearn.Pipeline([build_pipeline(family), estimator])`. `fit` calls `fit_transform` on the training part only, and `predict_proba` calls `transform`. The feature pipeline is therefore refit in each tuning fold and each outer fold. No `transform` is ever applied to rows the pipeline was fit on.
- Feature pipeline: default groups (consistency flags) from `src/features/pipeline.py`, unchanged.
- Spline columns were fixed by hand before any run: age, monthly_income, years_at_company, overtime_hours_per_week, manager_support_score, burnout_score, engagement_score, work_life_balance_score. They were not chosen by importance.
- Test predictions: mean of the 5 fold-models' predictions. No test labels, no leaderboard score used.

## Final model and why
Weighted rank blend of three models, built only from OOF predictions. Predictions are converted to within-vector percentile ranks (in [0, 1]) before blending, so differently calibrated models combine cleanly. Only ranking matters for AUC.

Weight selection: softmax-parameterized weights, Nelder-Mead maximizing pooled OOF AUC. The rule was: use the weighted blend only if it beats the equal-weight blend by more than 0.0003. Weighted 0.83496 vs equal 0.83387 (+0.0011), so the weighted blend is used. The weights are essentially HGB 0.86 and MLP 0.14; the spline logistic model gets about zero weight.

Context: the blend (0.83496) beats HGB alone (0.83486) by only 0.0001, which is inside fold noise (std about 0.0006). The weights were fit on the same OOF predictions they are scored on, so 0.83496 is slightly optimistic. HGB alone is nearly as good and simpler.

Bug found and fixed during the run: the first blend run used Nelder-Mead from a zero start with its default tiny initial simplex. The optimizer stalled at equal weights (0.83387), which made the equal-weight blend look like the answer. I rebuilt the starting simplex (step 1.5) and reran only the blend stage. The final-model runs were unaffected.

## OOF / test prediction files (`reports/models/`)
- `oof_<m>.npy` (699,689 floats, row order of data/train.csv) and `test_<m>.npy` (299,867 floats, row order of data/test.csv) for m in: logreg_baseline, logreg_spline, hgb, mlp.
- `oof_blend.npy`, `test_blend.npy`: final blend (rank scale, [0, 1]).
- `final_<m>.json` has params, pooled AUC, per-fold AUCs and seconds. `final_blend.json` has weights and the correlation matrix of OOF ranks (hgb vs logreg_spline 0.986, hgb vs mlp 0.982, logreg_spline vs mlp 0.993).
- `submissions/submission.csv`: columns `id,attrition`, 299,867 rows, ids in sample_submission order (asserted), no NaN, values in [0, 1] (asserted). Not submitted to Kaggle.

## Known weaknesses
- The submission values are blended ranks, not calibrated probabilities. They are valid probabilities in [0, 1] and fine for AUC, but should not be read as attrition risk.
- Blend weights are fit on the OOF predictions they are evaluated on. The gain over HGB alone is within noise.
- ExtraTrees was only screened (0.8251 on the 100k sample, lowest). The tree-ensemble side is represented by HGB only.
- Tuning used only 20 trials on 150k rows with 3 folds, so tuned hyperparameters may be slightly off for the full data. HGB's tuned model is shallow (9 leaves, heavy regularization), which suggests signal is mostly additive. All models land within about 0.004 AUC of each other.
- The logistic baseline (0.83108) is already close to the best model (0.83486), so feature engineering and linear structure carry most of the signal.
- Fold-model test predictions are averaged, but no full-data refit was done.
- TE under the official folds (Validator F1-3) was exercised implicitly through every run. I did not run a separate check.

## How to reproduce
```
source .venv/bin/activate
python -m src.run_all            # screen, tune, final, blend (about 12 min on this machine, 10 cores)
python -m src.run_all screen     # stages can be run alone; `final --model hgb` runs one model
```
Seed 42 everywhere. Tuning has a time cap (env `TUNE_SECONDS`, default 300 s per model, max 20 trials). Logs from this run: `reports/models/log_screen.txt`, `log_main.txt`. Note: `python -m src.run_all` with no arguments also writes `final_logreg_baseline`.

## Honest note on anything incomplete
- ExtraTrees: screened only, not tuned and not run on full data (it ranked outside the top 3). Four model families were screened (linear, gradient boosting, extra trees, MLP); three went through tuning and the final run.
- The first `python -m src.run_all tune final blend` run used the stalled blend optimizer. Only the blend stage was rerun after the fix, so the one-shot command in "How to reproduce" has not been re-run end to end with the fixed code. Its stages are deterministic and the fixed blend stage ran from the saved OOF files.
- The Validator should recompute the naive baseline and verify OOF AUC independently.
- Work finished at about 22:10, well inside the 50-minute limit (start 21:57).
