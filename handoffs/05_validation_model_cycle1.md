# 05 Validation: model stack, Gate 2, cycle 1 (Validator)

**Verdict: APPROVE.** No BLOCKER or MAJOR findings. There are five MINOR findings below; none of them affects the validity of the CV score or the submission.

All numbers below come from my own run, not the Modeler's reports:
- Script: `reports/validation/checks/gate2_checks.py`
- Command: `source .venv/bin/activate && python reports/validation/checks/gate2_checks.py`
- Log: `reports/validation/gate2_checks.log`
- Machine-readable results: `reports/validation/gate2/gate2_results.json`
- My OOF files: `reports/validation/gate2/oof_validator_lr.npy`, `oof_hgb_rerun.npy`

I did not modify anything under src/, data/, submissions/ or reports/models/.

## 1. Folds and recomputed CV scores
I built the folds independently with `StratifiedKFold(5, shuffle=True, random_state=42)`. Their validation indices are identical to `cv.get_folds(y)` (`folds identical True`), on 699,689 train rows and 299,867 test rows.

The table below is recomputed from the saved `reports/models/oof_*.npy` files. "Diff vs reported" is the absolute difference to the pooled AUC in `final_*.json`.

| Model | Pooled OOF AUC | Fold mean | Fold std | Pooled minus mean | Diff vs reported |
|---|---|---|---|---|---|
| logreg_baseline | 0.831081 | 0.831082 | 0.000468 | ~0 | 0.0 |
| logreg_spline | 0.831825 | 0.831826 | 0.000603 | ~0 | 0.0 |
| hgb | 0.834863 | 0.834869 | 0.000590 | -0.000006 | 0.0 |
| mlp | 0.831272 | 0.831470 | 0.000407 | -0.000198 | 0.0 |
| blend (final) | 0.834956 | 0.834966 | 0.000581 | -0.000010 | 0.0 |

All reported numbers reproduce exactly. Pooled and mean-fold AUC agree within 0.0002 for every model. MLP has the largest gap (0.0002), which comes from small calibration differences between its fold models and is harmless.

I also reran the HGB final model from the saved code (`cv.run_cv(make_model("hgb", best_params))` on the official folds, 62 s). It reproduced the saved OOF bit for bit (`max_abs_oof_diff 0.0`, pooled 0.8348628830).

## 2. Baselines on the official folds
**Naive baseline.** I predicted a constant equal to the training-fold class prior. It scores AUC 0.5000 on all 5 folds. The train prior is 0.178.

**Independent logistic regression.** This model uses the 20 raw numeric columns (median impute, then StandardScaler) and the 7 raw categorical columns (most-frequent impute, then OneHotEncoder with handle_unknown="ignore"). It is a LogisticRegression with C=1 and max_iter=1000, fitted per fold. It does not use the Feature Engineer's pipeline.
- Pooled AUC: 0.831049
- Fold AUCs: 0.83114, 0.83140, 0.83046, 0.83153, 0.83073
- Fold std: 0.00045
- Train AUC: about 0.8311, so this model shows no overfitting.

Paired fold-wise gaps (model minus baseline, same folds):

| Comparison | Mean gap | Min gap | Folds won | Gap in fold-std units (std ≈ 0.00058) |
|---|---|---|---|---|
| blend vs naive | +0.33497 | +0.33419 | 5/5 | ~580 |
| blend vs validator LR | +0.00392 (std of diffs 0.00024) | +0.00360 | 5/5 | ~6.8 |
| hgb vs validator LR | +0.00382 | +0.00348 | 5/5 | ~6.5 |
| blend vs Modeler logreg_baseline | +0.00388 | +0.00354 | 5/5 | ~6.7 |
| logreg_spline vs validator LR | +0.00078 | +0.00051 | 5/5 | ~1.3 |
| mlp vs validator LR | +0.00042 | +0.00032 | 5/5 | ~0.7 |

The final blend beats the meaningful baseline by 0.0039 AUC. That is small in absolute terms, but it is consistent: the blend wins on every fold, and the gap is about 16 times the standard deviation of the paired differences. The MLP and the spline logistic model add very little over plain logistic regression.

## 3. Permutation (shuffled-target) test through the actual pipeline
Setup: `cv.stratified_sample(X, y, 100_000)`, target permuted, 5-fold `cv.get_folds`, with the real `make_model(...)` pipelines and tuned params. The target encoding and all other feature steps were refit inside each fold.

| Run | Pooled AUC | Fold AUCs |
|---|---|---|
| hgb, permutation seed 0 | 0.5017 | 0.500, 0.503, 0.502, 0.504, 0.502 |
| hgb, permutation seed 1 | 0.4924 | 0.495, 0.492, 0.487, 0.497, 0.492 |
| logreg_spline, seed 0 | 0.4996 | 0.495 to 0.504 |
| mlp, seed 0 | 0.5014 | 0.498 to 0.509 |
| hgb, true labels (same 100k sample) | 0.8298 | for reference |

The scores collapse to about 0.5, so there is no leakage through the features, the target encoding or the folds. HGB with seed 1 lands slightly below 0.5 (about 3 null standard errors). This matches the known small negative bias of K-fold CV under a null target: the training fold's class imbalance is mirrored in the held-out fold. Leakage would push the score above 0.5, not below, so this result raises no concern.

## 4. CV hygiene and tuning protocol
- **Fitting inside folds.** Every model is `Pipeline([build_pipeline(family), estimator])`, and `cv.run_cv` builds a fresh model per fold. The sklearn TargetEncoder cross-fits inside `fit_transform` on the training part only. This resolves Gate 1 items F1-1, F1-2 and F1-3. The permutation test above confirms it empirically.
- **HGB early stopping.** It uses `validation_fraction=0.1` taken from the training part, not from the held-out fold.
- **Test data.** Test predictions are the mean of the 5 fold models. The test set is never used in fitting. The leaderboard was not used.
- **Tuning on a sample that overlaps the CV rows.** Tuning used a 150k stratified sample, and those rows are part of the outer-CV validation rows. I checked whether this inflates the score by scoring OOF AUC on rows inside and outside that sample:

  | Model | Inside the tune sample | Outside | Difference |
  |---|---|---|---|
  | hgb (tuned) | 0.83297 | 0.83538 | -0.00242 |
  | logreg_baseline (never tuned) | 0.82922 | 0.83159 | -0.00237 |

  Both models score lower on the tune-sample rows by about the same amount, so the drop reflects that particular sample, not tuning. The tuned-minus-untuned difference is about -0.00005, so there is no measurable optimism from tuning.
- **Trial count vs gain.** There were 20 TPE trials per model. For HGB the best trial scored 0.83127 against a median of 0.83086, a gain of 0.0004, which is smaller than the 3-fold std on the tuning sample (about 0.0011). The tuning gains are modest and do not suggest heavy selection on noise.
- **Blend weights fit on all OOF predictions.** I repeated the weight fit in a nested way: fit on 4 folds of OOF ranks, then score on the 5th. The nested weights are stable (HGB 0.855 to 0.870, MLP 0.130 to 0.145, spline logistic about 0). The nested blend's fold mean is 0.834965, compared with 0.834966 in-sample, so the optimism is 8e-7 and negligible.
- **Overfitting.** On fold 0, HGB scores 0.83664 on its training rows and 0.83462 on the held-out fold, a gap of 0.002. The score level is plausible: it is close to the logistic regression, which shows no sign of leakage.

## 5. Is the claimed best model actually best?
The blend beats HGB alone on all 5 folds. The paired gain is +0.000096 with a std of 0.000021, and the nested-weight version gives the same result. The gain is consistent but has no practical size: it is about 1/6 of a fold std. Choosing the blend is defensible, and HGB alone would be an equivalent and simpler choice. HGB clearly beats logreg_spline (+0.0030) and MLP (+0.0034).

## 6. Submission file (`submissions/submission.csv`)

| Check | Result |
|---|---|
| Columns | `id, attrition`, identical to sample_submission |
| Rows | 299,867, identical to sample_submission and test.csv |
| id order | Equal to sample_submission and to test.csv, element-wise |
| Duplicate ids | 0 |
| NaN | 0 |
| Value range | min 3.2e-06, max 0.999996, all values in [0, 1] |
| Soft scores vs hard labels | 299,867 unique values, so these are continuous scores, not 0/1 labels |
| Matches the saved blend | Equal to `test_blend.npy` (max diff 0.0). Rebuilding it from `test_{logreg_spline,hgb,mlp}.npy` with the reported weights also gives max diff 0.0. |
| Test component predictions | No NaN. Mean test probabilities (hgb 0.1781, mlp 0.1765, logreg_spline 0.1780) match the OOF means, so there is no train/test pipeline drift. |
| Test ids | Contiguous and start right after the max train id, as the steering expects |

The submitted values are percentile ranks, not calibrated probabilities. For AUC this is valid, and the model card discloses it.

## Findings

| ID | Severity | Finding | Evidence | Why it matters | Agent |
|---|---|---|---|---|---|
| M2-1 | MINOR | The HGB fold-0 model hit the `max_iter=400` cap (`n_iter_=400`), so early stopping never triggered. `max_iter` was fixed at 400 during tuning, and with lr=0.036 and 9 leaves the model may still be underfit. | `hgb train/cv {'train': 0.83664, 'valid': 0.83462, 'n_iter': 400}` in gate2_checks.log | The model may be leaving a small amount of AUC unused. This is a possible improvement, not a validity problem. | Modeler (optional) |
| M2-2 | MINOR | The final blend run is not in any saved log. `log_main.txt` ends at `22:07:59 blend equal 0.83387...` (the stalled optimizer). The weighted blend that produced the submission (files dated 22:09:34) was run separately without a log, and `python -m src.run_all` has not been rerun end to end after the fix. | `grep blend reports/models/log_*.txt` gives only the 22:07:59 line. File timestamps are 22:09:34. | Steering requires reported numbers to be traceable to saved script output. The numbers are in `final_blend.json` and I reproduced them exactly, so the impact is documentation only. | Modeler |
| M2-3 | MINOR | The model card says the blend's gain over HGB is "inside fold noise" and "slightly optimistic". Paired fold-wise, the gain is consistent (5/5 folds, +0.000096 ± 0.000021), and nested weight fitting shows the optimism is negligible (8e-7). | `nested blend` and `blend_vs_hgb` in gate2_results.json | The wording understates how consistent the gain is and overstates the optimism. The gain is still too small to matter in practice. | Modeler (wording) |
| M2-4 | MINOR | The engineered features add almost nothing for the linear model. The Modeler's logreg_baseline (FE pipeline) scores 0.831081, against 0.831049 for my raw-column logistic regression (+0.00003). The splines add +0.0008. | validator_lr vs recompute logreg_baseline | This is useful context for the model card's claim that "feature engineering and linear structure carry most of the signal". Most of the signal comes from the raw columns. | Feature Engineer / Modeler (information only) |
| M2-5 | MINOR | The model card's naive baseline was not computed by a script. | Model card: "The naive baseline was not run through a script." | Closed by this report: the naive baseline is 0.5000 on all 5 folds (gate2_checks.log). | None (closed) |

## Gate 1 carry-overs
- **F1-1:** resolved. Every model is wrapped in a Pipeline, and no transform runs on rows the pipeline was fitted on.
- **F1-2:** resolved. The feature pipeline is refit in every inner tuning fold, and the blend uses OOF predictions only.
- **F1-3:** resolved. `src/cv.py` and `src/run_all.py` exist, and the permutation test passes under the official fold scheme.
- **F1-4, F1-5, F1-6:** still optional and unchanged. They have no impact at Gate 2.

## Verdict
**APPROVE** (Gate 2, cycle 1). The CV scores reproduce exactly, and the permutation test shows no leakage. The final model beats the independent logistic regression by 0.0039 AUC, consistently on all 5 folds (about 6.8 fold std), and beats the naive baseline by 0.335. The submission file is correctly formed. M2-2 and M2-3 are cheap documentation fixes the Modeler can make before submitting, and M2-1 is an optional improvement.
