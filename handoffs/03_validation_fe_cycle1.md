# 03 — Validation, Gate 1 (feature engineering), cycle 1

Validator: independent review of `src/features/pipeline.py` and `handoffs/02_feature_spec.md`.
Cycle: 1 of 2 (revision log was empty before this entry).

## Verdict: APPROVE

No BLOCKER or MAJOR findings. Six MINOR findings are listed below. None of them blocks modeling. F1-1, F1-2 and F1-3 are usage notes the Modeler must follow. F1-4, F1-5 and F1-6 are optional fixes or documentation corrections for the Feature Engineer. They can be done in a later pass without reopening this gate.

## How I verified
- **Reran the Feature Engineer's scripts twice** in a sandbox so their evidence files were not overwritten. The sandbox is `reports/validation/rerun{1,2}/`, which symlinks to `src/` and `data/`.
  - Command: `cd reports/validation/rerunN && python -m src.features.sanity_check && python -m src.features.verify_full`
  - Both reruns match `reports/features/sanity_check.txt` and `verify_full.txt` exactly, apart from timing lines. Every number quoted in the spec reproduces, and the output is deterministic.
- **Ran my own checks:** `reports/validation/checks/gate1_checks.py`, with output in `reports/validation/gate1_checks.txt` (about 20 s, full data). These checks use a different 40k sample (seed 2024) and different folds (seed 7) from the Feature Engineer's scripts.

## Checklist results
| Check | Result | Evidence |
|---|---|---|
| Fits happen inside folds | PASS | `FeatureBuilder` is stateless. RareGrouper, Winsorizer, StandardScaler, OHE and TE are fitted inside `Pipeline.fit_transform` on the training part only. `verify_full.py` and `sanity_check.py` refit per fold and only call `transform` on the held-out part and on test. |
| Target encoding is out-of-fold | PASS | The fitted encoder has `cv=StratifiedKFold(n_splits=5, random_state=42, shuffle=True)`. The cross-fitted values differ from in-sample values (max diff 0.00623), so cross-fitting is active. Non-TE columns are identical between `fit_transform` and `transform`. |
| TE train vs held-out consistency (spec open item 1) | PASS | On the full 80/20 split, cross-fitted train AUC is 0.5156 and held-out AUC is 0.5151, with corr 0.990 between cross-fitted and full-fit encodings (C6). The spec's 0.4967 vs 0.5231 gap is a small-sample effect: at 32k rows I get 0.5112 vs 0.5135. |
| Test used in fitting | PASS | Test is never passed to `fit`. No `select_dtypes` call and no test statistics. |
| Label-permutation test | PASS | Spec: 0.5038 (tree), 0.5025 (linear), reproduced. Independent run (different sample, folds and permutation): 0.4933 (tree), 0.4963 (linear). |
| Train/test pipeline consistency | PASS | Column lists are identical across train, holdout and test. Flag prevalence is the same on train and test (e.g. `flag_tenure_gt_career` 0.00295 vs 0.00293). |
| Missing or unseen categories | PASS | An unseen department gives an all-zero one-hot row. An unseen job_role gets TE 0.1779 (the prior). Rare gender maps to `gender_Other`=1. A NaN category maps to Other. No natural `Other` level collides with the bucket. |
| Row count and ID integrity | PASS | Shapes are 559,751 / 139,938 / 299,867 × 50. `Xte.index` equals `test.index`. `sample_submission` ids equal test ids in order. Train and test ids are unique with zero overlap. `id` is excluded from the features. |
| Features unavailable at prediction time | PASS (human decision) | `last_review_score` and `performance_rating` are kept per human decision 1. All derived features use only values from the same row. |
| Spec vs code | PASS with notes | 50 / 58 columns, flag counts 2,065 / 876 / 3,342 / 17, 5,399 flagged rows, rates 0.2076 vs 0.1777, Recruiter 0.65% and gender counts all match. Exceptions are F1-4 and F1-5. |
| Reproducibility | PASS | Two full reruns are identical. `fit_transform` on the training fold is bit-identical across runs. |
| Analyst high-priority findings | PASS | Wellbeing composites (opt-in), ordinal `job_level`/`performance_rating`, consistency flags plus gap (default), tenure ratios (opt-in), TE for `job_role` with one-hot `work_mode`, gender collapse and `id` drop are all implemented. One EDA observation has no feature (F1-6). |
| Ablation claims | PASS | My independent run (C5) agrees that no group gives a measurable lift. Tree: default -0.0001 (sd 0.0005), all groups -0.0012 (sd 0.0014). Linear: default -0.0000, all +0.0001. This supports leaving `wellbeing` and `tenure_comp` off by default. |

## Findings

### F1-1 · MINOR · Calling `transform` on the fitted training data gives in-sample TE · Modeler
- **Evidence (C2):** `pipe.fit(...)` followed by `pipe.transform(train_part)` gives an in-sample `job_role` encoding with AUC 0.5176. The cross-fitted `fit_transform` gives 0.5156.
- **Why it matters:** the training matrix must come from `fit_transform`, or from wrapping the features and model in one sklearn `Pipeline`. Otherwise the TE column is mildly leaky. The effect is small here (25 levels, 560k rows), but it would inflate any "train score" used for the overfitting check at Gate 2.
- **Action:** the Modeler must get training matrices only via `fit_transform` or a wrapping `Pipeline`, and must never call `transform` on rows the pipeline was fit on.

### F1-2 · MINOR · The spec's "nested use of TE needs no extra step" is not strictly true · Modeler (and Feature Engineer, wording)
- **Evidence:** this follows from how TargetEncoder cross-fits. The TE value of an inner-training row is computed from other TE folds, and those folds include the inner-validation rows' labels. So tuning or stacking with inner CV on the outer fold's `fit_transform` output lets inner-validation labels leak into inner-training features.
- **Why it matters:** the leak is small for this column, but it biases inner-CV scores in tuning.
- **Action:** for tuning or stacking, the Modeler must put the full feature pipeline inside every inner fold, for example a `Pipeline([features, model])` passed to the search. The Feature Engineer may correct the sentence in the spec.

### F1-3 · MINOR · `src/cv.py` does not exist yet · Modeler
- **Evidence:** `ls src/cv.py` returns "No such file". `src/run_all.py` is also missing.
- **Why it matters:** all feature-level evidence so far uses ad-hoc folds. The official TE and CV interaction can only be confirmed at Gate 2.
- **Action:** the Modeler creates `src/cv.py` with stratified folds and seed 42, plus the `src.run_all` entry point. I will recheck TE behaviour under those folds at Gate 2.

### F1-4 · MINOR · The Winsorizer turns `flag_career_start_too_young` into a constant and caps `n_consistency_flags` at 2 (linear family) · Feature Engineer
- **Evidence (C3):** the clip bounds for `flag_career_start_too_young` are [0, 0], so after the linear transform it is constant (n_unique=1). This happens on both the full 80% fit and a 32k fit. `n_consistency_flags` is clipped to [0, 2].
- **Why it matters:** the spec says clipping "only guards against heavy tails". For binary and count columns it removes information. Only 17 rows are affected (0.002%), so the AUC impact is negligible. The spec statement is still inaccurate.
- **Action:** optionally exclude the binary and flag columns from the Winsorizer, or document the behaviour.

### F1-5 · MINOR · Robustness and spec wording · Feature Engineer
- **Evidence (C2, C4):**
  - The output is 44 float64 columns plus 6 int8 columns. The spec says "50 float columns".
  - A NaN in `uses_ai_tools_at_work` raises `IntCastingNaNError`.
  - A NaN in a numeric column passes through to the linear output, and LogisticRegression would fail on it.
  - A missing column raises a clear `ValueError` at fit but a bare `KeyError` at transform.
- **Why it matters:** train and test have zero missing cells, so none of this affects the competition run. These are robustness gaps and spec inaccuracies only.
- **Action:** optionally correct the wording. No code change is required for this competition.

### F1-6 · MINOR · One EDA pattern has no feature and is not listed as rejected · Feature Engineer
- **Evidence (C2):** 75,102 rows (10.7%) have `num_prior_companies == 0` but more than 1 year of pre-company tenure. Their attrition rate is 0.1571, versus 0.1804 for the other rows. The EDA reported this pattern (item 3 context). The spec neither builds a feature for it nor lists it under rejected features.
- **Why it matters:** tree models can learn it from `num_prior_companies` × `career_gap`. A linear model cannot without an explicit indicator. The likely gain is small given the other ablations, but the spec should account for it.
- **Action:** add an opt-in flag, or record the decision in the rejected-features table.

## Notes for the human (no agent action)
- `docs/DECISIONS.md` has no entries, but the spec cites three human decisions: keep the review columns, no external data, keep inconsistent rows. Logging them there is the human's call. Only external-data use is strictly required by the steering, and external data was not used.
- The opt-in groups (spec open item 2) showed no lift on two independent 40k samples. A full-data test is cheap, but it belongs to the Modeler under the official CV, not to this gate.

*Gate 1 complete. Control returns to the human.*
