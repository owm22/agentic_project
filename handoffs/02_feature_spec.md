# 02 — Feature Spec (S6E12 Employee Attrition)
Feature Engineer handoff for the Validator, then the Modeler. Seed = 42. Source of truth is `src/features/pipeline.py`.
Evidence files: `reports/features/sanity_check.txt` (40k stratified sample, 5-fold, pipeline refit per fold) and `reports/features/verify_full.txt` (one full-data run). No public Kaggle material was used. The external 5,000-row dataset was not used.

Human decisions applied: (1) keep `last_review_score` and `performance_rating`; (2) no external data for training; (3) keep logically inconsistent rows and add consistency flags.

## Pipeline overview
`build_pipeline(family, groups)` returns a scikit-learn `Pipeline` with pandas output:

1. **`FeatureBuilder`** (stateless). Selects the 27 raw feature columns by name (`id` and `attrition` are ignored). Casts numerics to float64, `uses_ai_tools_at_work` to 0/1 (handles bool or "True"/"False" strings), and string categoricals (pandas 3 `str` dtype) to `object`. Adds the derived feature groups.
2. **`ColumnTransformer`**:
   - numeric + derived + bool: `family="tree"` passes through unchanged. `family="linear"` applies `Winsorizer` (clip to the 0.1% and 99.9% quantiles of the training fold) then `StandardScaler`.
   - `gender, marital_status, education_level, department, work_mode`: `RareGrouper(min_frac=0.01)` then `OneHotEncoder(handle_unknown="ignore")`.
   - `job_role` (25 levels): `RareGrouper(min_frac=0.001)` then sklearn `TargetEncoder` (binary, 5-fold cross-fitting, smoothing "auto", seeded `StratifiedKFold`).

Output with the default groups: 50 float columns (58 with all groups). Column names are stable across fit/transform. No NaN or inf was found on full train or test.

Parameters:
- `family`: `"tree"` for HistGB, RF and ExtraTrees. `"linear"` for logistic regression, kNN and MLP.
- `groups`: default `("consistency",)`. Pass `ALL_GROUPS` to add the opt-in groups.

## Feature groups table
| Group | Columns | What it is | Why (EDA evidence) | Leakage safety |
|---|---|---|---|---|
| Raw numerics (20) | the 20 expected numeric columns | Passed through. Scaled and clipped only for `family="linear"`. | Wellbeing block carries most signal: engagement 0.779, burnout 0.778 AUC (`univariate_auc.csv`). `job_level` and `performance_rating` are monotone (rank-corr -1.0), so kept as ordinal integers. | Row-wise. Scaler and clip bounds are fit on the training fold only. |
| Boolean | `uses_ai_tools_at_work` | 0/1 integer | EDA AUC 0.5013 (no signal). Kept because it is cheap and trees can ignore it. | Row-wise. |
| One-hot categoricals | `gender`, `marital_status`, `education_level`, `department`, `work_mode` | One-hot. Levels under 1% of the training fold (and unseen levels) become `Other`. | `work_mode` AUC 0.579 (level-dependent). `Non-binary` and `Prefer not to say` are about 0.9% combined (EDA item 6), so they collapse to `Other`. `education_level` is treated as nominal because attrition is flat across it (0.181 to 0.175). | Rare-level sets learned on the training fold only. Unseen levels go to `Other` or all-zero. |
| Target-encoded categorical | `job_role` | Smoothed mean attrition per role. Cross-fitted (5 folds) inside `fit_transform`. `transform` uses a full-training-fold fit. | 25 levels, so one-hot is wide. EDA mean-encoding AUC 0.517. | Target-dependent, so out-of-fold only. See Leakage controls. |
| **`consistency`** (default on) | `flag_tenure_gt_career`, `flag_promo_gt_tenure`, `flag_prior_no_pretenure`, `flag_career_start_too_young`, `n_consistency_flags`, `career_gap` (= total_working_years - years_at_company), `age_at_hire` (= age - years_at_company) | Binary flags for the generator's logic violations, their count, and two signed career-stage differences. | Human decision 3 and EDA item 3. Flag counts match the EDA exactly: 2,065 / 876 / 3,342 / 17 (`verify_full.txt`). The 5,399 rows with at least one flag attrite at 0.2076 vs 0.1777 for the rest. | Row-wise arithmetic on a single row. No fitted state. |
| `wellbeing` (opt-in) | `burnout_minus_engagement`, `wellbeing_index`, `burnout_over_support`, `overtime_x_burnout` | Composites and interactions of the high-signal block. | EDA item 1. | Row-wise. |
| `tenure_comp` (opt-in) | `promo_stall_ratio`, `income_per_level`, `income_per_career_year`, `tenure_frac` | Ratios that separate the correlated seniority block. | EDA item 4 (correlations up to 0.82). | Row-wise. Denominators use +1 or clip(lower=1), so there are no divide-by-zero values. |

**Evidence on the derived groups** (`sanity_check.txt`, 40k rows, 5-fold, paired AUC difference vs raw-only base, fold sd about 0.001):
- HistGB: `consistency` -0.0002, `wellbeing` -0.0005, `tenure_comp` +0.0002, all groups -0.0005.
- Logistic regression: all groups +0.0001 or less.

No derived group shows a measurable gain on the sample. `consistency` stays on by default because the human asked for it and it is harmless. `wellbeing` and `tenure_comp` are off by default and available via `groups=ALL_GROUPS`. The sample is 40k rows, so a gain below about 0.001 AUC could still appear on the full 700k. This is left for the Modeler to test with the official CV.

## Cleaning decisions
- **Missing values:** none in train or test (EDA), so there is no imputer. The pipeline raises a `ValueError` if a required column is absent. Rare or unseen categories are handled by `RareGrouper` and `OneHotEncoder(handle_unknown="ignore")`.
- **Logically inconsistent rows:** kept and flagged (decision 3). No rows are dropped.
- **Outliers:** no clipping for tree models. For the linear family, each numeric column (including derived ones) is clipped to the training-fold 0.1% / 99.9% quantiles before scaling. EDA found no out-of-range values, so this only guards against heavy tails.
- **Rare categories:** gender levels under 1% collapse to `Other`. `job_role` uses a 0.1% threshold, and no role comes close (the smallest, Recruiter, is about 0.6%).
- **Ordinal vs nominal:** `job_level`, `performance_rating` and `stock_option_level` stay as integers. `education_level` is one-hot.
- **Scaling:** linear family only.
- **Dtype handling (pandas 3):** columns are selected by name, never by `select_dtypes("object")`. String columns are cast to `object` inside `FeatureBuilder`. Verified on the full data (gender loads as `str`, the boolean as `bool`).
- **`id`:** dropped (corr with target -0.0008).
- **Processed data:** no matrices are written to `data/processed/`. Every fitted step (rare levels, TE, scaling, clip bounds) must be refit per CV fold. A saved full-train matrix would bake in fitted state. Anyone who needs features calls the pipeline.

## Leakage controls
- Every fitted step is inside the pipeline and fit on the training fold only. The pipeline is meant to be called as `fit_transform(X_train_fold, y_train_fold)` then `transform(X_valid_fold)`. In `verify_full.py` the test set is only transformed, never fit on.
- **Target encoding (`job_role`)**: sklearn `TargetEncoder.fit_transform` cross-fits, so each training row is encoded from other rows' labels. `transform` on new data uses the full training-fold statistics. Check (`sanity_check.txt`, fold 1): training-fold AUC of the cross-fitted encoding 0.4967, versus 0.5172 for a naive in-sample role mean. The cross-fitting removes the in-sample inflation. Held-out AUC 0.5231.
- **Label-permutation test:** with shuffled labels and all groups on, CV AUC is 0.5038 (tree) and 0.5025 (linear). Nothing in the pipeline leaks labels into features.
- **Nested use of TE:** the Modeler fits the pipeline inside each outer fold. If the Modeler stacks or tunes on the pipeline's training-fold output, the TE column is already cross-fitted, so no extra step is needed.
- **Derived features** use only values from the same row. No group statistics, no test statistics.
- **`last_review_score` and `performance_rating`:** kept per decision 1. If a review happens after the attrition decision in the real process they would leak, but the human has judged them available.
- **Folds:** `src/cv.py` did not exist during this work. The sanity script uses its own `StratifiedKFold(5, seed 42)`, which is not the official CV.

## Features rejected and why
| Candidate | Decision | Reason |
|---|---|---|
| `id` or any id-derived feature | Rejected | corr -0.0008, flat rate across id deciles. |
| Ordinal encoding of `education_level` | Rejected | Attrition is flat across the order (AUC 0.503). One-hot used instead. |
| Dropping `uses_ai_tools_at_work` and gender columns | Not applied | Dropping them changed AUC by -0.0004 (noise). Kept because the cost is nil. Modeler may drop them for linear models. |
| Dropping `job_role` TE | Not applied | Change is -0.0001 vs the all-groups run (noise). Kept as the only way to use the 25-level role. |
| `wellbeing` and `tenure_comp` as defaults | Off by default | No measurable lift on the 40k sample (see above). Still available. |
| Resampling or class weights | Not done | Imbalance is moderate (17.8%) and the metric is AUC. This belongs to the Modeler. |
| Saving processed matrices | Not done | See Cleaning decisions. |
| Feature selection | Not done | Would need to run inside folds. The Modeler can drop columns after `transform`. |

Observation for the Modeler (not a modeling result): on the sample, logistic regression (0.8268) matched or beat HistGB (0.8247) on raw features, which suggests the signal is mostly additive. This comes from one small, untuned run.

## How to run
```bash
source .venv/bin/activate
python -m src.features.sanity_check   # sample ablation + leakage checks -> reports/features/sanity_check.txt (~20s)
python -m src.features.verify_full    # full-data pipeline verification  -> reports/features/verify_full.txt (~20s)
```
Use in code, inside each CV fold:
```python
from src.features.pipeline import build_pipeline, ALL_GROUPS
pipe = build_pipeline(family="tree")            # or "linear"; groups=ALL_GROUPS to add opt-in groups
Xtr = pipe.fit_transform(train_fold_df, y_train_fold)   # y is 0/1
Xva = pipe.transform(valid_fold_df)             # same for test
```
Input is the raw frame from `data/train.csv` or `data/test.csv`. The `attrition` and `id` columns may be present. `y` must be encoded Yes=1, No=0 by the caller. Wrap it in `sklearn.pipeline.Pipeline([("features", pipe), ("model", ...)])` to refit it automatically in `cross_val_score`.

Full-data verification (`verify_full.txt`): fit on 80% of train, transformed the 20% holdout and the full test set. Output shapes (559,751 / 139,938 / 299,867 rows × 50 columns), column parity, zero NaN or inf and determinism all pass for both families. A single smoke fit gave holdout AUC 0.8350 (HistGB) and 0.8314 (logistic). Those two numbers only show the matrices are usable. They are not tuned or official scores.

Open items for the Validator:
- Confirm the TE cross-fitting behavior under the Modeler's CV once `src/cv.py` exists.
- Decide whether the opt-in groups deserve a full-data test.

*Handoff complete. Stopping here; I am not starting modeling.*
