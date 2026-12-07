# 01 — EDA Findings (S6E12 Employee Attrition)

Exploratory Analyst handoff for the Feature Engineer. Every claim cites the script in `src/eda/`
and the output file in `reports/eda/` that produced it. All analysis is my own; no public Kaggle
material was consulted. Seed = 42 throughout.

Scripts: `src/eda/common.py` (shared loaders), `01_summary.py`, `02_quality_checks.py`,
`03_drift.py`, `04_plots.py`. Reproduce by running each from the workspace root with the `.venv`
active (e.g. `source .venv/bin/activate && python src/eda/01_summary.py`).

---

## Dataset summary
Source: `01_summary.py` → `reports/eda/01_summary.txt`.

- **Shape**: train 699,689 × 29, test 299,867 × 28. Test lacks only `attrition`.
- **Memory**: train 196.2 MB, test 81.0 MB (deep). Fits in RAM; no need to downcast for EDA, but
  the Feature Engineer may downcast int64→int32 and float64→float32 to halve it.
- **Dtypes**: 20 numeric feature columns + 5 string categoricals (`gender`, `marital_status`,
  `education_level`, `department`, `job_role`, `work_mode`) + 1 bool (`uses_ai_tools_at_work`).
  `attrition` is `Yes/No`; `common.load_train` encodes **Yes=1, No=0**.
- **IDs**: `id` is unique in both files, contiguous. Train = 0..699,688; test = 699,689..999,555.
  Zero overlap. Test ids continue immediately after train.
- **Duplicates**: 0 exact duplicate rows, 0 duplicate rows on features alone, 0 feature-groups
  with conflicting labels → **label-noise lower bound = 0.000%**. The synthetic generator produced
  no repeated feature vectors.
- **Missingness**: **none** anywhere — 0 missing cells in train and test
  (`reports/eda/missingness.csv`). No imputation needed; missingness-vs-target analysis is N/A.

## Target
Source: `01_summary.py` → `reports/eda/01_summary.txt`; `04_plots.py` → `target_distribution.png`.

- Counts: {0: 575,202, 1: 124,487}. **Attrition rate P(y=1) = 0.17792** (17.79%).
- Moderate class imbalance (~1:4.6). Not severe enough to require resampling, but use
  **stratified** folds and AUC/PR-aware evaluation.
- **Metric is ROC AUC**, so only prediction ranking matters; calibration does not affect the score
  (predictions must still lie in [0,1]). A **constant predictor scores ROC AUC = 0.5 by
  definition** (verified). Its log-loss is 0.4682.
- `data/sample_submission.csv` uses the constant 0.17791761… = the exact train attrition rate. Any
  real model must beat 0.5 AUC; univariate signal below already clears that comfortably.

## Data quality issues
Source: `02_quality_checks.py` → `reports/eda/02_quality_checks.txt`.

- **No missing values, no duplicates, no negative values** in any numeric column.
- **Score columns are in range**: `manager_support_score`, `burnout_score`, `engagement_score`,
  `perceived_ai_job_risk`, `last_review_score` all within ~1–10; `work_life_balance_score` 1.0–9.9.
  `performance_rating` ∈ {2,3,4,5} (no 1s present). `salary_hike_pct` 0.0–22.6. Nothing out of bounds.
- **Synthetic logical-consistency violations (small but present)** — the generator does not enforce
  cross-field logic:
  - `years_at_company > total_working_years`: **2,065 rows (0.295%)**, min gap −6.7 yrs.
  - `years_since_promotion > years_at_company`: **876 rows (0.125%)**.
  - `total_working_years > age` (impossible): 0 rows; `> age−14`: 17 rows (0.002%).
  - `num_prior_companies > 0` but no pre-company tenure (`total_working_years − years_at_company ≤ 0`):
    **3,342 rows (0.478%)**.
  - `num_prior_companies == 0` but >1 yr pre-company tenure: **75,102 rows (10.73%)** — common, so
    `num_prior_companies` likely does not count every prior employer; do not treat it as exact.
  These are data artifacts, not errors to drop. They motivate **consistency-flag features** (see below).
- **High-cardinality / rare-category notes** (`02_quality_checks.txt`, cardinality section + value
  counts I pulled inline): `job_role` has **25 levels** (highest). `gender` has **4 levels** with two
  rare ones — `Non-binary` (3,215) and `Prefer not to say` (3,074), ~0.9% combined. `marital_status`
  3, `work_mode` 3, `department` 8, `education_level` 4.

## Key signals
Source: univariate AUC in `02_quality_checks.py` → `reports/eda/univariate_auc.csv`;
shapes in `04_plots.py` → `numeric_rate_by_decile.png`, `categorical_rate.png`, `numeric_by_class.png`.

Univariate AUC ranks each feature's standalone signal (numeric = raw value; bool = 0/1; categoricals
= full-train target-mean encoding). **Caveat**: the categorical mean-encoding AUCs are computed on
the same data used to encode, so they are slightly optimistic — treat them as a *relative* ranking,
not as achievable CV scores. Top of `univariate_auc.csv`:

| rank | feature | type | AUC(abs) | direction (from decile plot) |
|---|---|---|---|---|
| 1 | engagement_score | numeric | **0.779** | ↓ higher engagement → less attrition |
| 2 | burnout_score | numeric | **0.778** | ↑ higher burnout → more attrition |
| 3 | manager_support_score | numeric | 0.714 | ↓ |
| 4 | work_life_balance_score | numeric | 0.681 | ↓ |
| 5 | overtime_hours_per_week | numeric | 0.664 | ↑ |
| 6 | performance_rating | numeric | 0.625 | ↓ (strong, monotone) |
| 7 | salary_hike_pct | numeric | 0.623 | ↓ |
| 8 | years_since_promotion | numeric | 0.586 | ↑ (U-ish, mostly ↑) |
| 9 | work_mode | cat | 0.579 | level-dependent |
| 10 | perceived_ai_job_risk | numeric | 0.579 | ↑ |
| 11 | commute_minutes | numeric | 0.573 | ↑ |
| 12 | last_review_score | numeric | 0.565 | ↓ |

- **Two dominant drivers**: `engagement_score` and `burnout_score` each ≈0.78 AUC alone. The
  wellbeing block (engagement, burnout, manager_support, WLB, overtime) carries most of the signal.
- **`performance_rating` is strongly monotone**: attrition 2→0.411, 3→0.261, 4→0.123, 5→0.056
  (rank-corr −1.000). Big effect despite only 4 levels.
- **`job_level` monotone**: 1→0.214 down to 5→0.142 (rank-corr −1.000).
- **Weak/near-noise features** (AUC ≤ 0.51): `stock_option_level` (U-shaped, non-monotone, weak),
  `business_travel_days_per_year`, `marital_status`, `education_level`, `gender`,
  `uses_ai_tools_at_work` (AUC 0.5013 — essentially no signal), `training_hours`.

**Ordinal vs nominal decisions (justified):**
- `job_level` (1–5): **ordinal** — monotone attrition (rank-corr −1.000). Keep as integer; also a
  candidate for monotone-constraint models.
- `performance_rating` (2–5): **ordinal** — strongly monotone (rank-corr −1.000). Keep as integer.
- `stock_option_level` (0–3): **ordinal but weak and non-monotone** (rates 0.185/0.176/0.169/0.172,
  rank-corr −0.800, U-shape in decile plot). Keep integer; low expected value. One-hot is an option
  given the non-monotonicity, but signal is marginal either way.
- `education_level` (HS/Bachelors/Masters/PhD): has a natural order, but attrition is **flat** across
  it (0.181/0.179/0.176/0.175, AUC 0.503). Treat as **nominal** (or drop); ordering buys nothing.
- `uses_ai_tools_at_work` (bool): **binary 0/1**, but **no signal** (0.1773 vs 0.1789, AUC 0.5013).
  Keep as a 0/1 feature; expect near-zero importance.
- `gender`, `marital_status`, `department`, `job_role`, `work_mode`: **nominal**. `job_role`
  (25 levels) and `work_mode` carry the most categorical signal; target/ordinal-encode inside folds.

## Drift / leakage risks
Source: `03_drift.py` → `reports/eda/03_drift.txt`; `01_summary.py` for id checks.

- **Train/test split is random, not shifted.** Adversarial validation (HistGBM, 5-fold OOF, 60k per
  side) gives **AUC = 0.4993** — the classifier cannot distinguish train from test.
- Per-feature shift confirms it: every numeric feature's |mean difference|/std < **0.004**; every
  categorical max level-frequency difference < **0.0015**. No feature drifts. CV on train should
  transfer to the public/private test cleanly.
- **No `id` leakage**: corr(id, target) = **−0.00077**; attrition rate is flat across id deciles
  (0.175–0.180). `id` carries no signal — exclude it from features.
- **No obvious target leakage**: no feature is a near-copy of the target; the two strongest
  (engagement/burnout scores) are plausible pre-outcome survey measures, available at prediction
  time. `last_review_score` and `performance_rating` are review-cycle outputs — plausibly available
  before an attrition decision, so I flag them as *watch items* rather than leaks. **Open question
  for the human below.**
- **Original source dataset comparison** (`data/external/employee_attrition_hr_2026.csv`, 5,000 rows,
  EDA comparison only — NOT used for training): same attrition rate (0.179 vs 0.178) but the original
  has **wider spreads** on most numerics (e.g. `overtime_hours_per_week` std 4.47 vs 3.55, `age` std
  8.23 vs 7.55) and slightly higher means for burnout/years_since_promotion. The synthetic generator
  compressed variance and recentered a few fields. Any decision to use the original for training must
  be logged in `docs/DECISIONS.md` and leakage-checked per project rules — I did **not** use it.

## Redundancy / correlations
Source: `04_plots.py` → `reports/eda/correlation_heatmap.png`, `high_corr_pairs.csv` (50k sample).

Two correlated blocks (|r| ≥ 0.5):
- **Seniority/tenure block**: `age`, `job_level`, `monthly_income`, `years_at_company`,
  `total_working_years` are mutually correlated; strongest `years_at_company`↔`total_working_years`
  **0.82**, `age`↔`total_working_years` 0.77, `job_level`↔`monthly_income` 0.76. Expect redundancy;
  linear models will need regularization or a reduced subset. Tree models handle it fine.
- **Wellbeing block**: `overtime_hours_per_week`↔`work_life_balance_score` **−0.62**,
  `burnout_score`↔`work_life_balance_score` −0.59, `burnout_score`↔`engagement_score` −0.59,
  `manager_support_score`↔`engagement_score` 0.66. These are the high-signal features, so keep them,
  but a single composite could capture much of the block for linear models.

## Recommended feature ideas (ranked, with evidence)
For the Feature Engineer. Rank = expected payoff given the evidence. All encoders/target-stats must
be fit **inside CV folds** (project leakage rule).

1. **Use the wellbeing scores directly and build interactions/composites.** Evidence: engagement
   0.779 and burnout 0.778 univariate AUC (`univariate_auc.csv`); clean monotone decile curves
   (`numeric_rate_by_decile.png`). Candidates: `burnout − engagement`, `burnout/manager_support`,
   `overtime × burnout`. High payoff.
2. **Keep `performance_rating` and `job_level` as ordinal integers.** Evidence: rank-corr −1.000 each,
   performance_rating spans 0.41→0.06 attrition (`02_quality_checks.txt`). High payoff, low cost.
3. **Consistency-flag features from the synthetic logic violations.** Evidence: 0.295% rows have
   `years_at_company > total_working_years`, 0.478% have prior companies with no pre-company tenure
   (`02_quality_checks.txt`). Add binary flags + the signed gap `total_working_years − years_at_company`.
   Medium payoff; cheap, and the gap encodes career-stage info the raw tenure fields split across.
4. **Ratio/derived tenure features** to disentangle the correlated seniority block: e.g.
   `years_since_promotion / (years_at_company+1)`, `monthly_income / job_level`,
   `years_at_company / total_working_years`. Evidence: block correlations up to 0.82
   (`high_corr_pairs.csv`); ratios reduce collinearity and may expose stall/stagnation signal
   (`years_since_promotion` AUC 0.586, ↑ in deciles). Medium payoff.
5. **Fold-safe target or ordinal encoding for `job_role` (25 levels) and `work_mode`.** Evidence:
   work_mode mean-enc AUC 0.579, job_role 0.517 (`univariate_auc.csv`). Medium payoff; one-hot for
   `department`/`work_mode`, target-encode `job_role`.
6. **Collapse rare `gender` levels** (`Non-binary`+`Prefer not to say`, ~0.9%) into an "Other"
   bucket. Evidence: value counts above. Low payoff (gender AUC 0.503) but avoids noisy sparse dummies.
7. **Low priority / likely droppable**: `uses_ai_tools_at_work` (AUC 0.5013), `education_level`
   (0.503), `gender` (0.503), `stock_option_level` (weak, non-monotone), `training_hours`,
   `business_travel_days_per_year`. Keep for tree models (cheap), consider dropping for linear ones.
8. **Do not feature-engineer `id`.** No signal (corr −0.0008). Drop from the model matrix.

## Open questions for the human
1. **Is `last_review_score` / `performance_rating` available before the attrition decision?** Both
   are review-cycle outputs and strong predictors (AUC 0.565 / 0.625). If a review happens *after*
   notice is given in the real HR process, they would be leakage. For a synthetic Playground task
   they are almost certainly fair game, but confirm so the Feature Engineer knows whether to keep them.
2. **May the Feature Engineer use the 5,000-row original dataset for training (not just EDA)?** It
   shares the attrition rate but has wider variance. Project rules require your explicit approval,
   a `docs/DECISIONS.md` entry, and a Validator leakage/shift check. Default assumption: **EDA only**.
3. **Treatment of the ~0.3–0.5% logically-inconsistent synthetic rows** — keep as-is with flags
   (my recommendation), or have the human confirm they should not be dropped.

---
*Handoff complete. Stopping here per role scope; I am not starting feature engineering.*
