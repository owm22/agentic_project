---
inclusion: always
---
# Project steering: ISM 5136 multi-agent Kaggle pipeline

Competition: Kaggle Playground Series S6E12, Predicting Employee Attrition
URL: https://www.kaggle.com/competitions/playground-series-s6e12
Task: binary classification   Metric: ROC AUC between predicted probability and observed target (confirmed on the Evaluation tab)
Target column: attrition (Yes/No in train; encode Yes=1, No=0)   ID column: id (confirm against data/train.csv)
Submission: one row per test id with a predicted PROBABILITY of attrition (not a 0/1 label). Match data/sample_submission.csv exactly (column names, row count, order).
Data: data/train.csv, data/test.csv (never modify raw files; write derived data to data/processed/)

## Ground rules (all agents)
- Reproducibility: global seed = 42, set in every script. One entry point: `python -m src.run_all`.
- Validation: the CV scheme is fixed in `src/cv.py` once the Modeler creates it. Nobody changes the folds afterwards without logging it in handoffs/revision_log.md.
- Leakage: every fit (imputers, encoders, scalers, target encoding, selection) happens inside CV folds, never on train+test or on the full train set before splitting.
- Originality: do NOT search for, open, or copy public Kaggle notebooks or write-ups for this competition. Work from the data and standard library documentation.
- Honesty: never fabricate scores. Any number reported must come from a script run whose output is saved under reports/.
- Stay in your lane: write only inside the directories your agent definition lists.

## Handoff protocol
Each agent ends its work by writing its handoff file (see agent definition) and stopping. It does not start the next agent's work.
Files: handoffs/01_eda_findings.md, 02_feature_spec.md, 03_validation_fe_cycle<N>.md, 04_model_card.md, 05_validation_model_cycle<N>.md, revision_log.md.

## Revision limits
- Max 2 revision cycles per validation gate. If issues remain after cycle 2, the Validator writes an "UNRESOLVED" section and the human decides.
- Every cycle is logged in handoffs/revision_log.md (cycle number, gate, issue, severity, responsible agent, resolution).

## Credit discipline
- Prefer sampling (e.g. 20-50k rows) for exploration and early experiments; run full data only for final candidates.
- Keep outputs concise; do not paste large dataframes into chat, write them to reports/.

## Competition specifics (verify against the Data tab; trust the files over this list)
- Synthetic data generated from a real HR dataset; roughly 700k train rows, 300k test rows.
- Expected numeric columns: age, job_level, monthly_income, stock_option_level, salary_hike_pct, years_at_company, total_working_years, years_since_promotion, num_prior_companies, commute_minutes, overtime_hours_per_week, business_travel_days_per_year, training_hours, manager_support_score, burnout_score, engagement_score, work_life_balance_score, performance_rating, last_review_score, perceived_ai_job_risk.
- Expected categorical columns: gender, marital_status, education_level, department, job_role, work_mode, uses_ai_tools_at_work (boolean).
- Because the metric is ROC AUC, only the ranking of predictions matters. Calibration is irrelevant for the score, but predictions must still lie in [0, 1].
- Compute budget: develop on a stratified sample (20-50k rows); run full data only for final candidates. Set explicit time limits on every tuning run.

## Files and external data
- Competition files go in data/: train.csv, test.csv, sample_submission.csv. Test ids are expected to be contiguous and to follow the train ids; check whether id carries any signal.
- data/external/employee_attrition_hr_2026.csv is the ORIGINAL 5,000-row source dataset (id column is employee_id, not id). It is NOT the competition train set.
- Agents may use it ONLY for comparison in EDA (e.g. distribution differences vs the synthetic train) unless the human explicitly approves using it for training. Any such use must be logged in docs/DECISIONS.md and the validator must check it for leakage and distribution shift.

## Python environment
- Use the project virtualenv at .venv/ (activate with: source .venv/bin/activate). Record dependencies in requirements.txt and install them there, never globally.

- LightGBM and XGBoost are NOT available (no libomp). Use sklearn's HistGradientBoostingClassifier as the gradient-boosting model; also use logistic regression, random forest / extra trees and one more family.
