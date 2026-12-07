# Revision log (append only)

| Gate | Cycle | Issue ID | Severity | Issue (short) | Responsible agent | Resolution | Verdict after cycle |
|------|-------|----------|----------|---------------|-------------------|------------|---------------------|
| FE (Gate 1) | 1 | F1-1 | MINOR | transform() on fitted train rows gives in-sample job_role TE; use fit_transform / wrapping Pipeline | Modeler | Open (usage rule for Gate 2) | APPROVE |
| FE (Gate 1) | 1 | F1-2 | MINOR | Spec claim "nested TE needs no extra step" is inaccurate; refit pipeline inside inner folds when tuning/stacking | Modeler (FE: wording) | Open (usage rule for Gate 2) | APPROVE |
| FE (Gate 1) | 1 | F1-3 | MINOR | src/cv.py and src/run_all.py do not exist yet; TE under official folds to be rechecked at Gate 2 | Modeler | Open | APPROVE |
| FE (Gate 1) | 1 | F1-4 | MINOR | Winsorizer makes flag_career_start_too_young constant and caps n_consistency_flags at 2 (linear family) | Feature Engineer | Optional | APPROVE |
| FE (Gate 1) | 1 | F1-5 | MINOR | Spec says "50 float cols" (6 are int8); NaN in bool col raises, numeric NaN passes to linear output | Feature Engineer | Optional (no missing data in competition files) | APPROVE |
| FE (Gate 1) | 1 | F1-6 | MINOR | EDA pattern (0 prior companies, >1yr pre-tenure; 10.7% rows, rate 0.157 vs 0.180) neither featurized nor listed as rejected | Feature Engineer | Optional | APPROVE |
| Model (Gate 2) | 1 | M2-1 | MINOR | HGB hits max_iter=400 cap (n_iter_=400, early stopping never triggers); possible underfit | Modeler | Optional | APPROVE |
| Model (Gate 2) | 1 | M2-2 | MINOR | Final weighted blend run not in any saved log (log_main ends at stalled equal blend); end-to-end run_all not re-run after fix. Numbers reproduce exactly. | Modeler | Open (documentation) | APPROVE |
| Model (Gate 2) | 1 | M2-3 | MINOR | Model card says blend gain is "inside fold noise"/"slightly optimistic"; paired gain is 5/5 folds (+0.000096 ± 0.000021), nested-weight optimism 8e-7 | Modeler | Open (wording) | APPROVE |
| Model (Gate 2) | 1 | M2-4 | MINOR | FE pipeline adds ~0 for LR: logreg_baseline 0.831081 vs validator raw-column LR 0.831049 | Feature Engineer / Modeler | Info only | APPROVE |
| Model (Gate 2) | 1 | M2-5 | MINOR | Naive baseline not script-computed by Modeler | Validator | Closed: 0.5000 on all 5 folds (reports/validation/gate2_checks.log) | APPROVE |
| FE (Gate 1) | 1 | F1-1, F1-2, F1-3 | MINOR | Carry-overs rechecked at Gate 2 | Modeler | Resolved: Pipeline wrapping, OOF-only blend, permutation AUC ~0.5 under official folds | APPROVE |
