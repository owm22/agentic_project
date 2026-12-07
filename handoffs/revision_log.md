# Revision log (append only)

| Gate | Cycle | Issue ID | Severity | Issue (short) | Responsible agent | Resolution | Verdict after cycle |
|------|-------|----------|----------|---------------|-------------------|------------|---------------------|
| FE (Gate 1) | 1 | F1-1 | MINOR | transform() on fitted train rows gives in-sample job_role TE; use fit_transform / wrapping Pipeline | Modeler | Open (usage rule for Gate 2) | APPROVE |
| FE (Gate 1) | 1 | F1-2 | MINOR | Spec claim "nested TE needs no extra step" is inaccurate; refit pipeline inside inner folds when tuning/stacking | Modeler (FE: wording) | Open (usage rule for Gate 2) | APPROVE |
| FE (Gate 1) | 1 | F1-3 | MINOR | src/cv.py and src/run_all.py do not exist yet; TE under official folds to be rechecked at Gate 2 | Modeler | Open | APPROVE |
| FE (Gate 1) | 1 | F1-4 | MINOR | Winsorizer makes flag_career_start_too_young constant and caps n_consistency_flags at 2 (linear family) | Feature Engineer | Optional | APPROVE |
| FE (Gate 1) | 1 | F1-5 | MINOR | Spec says "50 float cols" (6 are int8); NaN in bool col raises, numeric NaN passes to linear output | Feature Engineer | Optional (no missing data in competition files) | APPROVE |
| FE (Gate 1) | 1 | F1-6 | MINOR | EDA pattern (0 prior companies, >1yr pre-tenure; 10.7% rows, rate 0.157 vs 0.180) neither featurized nor listed as rejected | Feature Engineer | Optional | APPROVE |
