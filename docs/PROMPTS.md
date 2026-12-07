# Copy-paste prompts (one fresh chat session per prompt)

How to start each session in the Kiro IDE:
1. Open the chat panel (Ctrl+Alt+B / Cmd+Opt+B) and start a NEW session.
2. Click the agent name in the chat input bar (shows "Default") and pick the custom agent listed under Workspace. Wait until it is idle before switching.
3. Paste the prompt. When done: right-click the chat tab > Export Conversation (saves .md) into transcripts/, then `git add -A && git commit`.

## 1. eda-analyst
Analyze the competition dataset in data/ per your instructions and the project steering. Use a stratified 50k-row sample for plots and slow checks, and the full data for summary statistics, the train/test drift check and univariate AUCs. Save all outputs to reports/eda/ and scripts to src/eda/. Write your handoff to handoffs/01_eda_findings.md. Stop when the handoff is written.

## 2. feature-engineer
Read handoffs/01_eda_findings.md and the steering. Build the leakage-safe, fit/transform feature pipeline in src/features/pipeline.py and document it in handoffs/02_feature_spec.md as your instructions specify. Develop on a stratified sample; verify once on the full data. Do not train final models. Stop when the handoff is written.

## 3. validator (Gate 1)
Run Gate 1 on the current feature pipeline. Read handoffs/01_eda_findings.md, handoffs/02_feature_spec.md, src/features/ and handoffs/revision_log.md. Re-run code to verify claims. Write your report to handoffs/03_validation_fe_cycle<N>.md (N from the revision log), append your findings to the revision log, give a verdict (APPROVE / REVISE / ESCALATE), and do not modify any other file. Stop afterwards.

## 3b. feature-engineer (only if verdict = REVISE)
Address every issue in handoffs/03_validation_fe_cycle<N>.md. Update the code, add a "Response to Validator" section to handoffs/02_feature_spec.md (issue | action | evidence, or a reasoned rebuttal), and append the resolution to handoffs/revision_log.md. Stop afterwards. Then re-run prompt 3 (max 2 cycles).

## 4. modeler
Read the steering, handoffs/02_feature_spec.md and the approved src/features/ pipeline. Create src/cv.py, implement at least four model families, screen on a stratified sample, tune the top 2-3 on full data with bounded budgets, log all trials to reports/models/, and write the final test predictions to submissions/submission.csv matching data/sample_submission.csv. Write handoffs/04_model_card.md. Do not submit to Kaggle. Stop afterwards.

## 5. validator (Gate 2)
Run Gate 2. Read handoffs/04_model_card.md, src/, reports/models/, submissions/ and handoffs/revision_log.md. Independently compute the naive baseline and the logistic-regression baseline on the same folds, recompute the reported CV AUC, run the shuffled-target test, and check the submission file. Write handoffs/05_validation_model_cycle<N>.md, append to the revision log, give a verdict, and modify nothing else. Stop afterwards.

## 5b. modeler (only if verdict = REVISE)
Address every issue in handoffs/05_validation_model_cycle<N>.md. Update code and results, add a "Response to Validator" section to handoffs/04_model_card.md, append the resolution to handoffs/revision_log.md. Stop afterwards. Then re-run prompt 5 (max 2 cycles).

## 6. You
Read all handoffs, decide, submit submissions/submission.csv on Kaggle, screenshot the result into evidence/, then write the report from docs/REPORT_SKELETON.md.
