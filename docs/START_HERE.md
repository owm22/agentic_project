# Start here (human checklist before running any agent)

1. [ ] Overview tab: write the final submission deadline here: ____________ ; plan to submit at least 48h earlier.
2. [x] Evaluation tab: metric confirmed as ROC AUC on predicted probabilities.
3. [ ] Data tab: download files, confirm target name `attrition`, ID column name, and column list; fix steering if it differs.
4. [ ] Download the COMPETITION files (train.csv, test.csv, sample_submission.csv) from the Data tab into data/. The 5,000-row employee_attrition_hr_2026.csv is the original source dataset and lives in data/external/.
5. [ ] Open Kiro in this folder, trust the workspace, run /model, fill `model:` in all four .kiro/agents files, and record in docs/MODEL_ASSIGNMENT.md.
6. [ ] Run /config and confirm all four agents and the steering file are loaded.
7. [ ] `git init`, first commit, create the GitHub repo (private is fine; add the instructor as a collaborator).
8. [ ] Then follow docs/RUNBOOK.md step 1.
