# Runbook: how to drive the pipeline (human = orchestrator)

Run each agent in its **own fresh chat session** so each transcript is clean and context stays small (credits!).
Before you start: open /model, choose models per the table in docs/MODEL_ASSIGNMENT.md, and set each agent's `model:` in .kiro/agents/*.md. Check /config that all four agents load. If Kiro asks you to trust the workspace, trust it, otherwise custom agents and steering will not load.

| Step | Agent | Your prompt (adapt) | Output to check |
|------|-------|--------------------|-----------------|
| 0 | none | Fill placeholders in steering/project.md. Download data. | data/ present |
| 1 | eda-analyst | "Analyze the dataset per your instructions and write your handoff." | handoffs/01, reports/eda/ |
| 2 | **you** | Read 01 critically. Note in docs/DECISIONS.md what you agree/disagree with. | |
| 3 | feature-engineer | "Read handoffs/01_eda_findings.md and build the feature pipeline." | handoffs/02, src/features/ |
| 4 | validator (Gate 1) | "Run Gate 1 on the current feature pipeline." | handoffs/03_..._cycle1.md |
| 5 | feature-engineer | If REVISE: "Address handoffs/03_validation_fe_cycleN.md." then re-run step 4. Max 2 cycles. | updated 02 |
| 6 | modeler | "Using the approved feature pipeline, build and tune models and write the submission." | handoffs/04, submissions/ |
| 7 | validator (Gate 2) | "Run Gate 2." | handoffs/05_..._cycle1.md |
| 8 | modeler | If REVISE: "Address handoffs/05_validation_model_cycleN.md." then re-run step 7. Max 2 cycles. | |
| 9 | **you** | Submit to Kaggle, screenshot into evidence/, write the report. | |

## Evidence habits (do these continuously, not at the end)
- **Transcripts:** after every session, export or copy the chat into `transcripts/<NN>_<agent>_<cycle>.md`. Check Kiro's docs for its chat export option; if none, copy-paste. Include revision cycles.
- **Validator "critique only" proof:** after each Validator session run `git status` / `git diff --name-only`. Only `handoffs/03_*`, `handoffs/05_*`, `reports/validation/`, and `handoffs/revision_log.md` may have changed. Save the output to `evidence/validator_diff_<gate>_<cycle>.txt`. Commit after every agent session so history proves who changed what.
- **Disagreements:** whenever you override an agent or two agents disagree, add an entry to docs/DECISIONS.md (what, why, who was right in hindsight). This is your best report material for the "Agent Process Reflection".
- **Kaggle proof:** screenshot of submission + score into `evidence/`.
