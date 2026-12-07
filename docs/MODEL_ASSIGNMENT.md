# Model assignment (fill in after checking /model in Kiro)

Rule: Validator model != Modeler model. Ideally a different model family; if Kiro only offers one family, use clearly different models/sizes and say so in the report.

| Agent | Model | Why this model for this role | Approx. credit cost observed |
|-------|-------|------------------------------|------------------------------|
| eda-analyst | | cheaper/faster is fine; mostly profiling code | |
| feature-engineer | | needs careful leakage reasoning | |
| modeler | | | |
| validator | | different from modeler; strongest reasoning you can afford | |

Record anything you notice about how models behaved in each role (verbosity, hallucinated numbers, missed leakage, defensive vs. agreeable in revisions). This feeds the reflection section.
