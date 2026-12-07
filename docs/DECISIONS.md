# Decision log (human-authored)

| # | Date | Stage | What the agent(s) did / disagreed on | My decision | Why | Hindsight |
|---|------|-------|---------------------------------------|-------------|-----|-----------|
| 1 | 2026-12-06 | Feature engineering | Analyst flagged last_review_score and performance_rating as possibly unavailable at prediction time. | Keep both. | They are strong, legitimate competition features. | In a real deployment they may not exist when attrition risk is assessed, so I would evaluate this separately. |
| 2 | 2026-12-06 | Data | The 5,000-row original dataset was available. | Do not train on it; EDA comparison only. | Keeps the work on the competition data and avoids distribution-shift or leakage questions. | No evidence it was needed; CV and leaderboard agree. |
| 3 | 2026-12-06 | Feature engineering | Analyst found logically inconsistent rows (2,065 / 876 / 3,342 / 17). | Keep the rows and add consistency-flag features. | The same inconsistencies appear in test at the same rate, so removing rows would not match the data scored. | Flags gave little lift on their own but did no harm. |
