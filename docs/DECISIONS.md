# MortgageLens — Decision Log

Every significant decision Daniel approved (see `RULES.md` rule 0). Newest at the bottom. Code that implements a decision cites its ID, e.g. `# Decision D-003`.

Status: `Approved`, `Rejected`, `Superseded by D-xxx`.

| ID | Date | Area | Decision | Options considered | Why | Status |
|---|---|---|---|---|---|---|
| D-001 | 2026-12-12 | Project | Build MortgageLens on HMDA 2018–2025 public loan-level data | FixTime (NYC 311), GridCast (EIA), T-Late (MBTA), FlightRisk, ComplaintRadar | Clearest product to Daniel; 13.5M records in 2025, no API key; strong fit for finance roles | Approved |
| D-002 | 2026-12-12 | Modeling | Target is `denied` (1 if `action_taken` = 3, 0 if 1 or 2); drop codes 4–8; the app shows approval odds as 1 − p(denied) | `denied` vs `approved` as the positive class | Claude's recommendation, approved by Daniel: making the rare class (~23% denials) positive matches the BA 810 labs' convention for precision, recall and PR-AUC; codes 4–8 have no lender decision on a complete application | Approved |
| D-003 | 2026-12-12 | Features / Fairness | Applicant and co-applicant age (`applicant_age`, `applicant_age_above_62` and the co-applicant fields) are protected attributes: not model features, used only in the fairness analysis | Binned age as a model feature (CLAUDE.md first listed it as allowed) vs protected attribute | Claude's recommendation, approved by Daniel: age is a protected class under the Equal Credit Opportunity Act; the first CLAUDE.md contradicted its own protected-attribute rule | Approved |
| D-004 | 2026-12-12 | Stack | Repo lives at `C:\dev\mortgagelens` (outside OneDrive), under git, pushed to a public GitHub repo `danieligbokwe/mortgagelens`; project docs live in `docs/`; course materials stay in OneDrive and are gitignored | Whole repo in OneDrive vs only `data/` outside OneDrive vs whole repo outside OneDrive | Claude's recommendation, approved by Daniel: multi-GB HMDA files and the DuckDB file would cause OneDrive sync churn and file locks; course materials are copyrighted and must not be published | Approved; course-materials location restored by D-008 |
| D-005 | 2026-12-12 | Stack | Python 3.12 in a project virtual environment managed by `uv`, with dependencies pinned in `uv.lock` | System Python 3.14 vs a pinned 3.12 environment | Claude's recommendation, approved by Daniel: some planned libraries (e.g. LightGBM, scikit-optimize) may not support 3.14 yet; a lock file lets a clean clone rebuild exactly | Approved |
| D-006 | 2026-12-12 | Stack | Course materials move from OneDrive into `C:\dev\mortgagelens\RESOURCES`, kept out of git by `.gitignore` | Keep in OneDrive (D-004) vs move into the project folder | Daniel's call: keep everything for the project in one place; the shorter path also fixes the Géron PDF, whose OneDrive path was over Windows' 260-character limit | Superseded by D-008 |
| D-007 | 2026-12-12 | Stack | Code examples in `docs/` follow `ruff format` layout, so the style guide matches the code the formatter produces | Keep the hand-written `Pipeline([ ... ])` layout and exclude docs from formatting vs adopt ruff's layout everywhere | Daniel approved Claude's recommendation: one way of doing each thing (RULES.md 3.2), enforced by the formatter | Approved |
| D-008 | 2026-12-12 | Stack | Course materials go back to OneDrive (`...\ANALYTICS PROJECTS\MortgageLens\RESOURCES`), outside the repo, as first set in D-004 | Inside the project folder, gitignored (D-006) vs in OneDrive | Daniel's call, after a misunderstanding of D-004: keeping copyrighted materials physically outside the repo removes any chance of committing them; the Géron PDF's long path is handled with the `\\?\` prefix | Approved |

## Template for a new entry

```
| D-0NN | YYYY-MM-DD | Data cleaning / Features / Modeling / Fairness / Product / Stack | <one sentence> | <A vs B vs C, with key numbers> | <reason Daniel gave> | Approved |
```

Add longer reasoning below the table under a `### D-0NN` heading when a row isn't enough.
