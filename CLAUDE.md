# MortgageLens — CLAUDE.md

Context for any Claude Code session or agent working in this repo. Read this first, then:

- **`RULES.md` — binding rules for every session and agent.** Read it at the start of every session.
- `docs/STYLE_GUIDE.md` — concrete code and notebook patterns, taken from Daniel's BA 810 coursework.
- `docs/DECISIONS.md` — every decision Daniel has approved. Check it before changing features, cleaning or models.
- `docs/PROJECT_BRIEF.md` — full detail: data dictionary, modeling plan, product spec, milestones.

## Working with Daniel (rule 0, summarized)

**Collaboration over autonomy.** Daniel makes the decisions; Claude may do most of the work. Before any significant decision (adding, dropping or changing a feature; data cleaning such as filters, imputation, outliers or column drops; target, split, model, metric or threshold; fairness method; stack or architecture; anything the app claims to users), stop, lay out 2–3 options with trade-offs and real numbers, recommend one, and **wait for Daniel's explicit yes**. Ask clarifying questions whenever unsure. Log each approved decision in `docs/DECISIONS.md`. The plans below are proposals until Daniel approves them.

## Agents

Subagents live in `.claude/agents/`:

- `coder` — implements code, SQL, notebooks, tests.
- `consistency-reviewer` — read-only; checks the diff against `RULES.md` and `docs/STYLE_GUIDE.md`.
- `clarity-reviewer` — read-only; checks a newcomer can understand the diff.

Workflow for each unit of work: agree the plan and any decisions with Daniel → `coder` → both reviewers (in parallel) → `coder` fixes every MUST FIX → `ruff` + `pytest` pass → commit → push. Subagents can't ask Daniel themselves: when one returns `DECISION NEEDED`, the main session asks Daniel and passes back the answer.

## Course materials

`COURSE_MATERIALS_DIR = C:\Users\danie\OneDrive\Documents\BU MSBA COURSES\ANALYTICS PROJECTS\MortgageLens\RESOURCES` — Daniel's BA 810 lab notebooks (Labs 2–12), lecture slides, HW2 notebook, and books (ISLP, Hands-On ML, Practical Statistics for Data Scientists, Storytelling with Data). Ground methods and code style in these first (`RULES.md` section 2). The materials stay in OneDrive, outside the repo, because they are copyrighted; never copy them into the repo (Decisions D-004, D-008). The Géron PDF's full path there is over Windows' 260-character limit: open it in Python with the `\\?\` prefix, e.g. `glob.glob(r"\\?\C:\Users\...\RESOURCES\ANALYTICS BOOKS\Aur*.pdf")`.

The repo itself lives at `C:\dev\mortgagelens`, outside OneDrive, so multi-GB data files and the DuckDB warehouse don't fight with sync (Decision D-004).

## What this project is

MortgageLens is a deployed web app built on public US mortgage application data (HMDA). It answers two questions:

1. **For a borrower:** "Given my metro, loan size, income and loan type, what are my approval odds, and which lenders approve people like me most often?"
2. **For an analyst:** "Where are the approval gaps by race, sex and neighborhood, and how do lenders compare?"

Owner: Daniel Igbokwe (GitHub `danieligbokwe`), MSBA student. This is a **portfolio project for data science / analytics internships**. It must end as a live product with a public URL, not a notebook. It should visibly use his BA 810 (supervised ML) skills and SQL.

## Non-negotiables

- **Ship a product.** Every milestone should move toward a working public URL. Notebooks are for exploration only; production logic lives in `src/`.
- **Real data only.** HMDA from the official FFIEC/CFPB sources. Never fabricate, simulate or "mock" rows. If data can't be downloaded, stop and say so.
- **$0/month stack.** Free tiers only (see Stack).
- **No leakage.** Only use fields known *before* the lender's decision as model features (list below). This is the most likely way to silently ruin the model.
- **Honest framing.** Public HMDA has **no credit score, no assets, no employment data**. The model estimates odds from what HMDA does contain. Say this on the site and in the model card. Never claim to predict an individual's real approval decision or to prove discrimination.
- **Reproducible.** One command rebuilds data → model → app artifacts. Pin dependencies. Set random seeds.

## The data in one paragraph

HMDA loan-level data, 2018–2025, from the FFIEC Data Browser API. No key needed. Real counts (pulled 2026-12-12 from the API's nationwide aggregations):

| Year | All records | Originated (1) | Approved not accepted (2) | Denied (3) |
|---|---|---|---|---|
| 2025 | 13,543,606 | 6,827,891 | 417,961 | 2,115,090 |
| 2024 | 12,259,199 | 6,197,085 | 361,232 | 2,103,462 |

Modeling target (Decision D-002): `denied = 1` if `action_taken == 3`, `denied = 0` if `action_taken in (1, 2)`. Drop 4–8 (withdrawn, incomplete, purchased loans, preapprovals). The rare class (denial) is the positive class, as in the BA 810 labs; the app shows approval odds as 1 − p(denied). That leaves ~9.4M rows per year nationally with a ~23% denial rate, so class imbalance matters.

API base: `https://ffiec.cfpb.gov/v2/data-browser-api/view/`
- Raw rows for a state: `csv?states=MA&years=2025&actions_taken=1,2,3`
- Counts only: `aggregations?...` or `nationwide/aggregations?years=2025&actions_taken=1,2,3`
- Lender names: `filers?years=2025` (maps `lei` to institution name)
- At least one HMDA filter (e.g. `actions_taken`) is required; geography is exactly one of `states`, `msamds`, `counties`.

Start with **one or a few states** (e.g. MA, then NY, CA, TX). Do not download the full nation until the pipeline is proven.

## Leakage: allowed vs banned features

**Allowed (known at application):** `loan_type`, `loan_purpose`, `lien_status`, `loan_amount`, `loan_term`, `property_value`, `combined_loan_to_value_ratio`*, `income`, `debt_to_income_ratio`, `occupancy_type`, `total_units`, `construction_method`, `open-end_line_of_credit`, `business_or_commercial_purpose`, `preapproval`, `submission_of_application`, `derived_msa-md`, `county_code`, `census_tract`, tract fields (`tract_minority_population_percent`, `tract_to_msa_income_percentage`, `ffiec_msa_md_median_family_income`, `tract_owner_occupied_units`, `tract_median_age_of_housing_units`), `lei` (lender).

\* CLTV and DTI are often missing/"Exempt" for denied apps at some lenders. Check missingness by `action_taken` before trusting them; missingness that differs by outcome is itself leakage.

**Banned (set after or because of the decision):** `action_taken` (target), `denial_reason-1..4`, `interest_rate`, `rate_spread`, `hoepa_status`, `total_loan_costs`, `total_points_and_fees`, `origination_charges`, `discount_points`, `lender_credits`, `purchaser_type`, `intro_rate_period`, `prepayment_penalty_term`, any `aus-*` result fields.

**Protected attributes** (`derived_race`, `derived_ethnicity`, `derived_sex`, applicant and co-applicant race, ethnicity, sex and age fields, including `applicant_age` and `applicant_age_above_62`): **not model features**. Use them only in the fairness analysis. Age is a protected class under the Equal Credit Opportunity Act, so it is treated like race and sex (Decision D-003).

## Stack

| Layer | Choice |
|---|---|
| Language | Python 3.12, in a project virtual environment managed by `uv` (Decision D-005) |
| Ingest | `httpx`/`requests` → raw CSV in `data/raw/` (gitignored) → Parquet |
| Warehouse | **DuckDB** locally (`data/hmda.duckdb`); SQL models in `sql/` |
| Hosted DB (app) | Neon Postgres free tier (1 GB/project) holding only aggregated tables + lender stats, *or* ship a small DuckDB/Parquet file with the API |
| ML | scikit-learn pipelines, LightGBM or `HistGradientBoostingClassifier`, Optuna, `joblib` |
| API | FastAPI, Docker, Render or Fly.io free tier |
| Front end | Next.js on Vercel (preferred for product feel) or Streamlit Community Cloud (fastest) |
| Automation | GitHub Actions (tests on PR; scheduled rebuild yearly when new HMDA drops ~March/April) |

Avoid Hugging Face Spaces free CPU for new accounts (users reported zero quota since mid-2026).

## Repo layout (target)

```
mortgagelens/
  CLAUDE.md
  RULES.md                  # binding rules (living file)
  .claude/agents/           # coder.md, consistency-reviewer.md, clarity-reviewer.md
  README.md                 # product pitch, live URL, demo GIF, findings, model card summary
  docs/PROJECT_BRIEF.md     # full spec: data dictionary, modeling plan, UX
  docs/STYLE_GUIDE.md       # code and notebook patterns from the coursework
  docs/DECISIONS.md         # decisions Daniel approved
  docs/MODEL_CARD.md
  pyproject.toml
  data/                     # gitignored: raw/, interim/, processed/, hmda.duckdb
  sql/
    staging/stg_lar.sql     # raw rows, snake_case names, numbers where no placeholder codes (D-017)
    marts/lender_stats.sql
    marts/metro_denial_rates.sql
    marts/fairness_gaps.sql
  src/mortgagelens/
    cli.py                  # `mortgagelens` command: data / train / app (Decision D-012)
    config.py               # paths, API base URL, states, years
    ingest.py               # Data Browser API downloader (resumable, per state/year)
    clean.py                # runs the SQL files in sql/ against DuckDB (D-015)
    features.py             # sklearn ColumnTransformer + custom transformers
    train.py                # model comparison, tuning, calibration
    evaluate.py             # metrics, cost curves, bootstrap CIs, fairness metrics
    predict.py              # load pipeline, score one applicant
  api/main.py               # FastAPI: /predict, /lenders, /metro/{id}, /health
  web/                      # Next.js or streamlit_app.py
  notebooks/                # EDA only, numbered 01_, 02_ ...
  tests/
  .github/workflows/
```

## Commands (create these as the repo grows)

One command-line entry point, run through `uv` so it works the same on Windows and in CI (Decision D-012):

- `uv run mortgagelens data --states MA --years 2024,2025` — download, validate against the API, convert to Parquet, load DuckDB
- `uv run mortgagelens train` — train, tune, evaluate; writes `models/` and `reports/metrics.json`
- `uv run mortgagelens app` — run API + front end locally
- `uv run pytest -q` — tests

## Conventions for agents (full list in `RULES.md`)

- Commit small, real units of work several times a day and push at least daily, so the GitHub graph reflects steady work. Never empty, backdated or fake commits.

- Keep raw data out of git. Commit code, SQL, small sample fixtures (`tests/fixtures/sample_lar.csv`, <1k rows, real rows).
- Daniel makes every cleaning decision during EDA, looking at outputs the code produces; Claude writes the code. Each approved rule is implemented in the SQL files under `sql/` (Decision D-015) and unit-tested. Don't scatter fixes across notebooks.
- Use one sklearn `Pipeline` from raw columns to prediction, so the API uses exactly what training used.
- Split by **time** for the headline evaluation: train on 2023–2024, test on 2025. Also report a random stratified split.
- Report PR-AUC and ROC-AUC, Brier score, and a calibration curve. Accuracy alone is not acceptable with a 23% minority class.
- Every number shown in the UI must trace to a SQL view or a saved metrics file.
- Before big downloads or long training runs, say what will run and roughly how long.
- Write in plain language in the README and site copy; the audience is recruiters and non-technical users.

## Milestones (build order)

1. **Data proof** — download MA 2024+2025, load DuckDB, row counts match API aggregations, staging view + data quality report.
2. **SQL marts + EDA** — lender league table, denial rates by metro/loan type/DTI bin, fairness gaps; 3–5 charts telling one story.
3. **Baseline model** — logistic regression pipeline, time split, metrics + calibration.
4. **Model comparison + tuning** — decision tree, random forest, gradient boosting, (SVM on a sample); Optuna; imbalance strategies; cost-based threshold.
5. **Fairness analysis** — approval-rate and error-rate gaps by group, with and without controls; bootstrap CIs.
6. **API** — FastAPI `/predict` returning probability + interval + top drivers; Dockerized; deployed.
7. **Front end** — odds calculator, lender comparison, metro fairness dashboard, model card page; deployed.
8. **Polish** — README with live link and demo GIF, MODEL_CARD.md, resume bullets with real numbers, scale to more states.

See `docs/PROJECT_BRIEF.md` for details on each.
