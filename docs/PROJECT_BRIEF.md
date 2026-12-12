# MortgageLens — Project Brief

Full specification. `CLAUDE.md` is the short version; this file is the reference. Written 2026-12-12.

---

## 1. Why this project exists

Daniel is an MSBA student applying for data science / data analytics internships. He wants portfolio projects that:

- end in a **real product** (public website people can use), not a notebook in a repo;
- use **real, large, public data**;
- clearly apply what he learned in **BA 810 Supervised ML** (regression, classification, evaluation with costs, bootstrap, tuning, pipelines, feature selection, SVM, trees, ensembles, class imbalance) plus **SQL** and **data storytelling** (*Storytelling with Data*).

MortgageLens hits all of these with ~9M+ labeled rows a year, a real business question (lending), and a responsible-AI angle (fair lending) that interviewers in banking, fintech, consulting and risk care about.

**The recruiter pitch (target for the README's first line):**
> "MortgageLens estimates mortgage approval odds by lender and neighborhood from 9M+ real HMDA applications, and shows where approval gaps exist. Live at <URL>."

---

## 2. Product

### Users and flows

**A. Borrower: "Odds calculator"**
1. Pick state → metro (MSA/MD) or county.
2. Enter loan purpose (purchase / refinance / cash-out), loan type (conventional / FHA / VA / USDA), loan amount, property value, income, DTI band, occupancy.
3. See: estimated approval probability with an uncertainty band; how that compares to the metro average; the top factors pushing the estimate up or down.
4. See: a ranked list of lenders in that metro with their approval rate for similar applications (same loan type/purpose and DTI/LTV band), volume, and a minimum-volume filter so tiny lenders don't top the list.

**B. Analyst: "Fairness dashboard"**
1. Pick metro and year.
2. See raw denial rates by race/ethnicity and sex, then the gap **after controlling** for income, loan amount, LTV, DTI, loan type and tract (from a model-adjusted comparison).
3. See trend 2018–2025, lender-level gaps (with volume thresholds and confidence intervals), and a one-paragraph written finding per metro.

**C. Model card page**
Data, target definition, features, excluded fields and why, model comparison table, chosen model, metrics on the 2025 holdout, calibration plot, fairness metrics, known limitations ("no credit score").

### Must-have UX details

- Mobile-friendly. Loads fast (precomputed aggregates, small model).
- "Data last updated" + data year on every page.
- Clear disclaimer: educational estimate from public data; not financial advice; not a decision on any real application.
- Every chart has a takeaway title (Storytelling with Data style), not just a label.

---

## 3. Data

### Source and access

- **Publisher:** FFIEC / CFPB, Home Mortgage Disclosure Act (HMDA) public loan-level data (Modified LAR), 2018–2025. 2025 data was published 2026-03-31; ~4,768 filers. New year drops each spring.
- **Data Browser API docs:** https://ffiec.cfpb.gov/documentation/api/data-browser/
- **Field definitions:** https://ffiec.cfpb.gov/documentation/publications/loan-level-datasets/lar-data-fields/
- **No API key.** CSV for raw rows, JSON for aggregations.

Endpoints (all GET, base `https://ffiec.cfpb.gov/v2/data-browser-api/view/`):

| Endpoint | Use |
|---|---|
| `csv?states=MA&years=2025&actions_taken=1,2,3` | Raw loan-level rows for a state (streamed CSV) |
| `csv?msamds=14460&years=2025&actions_taken=1,2,3` | Raw rows for one metro (14460 = Boston-Cambridge-Newton; verify code) |
| `aggregations?states=MA&years=2025&actions_taken=1,2,3` | Counts and sums, for validating downloads |
| `nationwide/aggregations?years=2025&actions_taken=1,2,3,...` | National counts |
| `nationwide/csv?...` | Whole-nation raw rows (very large, use last) |
| `filers?years=2025` | Lender list: `lei` → name |

Rules: `years` required (one or more); at least one HMDA filter required (`actions_taken`, `loan_types`, `loan_purposes`, `races`, `sexes`, etc.); for non-nationwide, exactly one of `states` / `msamds` / `counties`.

Bulk alternative: the FFIEC "Snapshot National Loan-Level Dataset" page (https://ffiec.cfpb.gov/data-publication/snapshot-national-loan-level-dataset/) offers full-year CSV / pipe-delimited zips. The page is a JS app; open it in a browser to get the file links.

**Network note:** some sandboxed environments block `ffiec.cfpb.gov`. If a download returns a proxy 403, allow that host rather than switching to an unofficial mirror.

### Verified volumes (from the API, 2026-12-12)

| action_taken | Meaning | 2024 | 2025 |
|---|---|---|---|
| 1 | Loan originated | 6,197,085 | 6,827,891 |
| 2 | Approved, not accepted | 361,232 | 417,961 |
| 3 | Denied | 2,103,462 | 2,115,090 |
| 4 | Withdrawn | 1,538,273 | 1,710,723 |
| 5 | File closed, incomplete | 581,940 | 695,006 |
| 6 | Purchased loan | 1,276,504 | 1,578,064 |
| 7 | Preapproval denied | 47,312 | 50,499 |
| 8 | Preapproval approved, not accepted | 153,391 | 148,372 |
| | **Total** | **12,259,199** | **13,543,606** |

Modeling universe = codes 1, 2, 3 → 8.66M (2024) and 9.36M (2025). Denial rate ≈ 24.3% (2024), 22.6% (2025).

### Key fields (public CSV column names)

Note several names contain hyphens (`derived_msa-md`, `open-end_line_of_credit`, `co-applicant_*`, `denial_reason-1`). Rename to snake_case in staging.

- **IDs / geography:** `activity_year`, `lei`, `derived_msa-md`, `state_code`, `county_code`, `census_tract`
- **Derived categories:** `derived_loan_product_type`, `derived_dwelling_category`, `derived_ethnicity`, `derived_race`, `derived_sex`, `conforming_loan_limit`
- **Loan:** `action_taken`, `purchaser_type`, `preapproval`, `loan_type`, `loan_purpose`, `lien_status`, `reverse_mortgage`, `open-end_line_of_credit`, `business_or_commercial_purpose`, `loan_amount`, `combined_loan_to_value_ratio`, `interest_rate`, `rate_spread`, `hoepa_status`, `total_loan_costs`, `total_points_and_fees`, `origination_charges`, `discount_points`, `lender_credits`, `loan_term`, `prepayment_penalty_term`, `intro_rate_period`, `negative_amortization`, `interest_only_payment`, `balloon_payment`, `other_nonamortizing_features`
- **Property:** `property_value`, `construction_method`, `occupancy_type`, `manufactured_home_*`, `total_units`, `multifamily_affordable_units`
- **Applicant:** `applicant_age` (binned), `income`, `debt_to_income_ratio`, `applicant_credit_score_type`, `applicant_ethnicity-1..5`, `applicant_race-1..5`, `applicant_sex`, `*_observed`, `applicant_age_above_62`; same set for `co-applicant_*`
- **Process:** `submission_of_application`, `initially_payable_to_institution`, `aus-1..5`, `denial_reason-1..4`
- **Census tract context:** `tract_population`, `tract_minority_population_percent`, `ffiec_msa_md_median_family_income`, `tract_to_msa_income_percentage`, `tract_owner_occupied_units`, `tract_one_to_four_family_homes`, `tract_median_age_of_housing_units`

### Glossary

Plain-English meanings of the HMDA terms used in code, notebooks and the app (RULES.md 4.7). Modules and notebooks link here the first time they use a term.

| Term | Meaning |
|---|---|
| **HMDA** | Home Mortgage Disclosure Act: the US law that makes most mortgage lenders publish a record of every application they receive. |
| **LAR** | Loan/Application Register: HMDA's file with one row per mortgage application. |
| **`action_taken`** | What happened to the application: 1 loan originated, 2 approved but not accepted, 3 denied, 4 withdrawn by the applicant, 5 closed as incomplete, 6 loan purchased from another institution, 7 preapproval request denied, 8 preapproval approved but not accepted. |
| **Origination** | The loan was approved and actually made (`action_taken` = 1). |
| **LEI** | Legal Entity Identifier: the 20-character ID each lender reports under; the `filers` endpoint maps it to the lender's name. |
| **MSA/MD** | Metropolitan Statistical Area / Metropolitan Division: the Census definition of a metro area (`derived_msa-md`, e.g. 14460 Boston). `99999` marks a property outside any metro area or with no reported location. |
| **Census tract** | A small Census neighborhood of roughly 4,000 people; the `tract_*` fields describe it. |
| **LTV / CLTV** | (Combined) loan-to-value: the loan(s) divided by the property value, in percent. The public file's `loan_to_value_ratio` is the combined LTV. |
| **DTI** | Debt-to-income ratio: monthly debt payments divided by monthly income; reported in bins such as `30%-<36%`. |
| **Exempt** | Small lenders may skip some fields under a 2018 rule; those cells say `Exempt` (or `1111` in code fields), which is different from "not applicable". |
| **Lien status** | 1 = first lien (the main mortgage on the home); 2 = a second loan behind it. |
| **Conventional / FHA / VA / USDA** | `loan_type` 1–4: a private loan, or one insured by the Federal Housing Administration, Veterans Affairs, or the Department of Agriculture. |
| **Sentinel** | A placeholder code that stands for "no value": `NA` (not applicable), `Exempt`, `1111` (Exempt, in code fields only), `8888` / `9999` (not applicable / no co-applicant, in age fields). Staging keeps them as reported (D-017); Daniel decides how to treat each one during EDA. |
| **AUS** | Automated underwriting system: the software the lender used to evaluate the application (`aus-1..5`, e.g. Fannie Mae's Desktop Underwriter). |
| **Rate spread** | The loan's rate minus a benchmark rate for similar loans, in percentage points; set at pricing, so never a model feature. |
| **HOEPA** | Home Ownership and Equity Protection Act: `hoepa_status` says whether the loan counts as "high-cost" under it; set after the decision. |
| **Denial reason** | The lender's stated reason for a denial (`denial_reason-1..4`); recorded after the decision, so never a model feature. |

### Codes you'll use most

- `action_taken`: 1 originated, 2 approved not accepted, 3 denied, 4 withdrawn, 5 incomplete, 6 purchased, 7 preapproval denied, 8 preapproval approved not accepted
- `loan_type`: 1 conventional, 2 FHA, 3 VA, 4 USDA RHS/FSA
- `loan_purpose`: 1 purchase, 2 improvement, 31 refinance, 32 cash-out refinance, 4 other, 5 N/A
- `derived_race`: American Indian or Alaska Native; Asian; Black or African American; Native Hawaiian or Other Pacific Islander; White; 2 or more minority races; Joint; Free Form Text Only; Race Not Available
- `derived_sex`: Male; Female; Joint; Sex Not Available
- `debt_to_income_ratio` (string bins): `<20%`, `20%-<30%`, `30%-<36%`, `36`…`49` (single points), `50%-60%`, `>60%`, `NA`, `Exempt`
- `denial_reason-1`: 1 DTI, 2 employment history, 3 credit history, 4 collateral, 5 insufficient cash, 6 unverifiable info, 7 incomplete, 8 mortgage insurance denied, 9 other, 10 N/A

### Cleaning rules and quirks (candidates for Daniel to decide during EDA; approved rules go in `sql/`, D-015, test each)

- **Sentinels:** `1111` = Exempt (small filers may skip some fields); `8888` / `9999` in age fields = not applicable / no co-applicant; `NA` / `Exempt` strings in numeric columns. Convert to NaN plus an explicit `is_exempt` flag where informative.
- **Numbers stored as strings:** `loan_to_value_ratio` (the combined LTV), `interest_rate`, `property_value`, `loan_term`, etc. can contain `NA`/`Exempt`, so staging keeps them as text; cast after cleaning (staging already casts columns without placeholders, D-017).
- **`income` is in thousands of dollars** and can be negative or extreme. Clip or winsorize; document it. (Verify on first download.)
- **`loan_amount` and `property_value` are rounded** in the public file (privacy). Treat as approximate. (Verify bin size on first download.)
- **DTI is categorical bins**, not numeric. Map to an ordered category or bin midpoint.
- **Missingness differs by outcome.** Denied applications often lack CLTV, property value or DTI. Build a missingness-by-`action_taken` table before using any of these. If missingness is strongly tied to denial, either drop the feature, restrict the population (e.g. rows where all core fields are present) and say so, or model missingness only if you can argue it's known pre-decision.
- **Population filters (default):** `action_taken in (1,2,3)`; `reverse_mortgage != 1`; `business_or_commercial_purpose != 1`; first liens (`lien_status == 1`); 1–4 units; site-built homes for v1. Document every filter with row counts before/after.
- **Lender names:** join `lei` to `filers` endpoint per year.
- **Validate:** row counts per state/year must match the `aggregations` endpoint exactly.

### What the data cannot tell you

No credit score, assets, employment, or full underwriting file. Denials driven by credit history (a top `denial_reason`) are invisible to the model. Therefore:
- Model performance will be moderate. That's expected and honest; say it.
- Race/sex gaps that remain after controls are **not proof of discrimination**; they can reflect unobserved credit differences. Phrase findings as "unexplained gap given HMDA-observable factors."

---

## 4. SQL / data layer

DuckDB over Parquet locally. SQL files in `sql/`, run in order by a small Python runner or `dbt-duckdb` (optional, good resume keyword).

- `staging/stg_lar.sql` — the raw rows unchanged except snake_case column names and numeric types for columns that hold no placeholder codes (`NA`, `Exempt`, `1111`, `8888`, `9999`); identifiers stay text (D-017). No code recoding, filters, flags or target: Daniel decides those during EDA.
- `marts/lender_stats.sql` — per `lei` × metro × year × loan_type × loan_purpose: applications, approval rate, median loan, median income, share by DTI band. Only lenders with ≥ 30 applications in a cell.
- `marts/metro_denial_rates.sql` — denial rates by metro × year × loan_type × race × sex.
- `marts/fairness_gaps.sql` — raw gaps vs a reference group, by metro and year.
- `marts/model_training_set.sql` — the exact feature table the model trains on.
- `marts/dq_report.sql` — missingness by column × action_taken, sentinel counts, row counts by filter step.

Ship to the app only the small aggregated marts plus the model, not raw rows.

---

## 5. Modeling plan (mapped to BA 810 labs)

**Target:** `denied` (1 if `action_taken == 3`, 0 if 1 or 2). Present as approval probability = 1 − p(denied).

**Splits:** headline = train 2023–2024, validate on a slice of 2024, test once on 2025 (temporal). Secondary = stratified random split. Start with one state, then scale.

| Step | Lab | What to do |
|---|---|---|
| Pipeline | Lab 6 | One `Pipeline(ColumnTransformer → model)`; custom transformers for DTI bins, LTV, income-to-loan ratio, loan-to-area-median-income |
| Baseline | Lab 3 | Logistic regression (with one-hot + scaling); report coefficients as odds ratios |
| Evaluation with costs | Lab 4 | PR-AUC, ROC-AUC, Brier, calibration; define a cost matrix (e.g. telling someone they'll be approved when they'd be denied costs more) and pick the threshold that minimizes cost |
| Bootstrap | Lab 5 | Bootstrap CIs on test metrics and on fairness gaps; prediction uncertainty band for the UI (bootstrap ensemble or quantile from calibrated model) |
| Tuning | Labs 5, 7 | Grid/random/halving for small models; Optuna (Bayesian) for gradient boosting; log the search |
| Feature selection | Lab 8 | `SelectFromModel` / RFE inside CV folds; nested CV for the honest comparison |
| SVM | Lab 9 | Linear/RBF SVM on a subsample as a comparison point (it won't scale to millions; say so) |
| Trees | Lab 10 | Pruned decision tree as an interpretable reference ("the 5 rules that explain most denials") |
| Ensembles | Lab 11 | Random forest, gradient boosting (LightGBM / HistGB), soft-voting or stacking |
| Imbalance | Lab 12 | Compare class weights, undersampling, SMOTE (train folds only), and threshold moving; pick by PR-AUC + cost |

**Explainability:** permutation importance globally; SHAP for per-prediction "top factors" in the UI (or use model-native contributions from LightGBM).

**Calibration:** `CalibratedClassifierCV` (isotonic) since the UI shows probabilities.

**Fairness analysis (analytics, not a model feature):**
- Raw denial-rate gaps by `derived_race`, `derived_ethnicity`, `derived_sex`.
- Adjusted gaps: logistic regression with controls + group indicator (report adjusted odds ratio with CI), or compare actual vs model-predicted denial rate by group.
- Model fairness metrics on the 2025 test set: demographic parity difference, equal-opportunity difference (TPR gap), calibration within groups. `fairlearn` is fine.
- Always show sample sizes and CIs; suppress cells with < 30 applications.

**Deliverables:** `reports/metrics.json`, `reports/model_comparison.csv`, plots in `reports/figures/`, `docs/MODEL_CARD.md`, serialized `models/pipeline.joblib` (keep under ~50 MB for free hosting).

---

## 6. Deployment ($0)

- **API:** FastAPI in Docker on Render or Fly.io free tier. Endpoints: `POST /predict`, `GET /lenders?metro=&loan_type=&purpose=`, `GET /metro/{msamd}`, `GET /fairness/{msamd}`, `GET /health`. Load model + small Parquet/DuckDB marts at startup.
- **DB:** bundle marts as Parquet/DuckDB with the API (simplest), or Neon Postgres free (1 GB/project, scales to zero after 5 min idle; first request may be slow).
- **Front end:** Next.js on Vercel (looks like a product) or Streamlit Community Cloud (fastest to ship; apps sleep when idle).
- **CI:** GitHub Actions running `pytest` and a lint on every push; optional yearly workflow to rebuild when new HMDA data publishes.
- Keep a "cold start" note in the UI if the API sleeps.

---

## 7. Milestones with "done" criteria

1. **Data proof (day 1–2):** MA 2024 + 2025 downloaded; counts match API aggregations; `stg_lar` view; DQ report committed.
2. **SQL + EDA (days 3–5):** marts built; EDA notebook with 3–5 takeaway-titled charts (denial rate by DTI, by loan type, by tract income, by race raw vs adjusted, lender spread).
3. **Baseline (week 2):** logistic pipeline, temporal split, metrics + calibration plot saved.
4. **Comparison + tuning (week 2–3):** tree, RF, boosting, SVM (sample), imbalance strategies, Optuna; comparison table; cost-based threshold chosen.
5. **Fairness (week 3):** raw + adjusted gaps with bootstrap CIs; model fairness metrics; written findings.
6. **API (week 3–4):** deployed, `/predict` returns probability, band, top factors.
7. **Front end (week 4):** calculator, lender table, fairness dashboard, model card page; deployed with public URL.
8. **Scale + polish (week 5):** add 3–5 large states; README with live link, GIF, findings; resume bullets with real numbers.

---

## 8. README / resume outputs to aim for

- README top: one-line pitch, live link, 60-second GIF, three findings in plain English, architecture diagram (ingest → DuckDB/SQL → model → API → web).
- Resume bullet templates (fill with real numbers only):
  - "Built and deployed MortgageLens, a web app estimating mortgage approval odds from X M HMDA applications; gradient boosting reached PR-AUC Y vs Z baseline on a 2025 holdout."
  - "Designed a DuckDB/SQL pipeline and fairness audit quantifying approval gaps across N metros with bootstrap confidence intervals."

---

## 9. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Leakage from post-decision fields | Hard-coded allowlist of features in `features.py`; test that banned columns never reach the model |
| Missingness tied to outcome | DQ table first; restrict population or drop feature; document |
| Data too big for laptop / free hosting | Start with one state; Parquet + DuckDB; ship only aggregates + model |
| Overclaiming discrimination | Careful language, adjusted gaps with CIs, explicit limitations |
| Tiny lenders dominate rankings | Minimum volume thresholds, show CIs |
| Host blocked in sandbox | Allow `ffiec.cfpb.gov`; never substitute fake data |

---

## 10. Sources

- HMDA Data Browser API: https://ffiec.cfpb.gov/documentation/api/data-browser/
- Public LAR field definitions: https://ffiec.cfpb.gov/documentation/publications/loan-level-datasets/lar-data-fields/
- 2025 HMDA release (CFPB, 2026-03-31): https://www.consumerfinance.gov/about-us/newsroom/2025-hmda-data-on-mortgage-lending-now-available/
- Snapshot national files: https://ffiec.cfpb.gov/data-publication/snapshot-national-loan-level-dataset/
- Neon free plan limits: https://neon.com/faqs/free-plan-limits-and-quotas
- Volumes above: `nationwide/aggregations` endpoint, queried 2026-12-12.
