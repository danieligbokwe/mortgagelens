"""Project-wide paths, settings and constants, in one place so no function hard-codes them.

HMDA (Home Mortgage Disclosure Act) is the US law that makes most mortgage lenders publish
a record of every application they receive.

Reads:  nothing.
Writes: nothing.
"""

from pathlib import Path

# Paths: everything is relative to the repo root, so a clean clone works anywhere
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
# Interim: the raw files converted to Parquet (still all text), and the staged table that
# mortgagelens.clean builds from them: every raw row, with tidy column names and numbers
# stored as numbers
INTERIM_DIR = DATA_DIR / "interim"
# The staged table's name has one underscore, not two, so load.read_interim_lar, which
# stacks the per-state files lar_*_*.parquet, never picks it up
LAR_STAGED_PATH = INTERIM_DIR / "lar_staged.parquet"
# Processed: the cleaned table used for analysis and modeling (mortgagelens.clean)
PROCESSED_DIR = DATA_DIR / "processed"
LAR_PROCESSED_PATH = PROCESSED_DIR / "lar.parquet"
# Model artifacts, rebuilt by `mortgagelens train`. The reports (metrics, odds ratios,
# figures) are small and committed, so every number the notebooks and README quote can be
# checked against a file
MODELS_DIR = REPO_ROOT / "models"
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_logit.joblib"
REPORTS_DIR = REPO_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_PATH = REPORTS_DIR / "metrics.json"
ODDS_RATIOS_PATH = REPORTS_DIR / "baseline_odds_ratios.csv"
CALIBRATION_FIGURE_PATH = FIGURES_DIR / "baseline_calibration.png"
PR_CURVE_FIGURE_PATH = FIGURES_DIR / "baseline_pr_curve.png"
# Model comparison (mortgagelens.compare). The final model and its metadata are committed so
# the app can be deployed without retraining; the baseline model is not.
FINAL_MODEL_PATH = MODELS_DIR / "final_model.joblib"
FINAL_METADATA_PATH = MODELS_DIR / "final_model_metadata.json"
MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
OPTUNA_STUDY_PATH = REPORTS_DIR / "optuna_histgb.csv"
SEARCH_RESULTS_PATH = REPORTS_DIR / "search_results.csv"
TREE_RULES_PATH = REPORTS_DIR / "tree_rules.csv"
PERMUTATION_IMPORTANCE_PATH = REPORTS_DIR / "permutation_importance.csv"
COMPARISON_FIGURE_PATH = FIGURES_DIR / "model_comparison.png"
FINAL_CALIBRATION_FIGURE_PATH = FIGURES_DIR / "final_calibration.png"
IMPORTANCE_FIGURE_PATH = FIGURES_DIR / "permutation_importance.png"
# Fairness analysis (mortgagelens.fairness)
FAIRNESS_RAW_PATH = REPORTS_DIR / "fairness_raw.csv"
FAIRNESS_ADJUSTED_PATH = REPORTS_DIR / "fairness_adjusted.csv"
FAIRNESS_MODEL_PATH = REPORTS_DIR / "fairness_model.csv"
FAIRNESS_RAW_FIGURE_PATH = FIGURES_DIR / "fairness_raw_denial_rates.png"
FAIRNESS_ADJUSTED_FIGURE_PATH = FIGURES_DIR / "fairness_adjusted_odds_ratios.png"
FAIRNESS_CALIBRATION_FIGURE_PATH = FIGURES_DIR / "fairness_model_calibration.png"
FAIRNESS_RECALL_FIGURE_PATH = FIGURES_DIR / "fairness_model_recall.png"
# Parquet compression. The default, snappy, is built for speed and shrinks files only
# moderately; zstd takes a little longer to write but packs repetitive text (the same codes
# and labels on every row) much tighter, and still reads back quickly.
PARQUET_COMPRESSION = "zstd"

# HMDA Data Browser API, run by the FFIEC and CFPB (the federal regulators that publish HMDA);
# public, no key needed
API_BASE_URL = "https://ffiec.cfpb.gov/v2/data-browser-api/view/"

# Default scope for `mortgagelens data`: one state until the pipeline is proven
STATES = ("MA",)
YEARS = (2023, 2024, 2025)

# action_taken is the outcome of each application:
#   1 loan originated                  5 file closed for incompleteness
#   2 approved but not accepted        6 purchased loan (bought from another lender)
#   3 application denied               7 preapproval request denied
#   4 application withdrawn            8 preapproval request approved but not accepted
# Download every code so the raw copy stays complete. Codes 4-8 stay in the staged table too;
# cleaning keeps only codes 1-3 (DECIDED_ACTION_CODES below)
ACTION_CODES = (1, 2, 3, 4, 5, 6, 7, 8)

# Network: a state-year CSV streams for minutes, so only the connect step gets a short timeout
CONNECT_TIMEOUT_SECONDS = 30.0
READ_TIMEOUT_SECONDS = 300.0

# Total tries per request: the first try plus 3 retries, waiting 5 s, 10 s and 20 s between
# them (each wait doubles the one before). That rides out a brief outage without hammering
# a free public server.
MAX_ATTEMPTS = 4
FIRST_RETRY_WAIT_SECONDS = 5.0

# Validation
# The API reports each outcome's total loan amount as a decimal like 1.764705E9. Public HMDA
# rounds loan_amount to the middle of a $10,000 band ($5,000, $15,000, ...), so every total is
# a whole number of dollars and is stored exactly on both sides. The MA 2024 and 2025
# downloads (2026-12-12) and the MA 2023 download (2026-12-19) matched the API to the dollar
# for all 8 codes. The half-dollar tolerance only absorbs formatting noise: one missing loan
# moves a total by at least $5,000.
LOAN_AMOUNT_SUM_TOLERANCE_DOLLARS = 0.5

# Seeds, fixed so reruns give the same results: random_state=42 for samplers and models
RANDOM_STATE = 42
# random_state=0 for splits
SPLIT_RANDOM_STATE = 0

# Modeling splits. The headline split is by time, so the model is judged on a year it never
# saw, the way the app will use it: fit on 2023, check choices on 2024, then refit on 2023 and
# 2024 and score 2025 once. The random split mixes all three years, for comparison.
TRAIN_YEARS = (2023,)
VALIDATION_YEAR = 2024
FINAL_TRAIN_YEARS = (2023, 2024)
TEST_YEAR = 2025
RANDOM_SPLIT_TEST_SHARE = 0.25

# Costs of the two errors, per applicant, for choosing the decision threshold. Telling
# a denied applicant they are likely approved costs 3: they may skip other lenders, pay for an
# appraisal and lose time. Telling an approved applicant they are likely denied costs 1: they
# may shop around or wait. Denial is the positive class, so the first error is a false negative.
FALSE_APPROVAL_COST = 3
FALSE_DENIAL_COST = 1
# Thresholds tried when searching for the lowest cost: 0, 0.01, ..., 1
THRESHOLD_GRID_POINTS = 101

# Evaluation: test rows are resampled this many times for the bootstrap confidence intervals.
# 200 resamples steady the 2.5th and 97.5th percentiles and take about half a minute
# on one year of MA test rows.
BOOTSTRAP_RESAMPLES = 200
CONFIDENCE_LEVEL = 0.95
# The calibration curve groups predictions into this many bins of equal size
CALIBRATION_BINS = 10
# Logistic regression stops after this many solver steps; the default 100 can stop before
# the fit settles on about 145,000 rows with 43 columns
LOGIT_MAX_ITER = 5000

# Model comparison budgets: each setting is tried by fitting on 2023 and scoring 2024. With the
# memory limits below, an Optuna trial takes about 30 seconds and a decision tree about 5 on a
# 12-core laptop (timed 2026-12-20), so 25 trials take about 12 minutes of the full run.
# --quick shrinks every search for a smoke test.
OPTUNA_TRIALS = 25
TREE_ALPHA_CANDIDATES = 15
FOREST_CANDIDATES = 6
QUICK_OPTUNA_TRIALS = 4
QUICK_TREE_ALPHA_CANDIDATES = 3
QUICK_FOREST_CANDIDATES = 2
# Measured: the full run takes from about 30 minutes to just over an hour, depending on how
# much memory is free; its comparison took 28.7 minutes on 2026-12-20 with memory to spare and
# 61.0 later that day with other programs running
TRAIN_MINUTES_ESTIMATE = 45
# Measured: --quick took 9.4 minutes on 2026-12-19, when boosting stopped at 300 trees
QUICK_TRAIN_MINUTES_ESTIMATE = 10
# At most two fits or tree builders run at once: each parallel worker holds its own copy of
# the training rows, and the run must fit in a laptop's spare memory next to other programs
N_JOBS = 2
FOREST_TREES = 100
# The linear SVM learns from a stratified sample of the training year, which keeps the run
# short: with Platt scaling it is fit once per calibration fold for every C tried
SVM_SAMPLE_ROWS = 20_000
# The gradient boosting settings Optuna chooses from, as (low, high, log scale), on a log scale
# where a setting spans decades
HGB_SEARCH_SPACE = {
    "learning_rate": (0.02, 0.3, True),
    "max_leaf_nodes": (8, 128, True),
    "min_samples_leaf": (20, 400, True),
    "l2_regularization": (1e-3, 10.0, True),
    "max_features": (0.5, 1.0, False),
}
# HistGradientBoosting settings Optuna does not tune: up to 1,000 trees, stopping once 20 in a
# row fail to improve the loss on a 10% slice held out of the training rows. The cap is set
# well above where early stopping ends a slow-learning fit, so the stopping rule decides.
HGB_MAX_ITER = 1000
HGB_NO_CHANGE_ROUNDS = 20
HGB_VALIDATION_FRACTION = 0.1
# The forest's smallest leaf: leaves of at least 20 rows keep each forest small enough to fit
# in memory. The random search draws leaf sizes from this (low, high) range, both included.
FOREST_MIN_SAMPLES_LEAF = 20
FOREST_SEARCH_SPACE = {"forest__min_samples_leaf": (FOREST_MIN_SAMPLES_LEAF, 200)}
# The tree's candidate penalties come from this band of its pruning path: below the median
# the tree keeps thousands of leaves and overfits, and the top half-percent prunes it to a stump
ALPHA_PATH_QUANTILES = (0.5, 0.995)
SVM_C_CANDIDATES = (0.01, 0.1, 1.0)
# Stay with the simpler choice unless a challenger wins clearly on the validation year: an
# imbalance strategy replaces none only if it raises PR-AUC by at least this much, so a gain
# within the noise between near-identical settings doesn't add a step to the saved model
MIN_PR_AUC_GAIN = 0.005
# Folds for the calibration fits (CalibratedClassifierCV), stratified and shuffled.
# Three folds keep three fitted models in the saved file instead of five, and each isotonic map
# still learns from a third of the training rows (about 48,000 in the final fit).
CALIBRATION_FOLDS = 3
# Permutation importance shuffles each input this many times and averages the drop in PR-AUC,
# on a stratified sample of the test year, which keeps its many predictions light
PERMUTATION_REPEATS = 5
PERMUTATION_SAMPLE_ROWS = 20_000
# Rules from the pruned tree listed in the report
TREE_RULES_SHOWN = 5

# Fairness analysis: denial rates and model errors compared across groups of applicants.
# Each group column is one of HMDA's protected characteristics, read from the cleaned table,
# and each group is compared with a reference group: the group fair-lending reviews usually
# compare against. These columns are never model inputs.
FAIRNESS_GROUP_COLUMNS = {
    "race": "derived_race",
    "ethnicity": "derived_ethnicity",
    "sex": "derived_sex",
    "age": "applicant_age",
}
FAIRNESS_REFERENCE_GROUPS = {
    "race": "White",
    "ethnicity": "Not Hispanic or Latino",
    "sex": "Male",
    "age": "35-44",
}
# HMDA's own label for an application with no answer, per group column. Age has no such label:
# its 8888 (not applicable) code is a missing value in the cleaned table, so it gets one here.
FAIRNESS_NOT_AVAILABLE_LABELS = {
    "race": "Race Not Available",
    "ethnicity": "Ethnicity Not Available",
    "sex": "Sex Not Available",
    "age": "Age Not Available",
}
# The race and ethnicity label for an applicant who wrote in an answer but ticked no box, so no
# group can be assigned. Like the not-available labels, it is kept and counted, but never named in a
# chart title as the group with the largest gap.
FREE_FORM_TEXT_LABEL = "Free Form Text Only"
# A rate needs at least this many cases in its denominator: a denial rate this many
# applications, recall and PR-AUC this many denials, a false positive rate this many approvals.
# Below it the row stays in the table with its count, but the rate and its gaps are blank,
# because a rate from a handful of cases swings by many points on one decision.
MIN_CELL_APPLICATIONS = 30
# A control category (a DTI band, loan type, purpose, metro or year), and each group compared
# with its reference group, enters the adjusted regression only with at least this many
# denials and this many approvals; rows in rarer categories and groups are left out of it.
# With fewer, a bootstrap resample can draw none of the category's denials, its coefficient
# runs off to infinity and the fit turns singular: loan purpose 5 (not applicable) has 4
# complete rows and 1 denial in MA 2023-2025 (counted 2026-12-21). At 10, a resample misses
# all of a category's denials about once in 20,000.
MIN_CONTROL_CATEGORY_OUTCOMES = 10
# The metro column's value in rows that cover every metro in the state
ALL_METROS_LABEL = "All metros"
# The group the fairness charts' titles compare with its reference group, as (group column,
# group): the largest raw gap among large groups in every year from 2023 to 2025
FAIRNESS_CHART_FOCUS = ("race", "Black or African American")
# Measured: `mortgagelens fairness` took 11 minutes on 2026-12-22, almost all of it in the
# bootstrap (about 2.5 minutes per group column, 1.4 seconds per refit)
FAIRNESS_MINUTES_ESTIMATE = 11

# Test fixture: real rows sampled from one download by scripts/make_sample_fixture.py.
# Every action_taken code gets a floor of rows so tests see rare outcomes such as code 7.
FIXTURE_SOURCE_CSV = RAW_DIR / "lar_MA_2025.csv"
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "sample_lar.csv"
FIXTURE_SAMPLE_ROWS = 500
FIXTURE_MIN_ROWS_PER_CODE = 10
# After the sample, one real row per rare case the cleaning tests need (a missing census
# tract, a negative income, ...), which a 500-row sample rarely holds
FIXTURE_EDGE_CASE_ROWS = 9
FIXTURE_ROWS = FIXTURE_SAMPLE_ROWS + FIXTURE_EDGE_CASE_ROWS

# Staging: which columns are stored as numbers. Names are the snake_case staging names.
# Every column in neither list stays text, exactly as reported.
#
# These columns hold no placeholder codes (NA, Exempt, 1111, 8888, 9999) in the MA 2023-2025
# data, so they can be whole numbers. A placeholder code stands in for a missing value: 'NA'
# (not applicable), 'Exempt' (a small lender legally skipped the field), 1111 (Exempt, in
# code columns), 8888 / 9999 (not applicable / no co-applicant, in age columns).
#
# aus_1 (the automated underwriting system, the software a lender uses to screen an
# application) stays text while aus_2..aus_5 are numbers: aus-1 holds 1111 (Exempt, for small
# lenders) in 22,377 rows of MA 2024-2025 (counted 2026-12-12), while aus-2..5 hold only
# real codes or blanks.
# denial_reason_1 stays text while denial_reason_2..4 are numbers: denial_reason-1 holds 1111
# in 20,961 rows of MA 2024-2025 (counted 2026-12-12), while 2..4 hold only real codes or
# blanks.
# tract_owner_occupied_units stays text while the other tract counts are numbers: it holds
# 1111 in 684 rows of MA 2024-2025 (counted 2026-12-12). There 1111 is a real count of homes,
# which cleaning keeps (see PLACEHOLDER_COLUMNS), but staging keeps any column holding 1111
# as text.
# Identifiers (lei, derived_msa_md, county_code, census_tract) stay text too: they are labels,
# not quantities, and county and tract codes must keep any leading zeros (e.g. 01001).
# derived_msa_md is the MSA/MD (Metropolitan Statistical Area / Division), the metro area;
# a census tract is a Census neighborhood of about 4,000 people.
STAGED_INTEGER_COLUMNS = (
    "activity_year",
    "action_taken",
    "purchaser_type",
    "preapproval",
    "loan_type",
    "loan_purpose",
    "lien_status",
    "hoepa_status",
    "construction_method",
    "occupancy_type",
    "applicant_ethnicity_1",
    "applicant_ethnicity_2",
    "applicant_ethnicity_3",
    "applicant_ethnicity_4",
    "applicant_ethnicity_5",
    "co_applicant_ethnicity_1",
    "co_applicant_ethnicity_2",
    "co_applicant_ethnicity_3",
    "co_applicant_ethnicity_4",
    "co_applicant_ethnicity_5",
    "applicant_ethnicity_observed",
    "co_applicant_ethnicity_observed",
    "applicant_race_1",
    "applicant_race_2",
    "applicant_race_3",
    "applicant_race_4",
    "applicant_race_5",
    "co_applicant_race_1",
    "co_applicant_race_2",
    "co_applicant_race_3",
    "co_applicant_race_4",
    "co_applicant_race_5",
    "applicant_race_observed",
    "co_applicant_race_observed",
    "applicant_sex",
    "co_applicant_sex",
    "applicant_sex_observed",
    "co_applicant_sex_observed",
    "aus_2",
    "aus_3",
    "aus_4",
    "aus_5",
    "denial_reason_2",
    "denial_reason_3",
    "denial_reason_4",
    "tract_population",
    "ffiec_msa_md_median_family_income",
    "tract_one_to_four_family_homes",
    "tract_median_age_of_housing_units",
)

# Decimal columns. loan_amount is stored as a decimal because the file writes amounts as
# decimals ("675000.0", and in 330 rows of MA 2024-2025, counted 2026-12-12, in scientific
# notation like "1.0005E7"), so a decimal keeps every value as written.
STAGED_DECIMAL_COLUMNS = (
    "loan_amount",
    "tract_minority_population_percent",
    "tract_to_msa_income_percentage",
)

# Cleaning: the settings mortgagelens.clean uses to turn the staged table into the cleaned one.
#
# Rows kept: applications with a lender decision, action_taken 1 (originated), 2 (approved
# but not accepted) and 3 (denied). Codes 4-8 carry no decision on a complete application.
DECIDED_ACTION_CODES = (1, 2, 3)
# The outcome to model: denied is 1 for code 3 and 0 for codes 1 and 2
DENIED_ACTION_CODE = 3
TARGET = "denied"

# Population filters narrow the data to standard home mortgages, because lenders judge other
# products by different rules. They keep closed-end loans (paid out once, not a credit line),
# first liens (the main mortgage on the home, not a second loan behind it) and consumer loans
# (not for a business), on site-built homes with 1 to 4 units. Each tuple lists the values its
# filter keeps; every other value is dropped. In HMDA's yes/no flags 1 is yes, 2 is no and
# 1111 is Exempt (a small lender legally skipped the field); Exempt rows are dropped because
# the kind of loan can't be confirmed. These three flags are still text after staging,
# because they hold 1111.
REVERSE_MORTGAGE_KEPT = ("2",)
BUSINESS_OR_COMMERCIAL_PURPOSE_KEPT = ("2",)
OPEN_END_LINE_OF_CREDIT_KEPT = ("2",)
# lien_status: 1 first lien, 2 subordinate lien (a second loan behind an existing mortgage)
LIEN_STATUS_KEPT = (1,)
# total_units: homes in the building, as text ("1" to "4", then bands such as "5-24")
TOTAL_UNITS_KEPT = ("1", "2", "3", "4")
# construction_method: 1 site-built, 2 manufactured home
CONSTRUCTION_METHOD_KEPT = (1,)

# Columns dropped from the cleaned table, in three groups. The staged table keeps all 99, so
# any of them can come back later. denial_reason_1..4 stay for exploring why applications
# were denied; like action_taken, they are outcomes and are never model features.
#
# 1. Constant or repeated once the population filters have run, so they add no information:
#    the filter flags themselves, the manufactured-home fields, multifamily_affordable_units
#    (only for buildings of 5+ units) and two derived labels: the dwelling type, which is
#    constant, and the loan product type, which only repeats loan_type once every row is a
#    first lien.
DROPPED_CONSTANT_OR_REPEATED_COLUMNS = (
    "reverse_mortgage",
    "business_or_commercial_purpose",
    "open_end_line_of_credit",
    "lien_status",
    "construction_method",
    "manufactured_home_secured_property_type",
    "manufactured_home_land_property_interest",
    "multifamily_affordable_units",
    "derived_dwelling_category",
    "derived_loan_product_type",
)
# 2. Set during the lender's review or after its decision, so they aren't known when
#    someone applies: the loan's price (interest rate, rate spread, costs, points, credits,
#    prepayment penalty, introductory rate period), hoepa_status (a high-cost-loan flag set
#    from the price), purchaser_type (who bought the loan after it closed) and aus_1..aus_5
#    (the automated underwriting software the lender ran during its review, part of the
#    decision process, not something the applicant brings).
DROPPED_SET_DURING_REVIEW_COLUMNS = (
    "purchaser_type",
    "interest_rate",
    "rate_spread",
    "hoepa_status",
    "total_loan_costs",
    "total_points_and_fees",
    "origination_charges",
    "discount_points",
    "lender_credits",
    "prepayment_penalty_term",
    "intro_rate_period",
    "aus_1",
    "aus_2",
    "aus_3",
    "aus_4",
    "aus_5",
)
# 3. The applicant and co-applicant race, ethnicity and sex detail fields, and the _observed
#    flags (whether the lender recorded them from sight or surname). The fairness analysis
#    uses the derived_race, derived_ethnicity and derived_sex summaries, and the age columns.
DROPPED_DEMOGRAPHIC_DETAIL_COLUMNS = (
    "applicant_ethnicity_1",
    "applicant_ethnicity_2",
    "applicant_ethnicity_3",
    "applicant_ethnicity_4",
    "applicant_ethnicity_5",
    "co_applicant_ethnicity_1",
    "co_applicant_ethnicity_2",
    "co_applicant_ethnicity_3",
    "co_applicant_ethnicity_4",
    "co_applicant_ethnicity_5",
    "applicant_ethnicity_observed",
    "co_applicant_ethnicity_observed",
    "applicant_race_1",
    "applicant_race_2",
    "applicant_race_3",
    "applicant_race_4",
    "applicant_race_5",
    "co_applicant_race_1",
    "co_applicant_race_2",
    "co_applicant_race_3",
    "co_applicant_race_4",
    "co_applicant_race_5",
    "applicant_race_observed",
    "co_applicant_race_observed",
    "applicant_sex",
    "co_applicant_sex",
    "applicant_sex_observed",
    "co_applicant_sex_observed",
)
CLEANED_DROPPED_COLUMNS = (
    *DROPPED_CONSTANT_OR_REPEATED_COLUMNS,
    *DROPPED_SET_DURING_REVIEW_COLUMNS,
    *DROPPED_DEMOGRAPHIC_DETAIL_COLUMNS,
)

# The 45 staged columns the cleaned table keeps, in staged order. Cleaning checks that the
# columns left after the drop are exactly these, so a new column in a future year fails
# loudly instead of slipping through.
CLEANED_KEPT_COLUMNS = (
    "activity_year",
    "lei",
    "derived_msa_md",
    "state_code",
    "county_code",
    "census_tract",
    "conforming_loan_limit",
    "derived_ethnicity",
    "derived_race",
    "derived_sex",
    "action_taken",
    "preapproval",
    "loan_type",
    "loan_purpose",
    "loan_amount",
    "loan_to_value_ratio",
    "loan_term",
    "negative_amortization",
    "interest_only_payment",
    "balloon_payment",
    "other_nonamortizing_features",
    "property_value",
    "occupancy_type",
    "total_units",
    "income",
    "debt_to_income_ratio",
    "applicant_credit_score_type",
    "co_applicant_credit_score_type",
    "applicant_age",
    "co_applicant_age",
    "applicant_age_above_62",
    "co_applicant_age_above_62",
    "submission_of_application",
    "initially_payable_to_institution",
    "denial_reason_1",
    "denial_reason_2",
    "denial_reason_3",
    "denial_reason_4",
    "tract_population",
    "tract_minority_population_percent",
    "ffiec_msa_md_median_family_income",
    "tract_to_msa_income_percentage",
    "tract_owner_occupied_units",
    "tract_one_to_four_family_homes",
    "tract_median_age_of_housing_units",
)

# Placeholder codes that stand in for a missing value: 'NA' (not applicable) and 'Exempt' (a
# small lender legally skipped the field)
NOT_APPLICABLE_CODE = "NA"
EXEMPT_TEXT = "Exempt"
PLACEHOLDER_CODES = (NOT_APPLICABLE_CODE, EXEMPT_TEXT)
# Code columns, where a number stands for an answer (1 yes, 2 no, ...), write Exempt as 1111.
# In amount and count columns 1111 is a real value: an income of 1111 is $1,111,000 (12 rows
# of MA 2024-2025, counted 2026-12-14), so 1111 is a placeholder only in code columns.
EXEMPT_CODE = "1111"
# The age columns use their own codes: 8888 not applicable, 9999 no co-applicant
AGE_NOT_APPLICABLE_CODE = "8888"
NO_CO_APPLICANT_AGE_CODE = "9999"
AGE_PLACEHOLDER_CODES = (AGE_NOT_APPLICABLE_CODE, NO_CO_APPLICANT_AGE_CODE)
AGE_COLUMNS = ("applicant_age", "co_applicant_age")

# The kept columns that are still text after staging and can hold 'NA' or 'Exempt'.
# The census tract and county codes are left out: blank_census_gaps handles their 'NA'
# together with the tract fields. tract_owner_occupied_units is left out too: it is a Census count,
# not something a lender reports, so it is never Exempt, and its 1111 is a real count (the
# same two MA tracts report 1,111 owner-occupied homes in 2023, 2024 and 2025).
PLACEHOLDER_COLUMNS = (
    "conforming_loan_limit",
    "loan_to_value_ratio",
    "loan_term",
    "negative_amortization",
    "interest_only_payment",
    "balloon_payment",
    "other_nonamortizing_features",
    "property_value",
    "total_units",
    "income",
    "debt_to_income_ratio",
    "applicant_credit_score_type",
    "co_applicant_credit_score_type",
    "applicant_age_above_62",
    "co_applicant_age_above_62",
    "submission_of_application",
    "initially_payable_to_institution",
    "denial_reason_1",
)
# What the kept HMDA code and flag columns mean (1111 is Exempt in each code column):
# - negative_amortization, interest_only_payment, balloon_payment and
#   other_nonamortizing_features: 1 yes, 2 no. Each marks a loan that is not paid down on a
#   normal schedule: the balance can grow, the first payments cover only interest, or a lump
#   sum is due at the end.
# - applicant_credit_score_type and co_applicant_credit_score_type (which credit scoring
#   model the lender used; the score itself is not public), submission_of_application,
#   initially_payable_to_institution and denial_reason_1..4: see the *_LABELS dictionaries
#   at the end of this file.
# - conforming_loan_limit (letters, stays text): C at or below the size limit for loans
#   Fannie Mae and Freddie Mac can buy, NC above it, U undetermined.
# - applicant_age_above_62 and co_applicant_age_above_62 (stay text): Yes or No.
# The code columns where 1111 means Exempt
EXEMPT_CODE_COLUMNS = (
    "negative_amortization",
    "interest_only_payment",
    "balloon_payment",
    "other_nonamortizing_features",
    "applicant_credit_score_type",
    "co_applicant_credit_score_type",
    "submission_of_application",
    "initially_payable_to_institution",
    "denial_reason_1",
)

# Types for the cleaned table, once placeholder codes are missing values. Amounts and ratios
# become decimals, like loan_amount: property_value is in dollars, income in thousands of
# dollars, and loan_to_value_ratio is the combined loan-to-value ratio (CLTV): all loans on
# the home together, as a percent of its value.
CLEANED_DECIMAL_COLUMNS = ("loan_to_value_ratio", "property_value", "income")
# Months (loan_term), counts (total_units, which holds only 1 to 4 after the filters, and
# tract_owner_occupied_units) and code columns become whole numbers
CLEANED_INTEGER_COLUMNS = (
    "loan_term",
    "negative_amortization",
    "interest_only_payment",
    "balloon_payment",
    "other_nonamortizing_features",
    "total_units",
    "applicant_credit_score_type",
    "co_applicant_credit_score_type",
    "submission_of_application",
    "initially_payable_to_institution",
    "denial_reason_1",
    "tract_owner_occupied_units",
)
# debt_to_income_ratio (DTI) is monthly debt payments as a percent of monthly income. HMDA
# reports it in bands below 36% and above 49%, and as single percentages from 36 to 49. The
# categories are ordered from lowest to highest so sorting and charts follow the ratio.
DEBT_TO_INCOME_CATEGORIES = (
    "<20%",
    "20%-<30%",
    "30%-<36%",
    "36",
    "37",
    "38",
    "39",
    "40",
    "41",
    "42",
    "43",
    "44",
    "45",
    "46",
    "47",
    "48",
    "49",
    "50%-60%",
    ">60%",
)
# The DTI bands in words, for chart axes only; the data keeps HMDA's own band names
DEBT_TO_INCOME_DISPLAY_LABELS = {
    "<20%": "Under 20%",
    "20%-<30%": "20% to 29%",
    "30%-<36%": "30% to 35%",
    **{str(percent): f"{percent}%" for percent in range(36, 50)},
    "50%-60%": "50% to 60%",
    ">60%": "Over 60%",
}
# Age bands, youngest first
AGE_CATEGORIES = ("<25", "25-34", "35-44", "45-54", "55-64", "65-74", ">74")

# Census tract fields: facts about the applicant's neighborhood from the Census, added to
# each row by the FFIEC. A row with no tract ('NA') reads 0 in all of them.
TRACT_COLUMNS = (
    "tract_population",
    "tract_minority_population_percent",
    "tract_to_msa_income_percentage",
    "tract_owner_occupied_units",
    "tract_one_to_four_family_homes",
    "tract_median_age_of_housing_units",
)
# Columns where 0 can't be a real value, so 0 marks a gap in the Census data:
# - tract_median_age_of_housing_units: a median home age of 0 would mean half the tract's
#   homes were built that year. The 0s cover whole tracts instead: 441 of the 1,585 tracts
#   with a decided application in MA 2024-2025 read 0 on every row (counted 2026-12-14), and
#   every one of them seen in both years reads 0 in both, so the value is missing.
# - tract_to_msa_income_percentage: a tract's median income can't be 0% of its metro's.
# - ffiec_msa_md_median_family_income: a metro's median family income can't be $0; the 0s
#   appear only in rows outside any metro area (derived_msa_md 99999).
ZERO_IS_MISSING_COLUMNS = (
    "tract_median_age_of_housing_units",
    "tract_to_msa_income_percentage",
    "ffiec_msa_md_median_family_income",
)

# Metro codes by county for years before the 2024 boundary change; see
# clean.recode_metros_to_current_boundaries
METRO_BOUNDARIES_CURRENT_FROM_YEAR = 2024
CURRENT_MSA_MD_BY_COUNTY = {"25015": "11200", "25011": "99999"}

# Values that can't be true become missing; nothing is clipped, so values that are extreme
# but possible stay as reported. income is the yearly income the lender relied on, in
# thousands of dollars: $0 or less can't be the income behind a mortgage application. A
# loan-to-value ratio above 1,000% would mean loans of more than ten times the home's value.
INCOME_IMPOSSIBLE_AT_OR_BELOW_THOUSANDS = 0
LOAN_TO_VALUE_IMPOSSIBLE_ABOVE_PERCENT = 1000
# The longest loan term the app accepts, 50 years; the longest in MA 2023 to 2025 is 492 months
LOAN_TERM_MAX_MONTHS = 600

# Labels: HMDA codes in words, for tables, charts and the app. The wording is shortened from
# the HMDA public LAR data field definitions
# (https://ffiec.cfpb.gov/documentation/publications/loan-level-datasets/lar-data-fields/).
# loan_type: the loan program. FHA loans are insured by the Federal Housing Administration,
# VA loans guaranteed by the Department of Veterans Affairs, USDA loans by the Department of
# Agriculture (its RHS or FSA programs); conventional loans have no government backing.
LOAN_TYPE_LABELS = {1: "Conventional", 2: "FHA", 3: "VA", 4: "USDA"}
LOAN_PURPOSE_LABELS = {
    1: "Home purchase",
    2: "Home improvement",
    31: "Refinance",
    32: "Cash-out refinance",
    4: "Other purpose",
    5: "Not applicable",
}
HOME_PURCHASE_CODE = 1
CASH_OUT_REFINANCE_CODE = 32
OCCUPANCY_TYPE_LABELS = {1: "Main home", 2: "Second home", 3: "Investment property"}
# reverse_mortgage is still text after staging, because it holds the Exempt code 1111
REVERSE_MORTGAGE_LABELS = {
    "1": "Reverse mortgage",
    "2": "Not a reverse mortgage",
    EXEMPT_CODE: "Exempt",
}
# submission_of_application: whether the application came straight to the lender
SUBMISSION_OF_APPLICATION_LABELS = {
    1: "Straight to the lender",
    2: "Through another party",
    3: "Not applicable",
}
PREAPPROVAL_LABELS = {1: "Preapproval requested", 2: "Preapproval not requested"}
PREAPPROVAL_REQUESTED_CODE = 1
# initially_payable_to_institution: who the loan is owed to at closing
INITIALLY_PAYABLE_TO_INSTITUTION_LABELS = {
    1: "Payable to this lender",
    2: "Payable to another party",
    3: "Not applicable",
}
PAYABLE_NOT_APPLICABLE_CODE = 3
# applicant_credit_score_type and co_applicant_credit_score_type; 10 is used only for the
# co-applicant
CREDIT_SCORE_TYPE_LABELS = {
    1: "Equifax Beacon 5.0",
    2: "Experian Fair Isaac",
    3: "FICO Risk Score Classic 04",
    4: "FICO Risk Score Classic 98",
    5: "VantageScore 2.0",
    6: "VantageScore 3.0",
    7: "More than one model",
    8: "Other model",
    9: "Not applicable",
    10: "No co-applicant",
    11: "FICO Score 9",
    12: "FICO Score 8",
    13: "FICO Score 10",
    14: "FICO Score 10T",
    15: "VantageScore 4.0",
}
CREDIT_SCORE_OTHER_MODEL_CODE = 8
CREDIT_SCORE_NOT_APPLICABLE_CODE = 9
# denial_reason_1..4. "Not enough cash" is for the down payment or closing costs; 10 (not
# applicable) appears only on approved applications
DENIAL_REASON_LABELS = {
    1: "Debt-to-income ratio",
    2: "Employment history",
    3: "Credit history",
    4: "Collateral",
    5: "Not enough cash",
    6: "Unverifiable information",
    7: "Incomplete application",
    8: "Mortgage insurance denied",
    9: "Other",
    10: "Not applicable",
}
DENIAL_REASON_COLUMNS = ("denial_reason_1", "denial_reason_2", "denial_reason_3", "denial_reason_4")

# Census tract income levels under the Community Reinvestment Act (12 CFR 228.12): a tract's
# median family income as a percent of its metro area's is low below 50, moderate from 50 to
# below 80, middle from 80 to below 120 and upper from 120
CRA_MODERATE_INCOME_FROM_PERCENT = 50
CRA_MIDDLE_INCOME_FROM_PERCENT = 80
CRA_UPPER_INCOME_FROM_PERCENT = 120

# Names of the MSA/MD codes in derived_msa_md, from the HMDA platform's list of MSA/MDs,
# https://ffiec.cfpb.gov/v2/reporting/filers/{year}/{lei}/msaMds, read on 2026-12-14 for
# 2024 and 2025 (the names are the same in both years). 99999 is HMDA's code for outside
# any metro area. Covers the MA codes; a new state needs its own codes added.
MSA_MD_NAMES = {
    "11200": "Amherst Town-Northampton, MA",
    "12700": "Barnstable Town, MA",
    "14454": "Boston, MA",
    "15764": "Cambridge-Newton-Framingham, MA",
    "38340": "Pittsfield, MA",
    "39300": "Providence-Warwick, RI-MA",
    "44140": "Springfield, MA",
    "49340": "Worcester, MA",
    "99999": "Outside any metro area",
}
