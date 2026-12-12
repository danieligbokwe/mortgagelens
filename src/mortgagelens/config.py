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
# Interim: the raw files converted to Parquet, still all text (columns become numbers in
# staging, mortgagelens.clean)
INTERIM_DIR = DATA_DIR / "interim"
# Processed: the staged table, with tidy column names and numbers stored as numbers
PROCESSED_DIR = DATA_DIR / "processed"
LAR_PROCESSED_PATH = PROCESSED_DIR / "lar.parquet"
# Parquet compression. The default, snappy, is built for speed and shrinks files only
# moderately; zstd takes a little longer to write but packs repetitive text (the same codes
# and labels on every row) much tighter, and still reads back quickly.
PARQUET_COMPRESSION = "zstd"

# HMDA Data Browser API, run by the FFIEC and CFPB (the federal regulators that publish HMDA);
# public, no key needed
API_BASE_URL = "https://ffiec.cfpb.gov/v2/data-browser-api/view/"

# Default scope for `mortgagelens data`: one state until the pipeline is proven
STATES = ("MA",)
YEARS = (2024, 2025)

# action_taken is the outcome of each application:
#   1 loan originated                  5 file closed for incompleteness
#   2 approved but not accepted        6 purchased loan (bought from another lender)
#   3 application denied               7 preapproval request denied
#   4 application withdrawn            8 preapproval request approved but not accepted
# Download every code so the raw copy stays complete. Codes 4-8 stay in the staged table too;
# they are removed later, during exploratory analysis, once the row counts are in view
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
# a whole number of dollars and is stored exactly on both sides. On 2026-12-12 the MA 2024 and
# 2025 downloads matched the API to the dollar for all 8 codes. The half-dollar tolerance only
# absorbs formatting noise: one missing loan moves a total by at least $5,000.
LOAN_AMOUNT_SUM_TOLERANCE_DOLLARS = 0.5

# Seeds: random_state=42 for samplers and models, as in the BA 810 labs
RANDOM_STATE = 42

# Test fixture: real rows sampled from one download by scripts/make_sample_fixture.py.
# Every action_taken code gets a floor of rows so tests see rare outcomes such as code 7.
FIXTURE_SOURCE_CSV = RAW_DIR / "lar_MA_2025.csv"
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "sample_lar.csv"
FIXTURE_SAMPLE_ROWS = 500
FIXTURE_MIN_ROWS_PER_CODE = 10

# Staging: which columns are stored as numbers. Names are the snake_case staging names.
# Every column in neither list stays text, exactly as reported.
#
# These columns hold no placeholder codes (NA, Exempt, 1111, 8888, 9999) in the MA 2024-2025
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
# 1111 in 684 rows of MA 2024-2025 (counted 2026-12-12). There 1111 is probably a real count
# of homes, but any column holding 1111 stays text.
# Identifiers (lei, derived_msa_md, county_code, census_tract) stay text too: they are labels,
# not quantities, and county and tract codes must keep any leading zeros (e.g. 01001).
# derived_msa_md is the MSA/MD (Metropolitan Statistical Area / Division), the metro area;
# a census tract is a Census neighborhood of about 4,000 people.
INTEGER_COLUMNS = (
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
DECIMAL_COLUMNS = (
    "loan_amount",
    "tract_minority_population_percent",
    "tract_to_msa_income_percentage",
)
