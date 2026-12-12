"""Project-wide paths, settings and constants, in one place so no function hard-codes them.

HMDA (Home Mortgage Disclosure Act) is the US law that makes most mortgage lenders publish
a record of every application they receive (see docs/PROJECT_BRIEF.md, Glossary).

Reads:  nothing.
Writes: nothing.
"""

from pathlib import Path

# Paths: everything is relative to the repo root, so a clean clone works anywhere
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
# Interim: the raw files converted to Parquet, still all text (typing happens in staging)
INTERIM_DIR = DATA_DIR / "interim"
# Local DuckDB warehouse: views over the Parquet files, then the SQL models in sql/
DUCKDB_PATH = DATA_DIR / "hmda.duckdb"
SQL_DIR = REPO_ROOT / "sql"
STG_LAR_SQL_PATH = SQL_DIR / "staging" / "stg_lar.sql"
# Parquet compression. DuckDB's default, snappy, is built for speed and shrinks files only
# moderately; zstd takes a little longer to write but packs repetitive text (the same codes
# and labels on every row) much tighter, and still reads back quickly. With zstd, MA 2025
# goes from a 94 MB CSV to a 7.6 MB Parquet file.
PARQUET_COMPRESSION = "zstd"

# HMDA Data Browser API (FFIEC/CFPB); public, no key needed
API_BASE_URL = "https://ffiec.cfpb.gov/v2/data-browser-api/view/"

# Default scope for `mortgagelens data`: one state until the pipeline is proven (CLAUDE.md)
STATES = ("MA",)
YEARS = (2024, 2025)

# action_taken is the outcome of each application (see docs/PROJECT_BRIEF.md, Glossary):
#   1 loan originated                  5 file closed for incompleteness
#   2 approved but not accepted        6 purchased loan (bought from another lender)
#   3 application denied               7 preapproval request denied
#   4 application withdrawn            8 preapproval request approved but not accepted
# Decision D-009: download every code. Codes 4-8 stay in stg_lar too; Daniel removes them
# himself during EDA, where he sees how many rows that drops (D-016)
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

# Seeds: random_state=42 for samplers and models, as in the BA 810 labs (RULES.md 3.6)
RANDOM_STATE = 42

# Test fixture: real rows sampled from one download by scripts/make_sample_fixture.py.
# Every action_taken code gets a floor of rows so tests see rare outcomes such as code 7.
FIXTURE_SOURCE_CSV = RAW_DIR / "lar_MA_2025.csv"
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "sample_lar.csv"
FIXTURE_SAMPLE_ROWS = 500
FIXTURE_MIN_ROWS_PER_CODE = 10
