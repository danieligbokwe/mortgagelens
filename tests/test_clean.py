"""Tests for the staging view in sql/staging/stg_lar.sql, run through mortgagelens.clean.

Staging makes only two changes (Decision D-017): hyphenated column names become
snake_case, and columns holding no HMDA placeholder codes become numbers. These tests
check exactly that, and that nothing else changes: codes such as 'Exempt', 'NA', 1111,
8888 and 9999 survive as text, no row is lost and no column is added. Placeholder codes
and action_taken are explained in docs/PROJECT_BRIEF.md, section 3, Glossary.

Each test builds stg_lar from the real SQL file over tests/fixtures/sample_lar.csv (500
real MA 2025 rows, read as all text like the raw Parquet files). Expected values come
from the same rows read with Python's csv module, a different method from the SQL.
"""

import csv
from collections import Counter
from collections.abc import Iterator

import duckdb
import pytest

from mortgagelens import clean, config


@pytest.fixture(scope="module")
def raw_header() -> list[str]:
    """The fixture's original column names, in file order."""
    with config.FIXTURE_PATH.open(newline="", encoding="utf-8") as csv_file:
        return next(csv.reader(csv_file))


@pytest.fixture(scope="module")
def raw_rows() -> list[dict[str, str]]:
    """The fixture's rows as dicts of text, read with the csv module."""
    with config.FIXTURE_PATH.open(newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


@pytest.fixture(scope="module")
def con() -> Iterator[duckdb.DuckDBPyConnection]:
    """An in-memory DuckDB with raw_lar holding the fixture and stg_lar built from the SQL file."""
    connection = duckdb.connect()
    # all_varchar mirrors the interim Parquet files, where every column is text. raw_lar is
    # a table here, not a view: CREATE VIEW cannot take the bound $csv_path parameter, so
    # without this the setup fails with "Unexpected prepared parameter".
    query = "select * from read_csv($csv_path, header = true, all_varchar = true)"
    connection.sql(query, params={"csv_path": str(config.FIXTURE_PATH)}).to_table("raw_lar")
    clean.build_staging(connection)
    yield connection
    connection.close()


def stg_column_types(con: duckdb.DuckDBPyConnection) -> dict[str, str]:
    """Map each stg_lar column to its DuckDB type, in view order."""
    return {name: col_type for name, col_type, *_ in con.execute("describe stg_lar").fetchall()}


def stg_values(con: duckdb.DuckDBPyConnection, column: str) -> Counter:
    """Count how often each value occurs in one stg_lar column."""
    return Counter(row[0] for row in con.execute(f"select {column} from stg_lar").fetchall())


def snake_case(raw_name: str) -> str:
    """The staging name for a raw column: hyphens become underscores."""
    return raw_name.replace("-", "_")


def test_rename_leaves_no_hyphens_and_keeps_expected_names(con):
    columns = stg_column_types(con)
    expected_names = [
        "derived_msa_md",
        "open_end_line_of_credit",
        "co_applicant_age",
        "applicant_race_1",
        "aus_1",
        "denial_reason_1",
    ]

    assert [name for name in columns if "-" in name] == []
    assert [name for name in expected_names if name not in columns] == []


def test_no_column_is_added_or_dropped(con, raw_header):
    columns = stg_column_types(con)

    # The public LAR schema has 99 columns (the same count test_ingest.py checks)
    assert len(raw_header) == 99
    assert list(columns) == [snake_case(name) for name in raw_header]


def test_row_count_is_unchanged(con, raw_rows):
    row_count = con.execute("select count(*) from stg_lar").fetchone()[0]

    assert row_count == len(raw_rows) == config.FIXTURE_SAMPLE_ROWS


def test_code_free_columns_are_numbers_and_identifiers_stay_text(con):
    columns = stg_column_types(con)

    assert columns["loan_amount"] == "DOUBLE"
    assert columns["action_taken"] == "INTEGER"
    assert columns["loan_type"] == "INTEGER"
    assert columns["tract_population"] == "INTEGER"
    for identifier in ["lei", "derived_msa_md", "county_code", "census_tract"]:
        assert columns[identifier] == "VARCHAR"


def test_numeric_columns_equal_the_raw_values(con, raw_header, raw_rows):
    columns = stg_column_types(con)
    numeric_raw_names = [name for name in raw_header if columns[snake_case(name)] != "VARCHAR"]

    for raw_name in numeric_raw_names:
        # A blank cell is read as NULL (None); every other cell is compared as a number
        expected = Counter(float(row[raw_name]) if row[raw_name] else None for row in raw_rows)
        assert stg_values(con, snake_case(raw_name)) == expected, raw_name


def test_text_columns_are_unchanged(con, raw_header, raw_rows):
    columns = stg_column_types(con)
    text_raw_names = [name for name in raw_header if columns[snake_case(name)] == "VARCHAR"]

    for raw_name in text_raw_names:
        expected = Counter(row[raw_name] if row[raw_name] else None for row in raw_rows)
        assert stg_values(con, snake_case(raw_name)) == expected, raw_name


@pytest.mark.parametrize(
    ("column", "raw_name", "code", "expected_rows"),
    [
        # 35 fixture rows come from lenders that reported 'Exempt' (counted 2026-12-12)
        ("loan_to_value_ratio", "loan_to_value_ratio", "Exempt", 35),
        # 145 fixture rows have no loan-to-value ratio to report ('NA')
        ("loan_to_value_ratio", "loan_to_value_ratio", "NA", 145),
        # 56 fixture rows have income 'NA'
        ("income", "income", "NA", 56),
        # 35 fixture rows carry 1111 (Exempt) in the code column aus-1
        ("aus_1", "aus-1", "1111", 35),
        # 52 fixture rows have co-applicant age 8888 (not applicable)
        ("co_applicant_age", "co-applicant_age", "8888", 52),
        # 247 fixture rows have co-applicant age 9999 (no co-applicant)
        ("co_applicant_age", "co-applicant_age", "9999", 247),
    ],
)
def test_codes_survive_as_text(con, raw_rows, column, raw_name, code, expected_rows):
    raw_count = sum(1 for row in raw_rows if row[raw_name] == code)
    query = f"select count(*) from stg_lar where {column} = $code"

    stg_count = con.execute(query, {"code": code}).fetchone()[0]

    assert raw_count == expected_rows
    assert stg_count == raw_count
