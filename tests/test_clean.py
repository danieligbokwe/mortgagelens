"""Tests for staging in mortgagelens.clean (build_staging and write_staged_lar).

Staging makes only two changes: hyphenated column names become snake_case, and columns holding
no HMDA placeholder codes become numbers. These tests check exactly that, and that nothing else
changes: codes such as 'Exempt', 'NA', 1111, 8888 and 9999 survive as text, no row is lost and
no column is added. Placeholder codes and action_taken (the application's outcome) are
explained in mortgagelens.clean.

Each test stages tests/fixtures/sample_lar.csv (500 real MA 2025 rows, read as all text like
the raw Parquet files, blank cells missing). Expected values come from the same rows read with
Python's csv module, a different method from the pandas code under test.
"""

import csv
from collections import Counter
from pathlib import Path

import pandas as pd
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
def lar_raw() -> pd.DataFrame:
    """The fixture as the raw table: every column text, blank cells missing."""
    return pd.read_csv(config.FIXTURE_PATH, dtype=str, keep_default_na=False, na_values=[""])


@pytest.fixture(scope="module")
def lar(lar_raw: pd.DataFrame) -> pd.DataFrame:
    """The staged fixture table."""
    return clean.build_staging(lar_raw)


def stg_values(lar: pd.DataFrame, column: str) -> list:
    """List one staged column's values, with missing cells as None."""
    return [None if pd.isna(value) else value for value in lar[column]]


def snake_case(raw_name: str) -> str:
    """The staging name for a raw column: hyphens become underscores."""
    return raw_name.replace("-", "_")


def is_text(lar: pd.DataFrame, column: str) -> bool:
    """True if a staged column is still text."""
    # pandas 3 names its text type "str" (pandas 2 showed "object")
    return str(lar[column].dtype) == "str"


def test_rename_leaves_no_hyphens_and_keeps_expected_names(lar):
    # One example of each kind of hyphenated raw name
    expected_names = [
        "derived_msa_md",
        "open_end_line_of_credit",
        "co_applicant_age",
        "applicant_race_1",
        "aus_1",
        "denial_reason_1",
    ]

    assert [name for name in lar.columns if "-" in name] == []
    assert [name for name in expected_names if name not in lar.columns] == []


def test_no_column_is_added_or_dropped(lar, raw_header):
    # The public LAR schema has 99 columns (the same count test_ingest.py checks)
    assert len(raw_header) == 99
    assert list(lar.columns) == [snake_case(name) for name in raw_header]


def test_row_count_is_unchanged(lar, raw_rows):
    assert len(lar) == len(raw_rows) == config.FIXTURE_SAMPLE_ROWS


def test_code_free_columns_are_numbers_and_identifiers_stay_text(lar):
    assert lar["loan_amount"].dtype == "float64"
    assert lar["action_taken"].dtype == "Int32"
    assert lar["loan_type"].dtype == "Int32"
    assert lar["tract_population"].dtype == "Int32"
    for identifier in ["lei", "derived_msa_md", "county_code", "census_tract"]:
        assert is_text(lar, identifier)


def test_numeric_columns_equal_the_raw_values(lar, raw_header, raw_rows):
    numeric_raw_names = [name for name in raw_header if not is_text(lar, snake_case(name))]

    # config.INTEGER_COLUMNS holds 49 whole-number columns and config.DECIMAL_COLUMNS 3 decimal
    # ones (counted 2026-12-12)
    assert len(numeric_raw_names) == len(config.INTEGER_COLUMNS) + len(config.DECIMAL_COLUMNS)
    assert (len(config.INTEGER_COLUMNS), len(config.DECIMAL_COLUMNS)) == (49, 3)
    for raw_name in numeric_raw_names:
        # A blank cell is missing (None); every other cell is compared as a number
        expected = Counter(float(row[raw_name]) if row[raw_name] else None for row in raw_rows)
        staged = Counter(stg_values(lar, snake_case(raw_name)))
        assert staged == expected, raw_name


def test_text_columns_are_unchanged(lar, raw_header, raw_rows):
    text_raw_names = [name for name in raw_header if is_text(lar, snake_case(name))]

    for raw_name in text_raw_names:
        expected = Counter(row[raw_name] if row[raw_name] else None for row in raw_rows)
        assert Counter(stg_values(lar, snake_case(raw_name))) == expected, raw_name


@pytest.mark.parametrize(
    ("column", "raw_name", "code", "expected_rows"),
    [
        # Counted from the fixture with the csv module on 2026-12-12.
        # 'Exempt' means a small lender legally skipped the field; 'NA' means not applicable;
        # aus-1 is the automated underwriting system, the software that screens an application.
        # 35 fixture rows come from lenders that reported 'Exempt'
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
def test_codes_survive_as_text(lar, raw_rows, column, raw_name, code, expected_rows):
    raw_count = sum(1 for row in raw_rows if row[raw_name] == code)

    stg_count = (lar[column] == code).sum()

    assert raw_count == expected_rows
    assert stg_count == raw_count


def test_a_non_numeric_value_in_a_numeric_column_fails_loudly(lar_raw):
    broken = lar_raw.copy()
    # 'NA' is a placeholder code; it must stop staging instead of silently becoming missing
    broken.loc[0, "loan_type"] = "NA"

    with pytest.raises(ValueError, match="column loan_type"):
        clean.build_staging(broken)


def test_empty_text_in_a_numeric_column_fails_loudly(lar_raw):
    broken = lar_raw.copy()
    # Empty text (not a missing cell) must stop staging, as 'NA' does
    broken.loc[0, "loan_type"] = ""

    with pytest.raises(ValueError, match="column loan_type"):
        clean.build_staging(broken)


def test_the_raw_table_is_not_changed(lar_raw):
    columns_before = list(lar_raw.columns)

    clean.build_staging(lar_raw)

    assert list(lar_raw.columns) == columns_before
    assert is_text(lar_raw, "loan_type")


def test_staged_parquet_keeps_the_column_types(lar, tmp_path: Path):
    parquet_path = clean.write_staged_lar(lar, tmp_path / "lar.parquet")

    reread = pd.read_parquet(parquet_path)

    assert reread.dtypes.astype(str).tolist() == lar.dtypes.astype(str).tolist()
    assert len(reread) == config.FIXTURE_SAMPLE_ROWS
