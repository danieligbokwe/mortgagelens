"""Fixtures shared by the test files: the real-row fixture at each stage, and real lender names.

tests/fixtures/sample_lar.csv holds 509 real MA 2025 rows (see scripts/make_sample_fixture.py).
It is read as all text, like the raw Parquet files, with blank cells missing.
"""

import pandas as pd
import pytest

from mortgagelens import clean, config


@pytest.fixture(scope="module")
def lar_raw() -> pd.DataFrame:
    """The fixture as the raw table: every column text, blank cells missing."""
    return pd.read_csv(config.FIXTURE_PATH, dtype=str, keep_default_na=False, na_values=[""])


@pytest.fixture(scope="module")
def lar_staged(lar_raw: pd.DataFrame) -> pd.DataFrame:
    """The staged fixture table."""
    return clean.build_staging(lar_raw)


@pytest.fixture(scope="module")
def filers_2025_excerpt() -> pd.DataFrame:
    """Two real lenders from the API's 2025 filers list, as load.read_interim_filers returns them.

    Copied from data/raw/filers_2025.json (downloaded 2026-12-12); lar_count is each lender's
    nationwide number of 2025 LAR rows. Every field is text, as in the interim files.
    """
    return pd.DataFrame(
        {
            "lei": ["549300FGXN1K3HLB1R50", "549300HW662MN1WU8550"],
            "activity_year": ["2025", "2025"],
            "institution_name": ["Rocket Mortgage, LLC", "United Wholesale Mortgage"],
            "lar_count": ["663472", "578838"],
        },
        dtype=str,
    )


@pytest.fixture(scope="module")
def lar_clean(lar_staged: pd.DataFrame, filers_2025_excerpt: pd.DataFrame) -> pd.DataFrame:
    """The whole cleaning run on the staged fixture."""
    return clean.build_clean_lar(lar_staged, filers_2025_excerpt)


@pytest.fixture(scope="module")
def lar_halves(lar_clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The cleaned fixture split into alternate rows, standing in for a training and a
    validation year in tests of the comparison steps. Each half holds about 11 denials."""
    return lar_clean.iloc[::2], lar_clean.iloc[1::2]
