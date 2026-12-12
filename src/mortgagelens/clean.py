"""Stage the raw LAR table: tidy the column names and store numeric columns as numbers.

The LAR (Loan/Application Register) is HMDA's file with one row per mortgage application.
Staging is the first layer above the raw data: it makes the columns convenient to work with
without changing what they say. The staged table has exactly the rows of the raw table, with
every action_taken code. action_taken is what happened to the application: 1 loan originated,
2 approved but not accepted, 3 denied, 4 withdrawn by the applicant, 5 closed as incomplete,
6 loan purchased from another lender, 7-8 preapproval requests (denied / approved but not
accepted). Codes 4-8 stay here, so EDA (exploratory data analysis) can count the rows each
removal would drop before any are removed. Cleaning steps chosen during EDA will be added to
this module.

Only two changes are made:
1. Hyphens in column names become underscores ("derived_msa-md" -> derived_msa_md,
   "co-applicant_age" -> co_applicant_age, "aus-1" -> aus_1, ...). The MSA/MD is the
   Metropolitan Statistical Area / Division, the metro area; AUS is the automated
   underwriting system, the software a lender uses to screen an application.
2. Columns holding no placeholder codes in the MA 2024-2025 data are stored as numbers
   (config.INTEGER_COLUMNS and config.DECIMAL_COLUMNS). A placeholder code stands in for a
   missing value:
   - 'NA': not applicable
   - 'Exempt': a small lender legally skipped the field
   - 1111: Exempt, in code columns
   - 8888 / 9999: not applicable / no co-applicant, in age columns
Every other column stays exactly as reported, as text, codes included: how to treat each
code is decided column by column during EDA. config.py explains why identifiers and a few
code columns stay text.

The number conversion is strict on purpose: if a new state or year brings a code such as 'NA'
into one of the numeric columns, staging fails with an error naming the column, instead of
the code silently becoming a missing value.

This uses basic pandas as in the BA 810 labs; to_numeric and the nullable Int32 type follow
the pandas docs. What staging does is tested in tests/test_clean.py against real rows.

Reads:  the raw LAR table (every column text), e.g. from mortgagelens.load.read_interim_lar.
Writes: data/processed/lar.parquet (see write_staged_lar).
"""

import logging
from pathlib import Path

import pandas as pd

from mortgagelens import config, load

logger = logging.getLogger(__name__)


def _to_number(column: pd.Series, number_type: str) -> pd.Series:
    """Convert one text column to numbers, failing loudly on anything that is not a number.

    Args:
        column: A column of text; blank cells are missing values.
        number_type: "Int32" for whole numbers (empty cells allowed) or "float64" for decimals.

    Returns:
        The column as numbers; missing cells stay missing.

    Raises:
        ValueError: If a cell is not a number, or is not a whole number in an "Int32" column.
    """
    # pd.to_numeric turns empty text into a missing value without complaint, so it is
    # rejected here; blank cells in the raw table are already missing, never empty text
    if (column == "").any():
        raise ValueError(f"column {column.name} holds empty text, which is not a number")
    try:
        # pd.to_numeric raises on text such as 'NA'; its default, errors="raise", is what makes
        # staging strict
        numbers = pd.to_numeric(column, errors="raise")
        return numbers.astype(number_type)
    except (ValueError, TypeError) as error:
        raise ValueError(
            f"column {column.name} holds a value that is not a {number_type} number: {error}"
        ) from error


def build_staging(lar_raw: pd.DataFrame) -> pd.DataFrame:
    """Rename the columns to snake_case and store the numeric columns as numbers.

    Args:
        lar_raw: The raw LAR table, every column as text, with the original hyphenated names.

    Returns:
        A new table with the same rows and columns in the same order; the raw table is
        not changed.

    Raises:
        ValueError: If a column that should be numeric holds a value that is not a number.
    """
    lar = lar_raw.rename(columns=lambda name: name.replace("-", "_"))
    for column in config.INTEGER_COLUMNS:
        lar[column] = _to_number(lar[column], "Int32")
    for column in config.DECIMAL_COLUMNS:
        lar[column] = _to_number(lar[column], "float64")
    return lar


def write_staged_lar(lar: pd.DataFrame, parquet_path: Path) -> Path:
    """Save the staged LAR table as one Parquet file.

    Args:
        lar: The staged table from build_staging.
        parquet_path: Where to write it, normally config.LAR_PROCESSED_PATH.

    Returns:
        parquet_path.
    """
    load.write_parquet(lar, parquet_path)
    size_mb = parquet_path.stat().st_size / 1_000_000
    logger.info("%s: written (%.1f MB)", parquet_path.name, size_mb)
    return parquet_path
