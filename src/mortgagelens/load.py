"""Convert the validated raw downloads to Parquet files and read them back: the LAR as one
table, the lender lists as another.

The LAR (Loan/Application Register) is HMDA's file with one row per mortgage application;
the filers list maps each lender's LEI (Legal Entity Identifier, its 20-character ID) to
its name.

Parquet is a compressed, column-based file format: it is far smaller and faster to read
than CSV. Every LAR column is kept as text here, so the interim files are a faithful copy
of the download; storing columns with no placeholder codes as numbers is the staging step's job
(mortgagelens.clean). A blank cell in the CSV means the value is missing, so it is stored
as a missing value (null); the text 'NA' is something the lender reported, so it stays text.

This module follows the official pandas docs (read_csv, to_parquet, read_parquet), using
their simplest standard calls.

Reads:  data/raw/lar_{state}_{year}.csv, data/raw/filers_{year}.json,
        data/interim/lar_*_*.parquet and data/interim/filers_*.parquet (when reading the
        interim tables back)
Writes: data/interim/lar_{state}_{year}.parquet, data/interim/filers_{year}.parquet
"""

import json
import logging
from pathlib import Path

import pandas as pd

from mortgagelens import config

logger = logging.getLogger(__name__)


class RowCountError(ValueError):
    """Raised when a table does not hold the row count validated at download."""


def lar_parquet_path(interim_dir: Path, state: str, year: int | str) -> Path:
    """Build the interim Parquet path for one state's LAR in one year.

    The single place that knows the interim LAR file name. Passing "*" for state and year
    gives a glob pattern (a name with wildcards) that matches every LAR file.

    Args:
        interim_dir: Folder for interim files, normally config.INTERIM_DIR.
        state: Two-letter state code, e.g. "MA", or "*".
        year: HMDA activity year, e.g. 2025, or "*".

    Returns:
        interim_dir / "lar_{state}_{year}.parquet".
    """
    return interim_dir / f"lar_{state}_{year}.parquet"


def filers_parquet_path(interim_dir: Path, year: int | str) -> Path:
    """Build the interim Parquet path for one year's lender list.

    The single place that knows the interim filers file name; "*" for year gives the glob
    pattern that matches every year.

    Args:
        interim_dir: Folder for interim files, normally config.INTERIM_DIR.
        year: HMDA activity year, e.g. 2025, or "*".

    Returns:
        interim_dir / "filers_{year}.parquet".
    """
    return interim_dir / f"filers_{year}.parquet"


def _is_up_to_date(source_path: Path, target_path: Path) -> bool:
    """Return True if the target file exists and is newer than its source.

    Args:
        source_path: The file the target is built from.
        target_path: The file built from it.

    Returns:
        True when the target can be reused instead of rebuilt.
    """
    if not target_path.exists():
        return False
    return target_path.stat().st_mtime > source_path.stat().st_mtime


def write_parquet(table: pd.DataFrame, parquet_path: Path) -> None:
    """Write a table to Parquet, via a .part file renamed only on success.

    Args:
        table: The table to save.
        parquet_path: Final file path; it appears only once the write is complete.
    """
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a .part file first: if the run is interrupted, only the .part file is left,
    # so _is_up_to_date never mistakes a half-written Parquet file for a finished one
    part_path = parquet_path.with_name(parquet_path.name + ".part")
    table.to_parquet(
        part_path, engine="pyarrow", compression=config.PARQUET_COMPRESSION, index=False
    )
    part_path.replace(parquet_path)


def convert_lar_to_parquet(csv_path: Path, parquet_path: Path) -> Path:
    """Convert one LAR CSV to Parquet, reading every column as text.

    Skips the work if the Parquet file is newer than the CSV, so reruns are fast.

    Args:
        csv_path: A validated data/raw/lar_{state}_{year}.csv file.
        parquet_path: Where to write it, e.g. data/interim/lar_MA_2025.parquet.

    Returns:
        parquet_path.
    """
    if _is_up_to_date(csv_path, parquet_path):
        logger.info("%s: up to date, skipping", parquet_path.name)
        return parquet_path

    # dtype=str stops pandas guessing types: 'NA' and 'Exempt' sit inside numeric columns,
    # and codes such as county_code must keep any leading zeros. keep_default_na=False stops
    # pandas turning the text 'NA' into a missing value; na_values=[""] then marks only the
    # blank cells as missing. Without the second setting, blanks would become empty text.
    lar = pd.read_csv(csv_path, dtype=str, keep_default_na=False, na_values=[""])
    write_parquet(lar, parquet_path)
    size_mb = parquet_path.stat().st_size / 1_000_000
    logger.info("%s: written (%.1f MB)", parquet_path.name, size_mb)
    return parquet_path


def convert_filers_to_parquet(json_path: Path, parquet_path: Path) -> Path:
    """Convert one year's lender list from JSON to Parquet, keeping every field.

    The API returns {"institutions": [{"lei", "name", "count", "period"}, ...]}: period is
    the activity year and count is the lender's nationwide number of LAR rows that year.
    All four fields are kept, so the raw layer stays a faithful copy.
    Skips the work if the Parquet file is newer than the JSON.

    Args:
        json_path: A data/raw/filers_{year}.json file.
        parquet_path: Where to write it, e.g. data/interim/filers_2025.parquet.

    Returns:
        parquet_path.
    """
    if _is_up_to_date(json_path, parquet_path):
        logger.info("%s: up to date, skipping", parquet_path.name)
        return parquet_path

    institutions = json.loads(json_path.read_text(encoding="utf-8"))["institutions"]
    # One row per lender. count and period stay text, like every raw LAR column, so the
    # interim file is a plain copy of the download
    filers = pd.DataFrame(
        {
            "lei": [institution["lei"] for institution in institutions],
            "activity_year": [str(institution["period"]) for institution in institutions],
            "institution_name": [institution["name"] for institution in institutions],
            "lar_count": [str(institution["count"]) for institution in institutions],
        },
        dtype=str,
    )
    write_parquet(filers, parquet_path)
    logger.info("%s: written", parquet_path.name)
    return parquet_path


def read_interim_lar(interim_dir: Path) -> pd.DataFrame:
    """Read every interim LAR Parquet file and stack them into one table.

    The LAR files already carry activity_year and state_code columns, so rows from
    different files stay distinguishable after they are stacked.

    Args:
        interim_dir: Folder holding lar_*.parquet, normally config.INTERIM_DIR.

    Returns:
        One table with every column as text.
    """
    # A glob pattern is a file name with wildcards: * stands for any text, so
    # lar_*_*.parquet matches lar_MA_2024.parquet, lar_MA_2025.parquet and so on
    parquet_paths = sorted(interim_dir.glob(lar_parquet_path(interim_dir, "*", "*").name))
    # concat matches columns across files by name; a year that adds or reorders a column
    # still puts every value under the right name
    return pd.concat([pd.read_parquet(path) for path in parquet_paths], ignore_index=True)


def read_interim_filers(interim_dir: Path) -> pd.DataFrame:
    """Read every interim lender list and stack them into one table.

    Args:
        interim_dir: Folder holding filers_*.parquet, normally config.INTERIM_DIR.

    Returns:
        One table with lei, activity_year, institution_name and lar_count, all text; one row
        per lender per year.
    """
    # filers_*.parquet matches filers_2024.parquet, filers_2025.parquet and so on
    parquet_paths = sorted(interim_dir.glob(filers_parquet_path(interim_dir, "*").name))
    return pd.concat([pd.read_parquet(path) for path in parquet_paths], ignore_index=True)


def count_rows_by_state_year(lar: pd.DataFrame) -> dict[tuple[str, int], int]:
    """Count rows per state and activity year in a LAR table (raw or staged).

    Args:
        lar: A table with state_code and activity_year columns.

    Returns:
        Row counts keyed by (state, year), e.g. {("MA", 2025): 247149}.
    """
    counts = lar.groupby(["state_code", "activity_year"], dropna=False).size()
    return {(state, int(year)): int(count) for (state, year), count in counts.items()}


def check_row_counts(
    lar: pd.DataFrame, table_name: str, expected: dict[tuple[str, int], int]
) -> None:
    """Check that a LAR table holds exactly the rows validated against the API.

    Only the (state, year) pairs in `expected` are checked: the table may also hold files
    converted in an earlier run for other states or years.

    Args:
        lar: The LAR table to check, e.g. from read_interim_lar.
        table_name: Name used in messages, e.g. "interim LAR".
        expected: Validated row counts keyed by (state, year).

    Raises:
        RowCountError: If any pair's count differs from the validated total.
    """
    observed = count_rows_by_state_year(lar)
    mismatches = []
    for (state, year), expected_count in sorted(expected.items()):
        observed_count = observed.get((state, year), 0)
        if observed_count != expected_count:
            mismatches.append(
                f"{state} {year}: {table_name} has {observed_count:,} rows, "
                f"validated download has {expected_count:,}"
            )
        else:
            logger.info("%s %s %d: %d rows, as validated", table_name, state, year, observed_count)
    if mismatches:
        raise RowCountError("\n  ".join(mismatches))
