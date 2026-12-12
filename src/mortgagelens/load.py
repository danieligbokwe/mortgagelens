"""Convert the validated raw downloads to Parquet and expose them as views in DuckDB.

The LAR (Loan/Application Register) is HMDA's file with one row per mortgage application;
the filers list maps each lender's LEI (Legal Entity Identifier, its 20-character ID) to
its name (see docs/PROJECT_BRIEF.md, section 3, Glossary).

Parquet is a compressed, column-based file format: DuckDB reads it far faster than CSV.
Every LAR column is kept as text (VARCHAR) here, so the interim files are a faithful copy
of the download; storing code-free columns as numbers is the staging step's job
(sql/staging/stg_lar.sql, run by mortgagelens.clean; Decision D-017).

DuckDB is not covered by the BA 810 materials, so this module follows the DuckDB docs
(https://duckdb.org/docs/data/parquet/overview, .../data/json/overview) and uses their
simplest standard calls (RULES.md 2.3).

Reads:  data/raw/lar_{state}_{year}.csv, data/raw/filers_{year}.json
Writes: data/interim/lar_{state}_{year}.parquet, data/interim/filers_{year}.parquet,
        views raw_lar and raw_filers in data/hmda.duckdb
"""

import logging
from pathlib import Path

import duckdb

from mortgagelens import config

logger = logging.getLogger(__name__)


class RowCountError(ValueError):
    """Raised when a warehouse view does not hold the row count validated at download."""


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


def _write_parquet(relation: duckdb.DuckDBPyRelation, parquet_path: Path) -> None:
    """Write a DuckDB query result to Parquet, via a .part file renamed only on success.

    Args:
        relation: The query result to save.
        parquet_path: Final file path; it appears only once the write is complete.
    """
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a .part file first: if the run is interrupted, only the .part file is left,
    # so _is_up_to_date never mistakes a half-written Parquet file for a finished one
    part_path = parquet_path.with_name(parquet_path.name + ".part")
    relation.write_parquet(str(part_path), compression=config.PARQUET_COMPRESSION)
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

    # all_varchar stops DuckDB guessing types from a sample: 'NA' and 'Exempt' sit inside
    # numeric columns, and codes such as county_code must keep any leading zeros
    query = "select * from read_csv($csv_path, header = true, all_varchar = true)"
    with duckdb.connect() as con:
        relation = con.sql(query, params={"csv_path": str(csv_path)})
        _write_parquet(relation, parquet_path)
    size_mb = parquet_path.stat().st_size / 1_000_000
    logger.info("%s: written (%.1f MB)", parquet_path.name, size_mb)
    return parquet_path


def convert_filers_to_parquet(json_path: Path, parquet_path: Path) -> Path:
    """Convert one year's lender list from JSON to Parquet, keeping every field.

    The API returns {"institutions": [{"lei", "name", "count", "period"}, ...]}: period is
    the activity year and count is the lender's nationwide number of LAR rows that year.
    All four fields are kept, so the raw layer stays a faithful copy (Decision D-009).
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

    # unnest turns the institutions list into one row per lender; the numbers are stored
    # as text like every raw LAR column, so both raw views are typed in the same place.
    # lar_count: the lender's nationwide LAR row count for that year.
    query = """
        select
            institution.lei as lei,
            cast(institution.period as varchar) as activity_year,
            institution.name as institution_name,
            cast(institution.count as varchar) as lar_count
        from (select unnest(institutions) as institution from read_json($json_path))
    """
    with duckdb.connect() as con:
        relation = con.sql(query, params={"json_path": str(json_path)})
        _write_parquet(relation, parquet_path)
    logger.info("%s: written", parquet_path.name)
    return parquet_path


def _quote_path(path: Path) -> str:
    """Write a path as a SQL string literal, for statements that cannot take parameters.

    CREATE VIEW cannot use bound parameters such as $path, so the path has to be written
    into the SQL text itself.

    Args:
        path: File path or glob pattern, e.g. data/interim/lar_*.parquet.

    Returns:
        The path in forward-slash form, wrapped in single quotes.
    """
    # SQL ends a string at a single quote, so a quote inside the path is doubled ('');
    # without this a folder like "Dan's files" would break the CREATE VIEW statement
    escaped = path.as_posix().replace("'", "''")
    return f"'{escaped}'"


def create_raw_views(con: duckdb.DuckDBPyConnection, interim_dir: Path) -> None:
    """Create or replace the views raw_lar and raw_filers over every interim Parquet file.

    The LAR files already carry activity_year and state_code columns, so rows from
    different files stay distinguishable after they are stacked into one view.

    Args:
        con: Open DuckDB connection, e.g. to data/hmda.duckdb.
        interim_dir: Folder holding lar_*.parquet and filers_*.parquet.
    """
    # A glob pattern is a file name with wildcards: * stands for any text, so
    # lar_*.parquet matches lar_MA_2024.parquet, lar_MA_2025.parquet and so on
    lar_glob = _quote_path(lar_parquet_path(interim_dir, "*", "*"))
    filers_glob = _quote_path(filers_parquet_path(interim_dir, "*"))
    # union_by_name matches columns across files by name; without it they are matched by
    # position, so a year that adds or reorders a column would put values under the wrong
    # name
    con.execute(
        f"create or replace view raw_lar as "
        f"select * from read_parquet({lar_glob}, union_by_name = true)"
    )
    con.execute(
        f"create or replace view raw_filers as "
        f"select * from read_parquet({filers_glob}, union_by_name = true)"
    )


def count_rows_by_state_year(
    con: duckdb.DuckDBPyConnection, view_name: str
) -> dict[tuple[str, int], int]:
    """Count rows per state and activity year in a LAR view (raw_lar or stg_lar).

    Args:
        con: Open DuckDB connection.
        view_name: Name of a view with state_code and activity_year columns.

    Returns:
        Row counts keyed by (state, year), e.g. {("MA", 2025): 247149}.
    """
    query = f"""
        select state_code, cast(activity_year as integer) as year, count(*) as row_count
        from {view_name}
        group by state_code, year
    """
    rows = con.execute(query).fetchall()
    return {(state, year): row_count for state, year, row_count in rows}


def check_row_counts(
    con: duckdb.DuckDBPyConnection, view_name: str, expected: dict[tuple[str, int], int]
) -> None:
    """Check that a LAR view holds exactly the rows validated against the API.

    Only the (state, year) pairs in `expected` are checked: the view may also hold files
    converted in an earlier run for other states or years.

    Args:
        con: Open DuckDB connection.
        view_name: Name of a LAR view, e.g. "raw_lar".
        expected: Validated row counts keyed by (state, year).

    Raises:
        RowCountError: If any pair's count differs from the validated total.
    """
    observed = count_rows_by_state_year(con, view_name)
    mismatches = []
    for (state, year), expected_count in sorted(expected.items()):
        observed_count = observed.get((state, year), 0)
        if observed_count != expected_count:
            mismatches.append(
                f"{state} {year}: {view_name} has {observed_count:,} rows, "
                f"validated download has {expected_count:,}"
            )
        else:
            logger.info("%s %s %d: %d rows, as validated", view_name, state, year, observed_count)
    if mismatches:
        raise RowCountError("\n  ".join(mismatches))
