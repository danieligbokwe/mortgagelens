"""Command-line entry point: `uv run mortgagelens <command>` (Decision D-012).

Commands:
    data  Download HMDA rows and lender names per state and year, check the downloads
          against the API's own counts, convert them to Parquet, load them into DuckDB
          and build the staging view stg_lar: the raw rows with snake_case names, and
          numbers for columns holding no placeholder codes (NA, Exempt, 1111, 8888,
          9999) in the MA 2024-2025 data (Decision D-017).

Reads:  command-line arguments; defaults from mortgagelens.config.
Writes: for `data`: data/raw/lar_{state}_{year}.csv, data/raw/filers_{year}.json,
        data/raw/agg_{state}_{year}.json (see mortgagelens.ingest);
        data/interim/*.parquet (see mortgagelens.load); views raw_lar, raw_filers and
        stg_lar in data/hmda.duckdb (see mortgagelens.load and mortgagelens.clean).
"""

import argparse
import logging

import duckdb

from mortgagelens import clean, config, ingest, load

logger = logging.getLogger(__name__)


def _parse_states(text: str) -> list[str]:
    """Turn "MA,ny" into ["MA", "NY"]."""
    return [state.strip().upper() for state in text.split(",") if state.strip()]


def _parse_years(text: str) -> list[int]:
    """Turn "2024,2025" into [2024, 2025]."""
    return [int(year) for year in text.split(",") if year.strip()]


def download_and_convert(states: list[str], years: list[int]) -> dict[tuple[str, int], int]:
    """Download, validate and convert to Parquet the HMDA data for every state and year.

    Args:
        states: Two-letter state codes, e.g. ["MA"].
        years: HMDA activity years, e.g. [2024, 2025].

    Returns:
        Validated row counts keyed by (state, year), for checking the warehouse views.

    Raises:
        httpx.HTTPError: If a download still fails after every retry.
        ingest.DownloadValidationError: If a CSV does not match the API's counts.
    """
    validated_rows: dict[tuple[str, int], int] = {}
    for year in years:
        filers_path = ingest.download_filers(year)
        filers_parquet = load.filers_parquet_path(config.INTERIM_DIR, year)
        load.convert_filers_to_parquet(filers_path, filers_parquet)
        for state in states:
            csv_path = ingest.download_lar(state, year)
            aggregations = ingest.fetch_aggregations(state, year)
            counts = ingest.validate_download(csv_path, aggregations)
            validated_rows[(state, year)] = sum(counts.values())
            logger.info("lar %s %d: %d rows in total", state, year, validated_rows[(state, year)])
            lar_parquet = load.lar_parquet_path(config.INTERIM_DIR, state, year)
            load.convert_lar_to_parquet(csv_path, lar_parquet)
    return validated_rows


def build_warehouse(validated_rows: dict[tuple[str, int], int]) -> None:
    """Create the raw and staging views in data/hmda.duckdb and check their row counts.

    Args:
        validated_rows: Row counts per (state, year) from download_and_convert.

    Raises:
        load.RowCountError: If raw_lar or stg_lar does not hold the validated rows.
    """
    with duckdb.connect(str(config.DUCKDB_PATH)) as con:
        load.create_raw_views(con, config.INTERIM_DIR)
        load.check_row_counts(con, "raw_lar", validated_rows)
        clean.build_staging(con)
        # Staging only renames and types columns (Decision D-017): it must keep every row
        load.check_row_counts(con, "stg_lar", validated_rows)


def run_data(states: list[str], years: list[int]) -> None:
    """Run the whole data step: download, validate, convert to Parquet, load and stage.

    Args:
        states: Two-letter state codes, e.g. ["MA"].
        years: HMDA activity years, e.g. [2024, 2025].
    """
    validated_rows = download_and_convert(states, years)
    build_warehouse(validated_rows)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with one subcommand per pipeline step.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="mortgagelens",
        description="Build the MortgageLens data, model and app from public HMDA data.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    data_parser = subparsers.add_parser(
        "data", help="Download and validate HMDA rows, then load and stage them in DuckDB."
    )
    # Defaults are written as text ("MA", "2024,2025") so --help shows them the way a user
    # types them; argparse runs string defaults through `type`, so they still become lists
    data_parser.add_argument(
        "--states",
        type=_parse_states,
        default=",".join(config.STATES),
        help="Comma-separated state codes (default: %(default)s).",
    )
    data_parser.add_argument(
        "--years",
        type=_parse_years,
        default=",".join(str(year) for year in config.YEARS),
        help="Comma-separated activity years (default: %(default)s).",
    )
    return parser


def main() -> None:
    """Parse the command line and run the chosen command."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = build_parser().parse_args()
    if args.command == "data":
        run_data(args.states, args.years)
