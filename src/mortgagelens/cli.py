"""Command-line entry point: `uv run mortgagelens <command>` (Decision D-012).

Commands:
    data  Download HMDA rows and lender names per state and year, then check the
          downloads against the API's own counts. (Parquet and DuckDB loading come later.)

Reads:  command-line arguments; defaults from mortgagelens.config.
Writes: for `data`: data/raw/lar_{state}_{year}.csv, data/raw/filers_{year}.json and
        data/raw/agg_{state}_{year}.json (see mortgagelens.ingest).
"""

import argparse
import logging

from mortgagelens import config, ingest

logger = logging.getLogger(__name__)


def _parse_states(text: str) -> list[str]:
    """Turn "MA,ny" into ["MA", "NY"]."""
    return [state.strip().upper() for state in text.split(",") if state.strip()]


def _parse_years(text: str) -> list[int]:
    """Turn "2024,2025" into [2024, 2025]."""
    return [int(year) for year in text.split(",") if year.strip()]


def run_data(states: list[str], years: list[int]) -> None:
    """Download and validate HMDA data for every state and year.

    Args:
        states: Two-letter state codes, e.g. ["MA"].
        years: HMDA activity years, e.g. [2024, 2025].

    Raises:
        httpx.HTTPError: If a download still fails after every retry.
        ingest.DownloadValidationError: If a CSV does not match the API's counts.
    """
    for year in years:
        ingest.download_filers(year)
        for state in states:
            csv_path = ingest.download_lar(state, year)
            aggregations = ingest.fetch_aggregations(state, year)
            counts = ingest.validate_download(csv_path, aggregations)
            total_rows = sum(counts.values())
            logger.info("lar %s %d: %d rows in total", state, year, total_rows)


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
        "data", help="Download HMDA rows and check them against the API's counts."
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
