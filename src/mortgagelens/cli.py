"""Command-line entry point: `uv run mortgagelens <command>`.

Commands:
    data  Download HMDA rows and lender names per state and year, check the downloads
          against the API's own counts and convert them to Parquet. Then stage them as
          data/interim/lar_staged.parquet (every raw row, with snake_case names and
          numbers for columns holding no placeholder codes) and clean them into
          data/processed/lar.parquet (decided first-lien home loans, placeholder codes
          as missing values, the denied outcome and lender names), logging the row count
          after each cleaning step.
    train Train the baseline logistic regression on the cleaned table, score it on the
          validation and test years, and save the model, metrics, odds ratios and charts
          (see mortgagelens.train). Then compare and tune the candidate models, calibrate
          and test the winner, and save it with its reports (see mortgagelens.compare).
          --quick runs every search with a few settings only.
    fairness
          Compare denial rates and the final model's errors across race, ethnicity, sex
          and age groups: raw gaps, gaps after controls and the model's scores by group on
          the test year (see mortgagelens.fairness). Needs the cleaned table and the saved
          final model.

Reads:  command-line arguments; defaults from mortgagelens.config.
Writes: for `data`: data/raw/lar_{state}_{year}.csv, data/raw/filers_{year}.json,
        data/raw/agg_{state}_{year}.json (see mortgagelens.ingest);
        data/interim/lar_{state}_{year}.parquet, data/interim/filers_{year}.parquet
        (see mortgagelens.load);
        data/interim/lar_staged.parquet and data/processed/lar.parquet
        (see mortgagelens.clean).
        for `train`: models/baseline_logit.joblib, models/final_model.joblib,
        models/final_model_metadata.json, reports/metrics.json, reports/*.csv and
        reports/figures/*.png.
        for `fairness`: reports/fairness_raw.csv, reports/fairness_adjusted.csv,
        reports/fairness_model.csv, the fairness section of reports/metrics.json and
        reports/figures/fairness_*.png.
"""

import argparse
import logging

import pandas as pd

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
        Validated row counts keyed by (state, year), for checking the Parquet tables.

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


def build_staged_table(validated_rows: dict[tuple[str, int], int]) -> pd.DataFrame:
    """Stage the interim LAR files and save them as data/interim/lar_staged.parquet.

    Args:
        validated_rows: Row counts per (state, year) from download_and_convert.

    Returns:
        The staged table, for cleaning.

    Raises:
        load.RowCountError: If the interim or staged table does not hold the validated rows.
    """
    lar_raw = load.read_interim_lar(config.INTERIM_DIR)
    load.check_row_counts(lar_raw, "interim LAR", validated_rows)
    lar_staged = clean.build_staging(lar_raw)
    # Staging only renames and types columns, so it must keep every row
    load.check_row_counts(lar_staged, "staged LAR", validated_rows)
    clean.write_lar(lar_staged, config.LAR_STAGED_PATH)
    return lar_staged


def build_clean_table(lar_staged: pd.DataFrame) -> None:
    """Clean the staged table and save it as data/processed/lar.parquet.

    Args:
        lar_staged: The staged table from build_staged_table.

    Raises:
        ValueError: If a cleaning step finds a value or column it does not expect.
    """
    filers = load.read_interim_filers(config.INTERIM_DIR)
    lar = clean.build_clean_lar(lar_staged, filers)
    clean.write_lar(lar, config.LAR_PROCESSED_PATH)


def run_data(states: list[str], years: list[int]) -> None:
    """Run the whole data step: download, validate, convert to Parquet, stage and clean.

    Args:
        states: Two-letter state codes, e.g. ["MA"].
        years: HMDA activity years, e.g. [2024, 2025].
    """
    validated_rows = download_and_convert(states, years)
    lar_staged = build_staged_table(validated_rows)
    build_clean_table(lar_staged)


def run_fairness() -> None:
    """Run the fairness analysis on the cleaned table and the saved final model."""
    # Imported here because the fairness charts need matplotlib, a dev dependency the data
    # step does not need
    from mortgagelens import fairness, predict

    lar = pd.read_parquet(config.LAR_PROCESSED_PATH, columns=fairness.FAIRNESS_TABLE_COLUMNS)
    model, metadata = predict.load_model()
    logger.info(
        "fairness analysis on %d rows; the adjusted regression is refit %d times per group "
        "column; about %d minutes",
        len(lar),
        config.BOOTSTRAP_RESAMPLES,
        config.FAIRNESS_MINUTES_ESTIMATE,
    )
    fairness.run_fairness(lar, model, metadata["cost_threshold"])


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
        "data",
        help="Download and validate HMDA rows, convert them to Parquet, then stage and clean them.",
    )
    # Defaults are written as text ("MA", "2023,2024,2025") so --help shows them the way a user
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
    train_parser = subparsers.add_parser(
        "train",
        help="Train the baseline, compare and tune the candidate models, and test the winner.",
    )
    train_parser.add_argument(
        "--quick",
        action="store_true",
        help="Try only a few settings in each search, for a fast check of the whole run.",
    )
    subparsers.add_parser(
        "fairness",
        help="Compare denial rates and the final model's errors across groups of applicants.",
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
    elif args.command == "train":
        # Imported here because training needs matplotlib, optuna and imbalanced-learn, dev
        # dependencies the data step does not need
        from mortgagelens import candidates, compare, train

        minutes = (
            config.QUICK_TRAIN_MINUTES_ESTIMATE if args.quick else config.TRAIN_MINUTES_ESTIMATE
        )
        logger.info(
            "training the baseline, then tuning and comparing %d models; about %d minutes",
            len(candidates.MODEL_LABELS),
            minutes,
        )
        baseline = train.run_baseline()
        compare.run_comparison(baseline, quick=args.quick)
    elif args.command == "fairness":
        run_fairness()
