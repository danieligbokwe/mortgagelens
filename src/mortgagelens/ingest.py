"""Download HMDA loan-level rows, lender names and API counts, and check they agree.

HMDA (Home Mortgage Disclosure Act) data is the public record of US mortgage applications.
The LAR (Loan/Application Register) is HMDA's file with one row per mortgage application
(see docs/PROJECT_BRIEF.md, Glossary). This module downloads the LAR for one state and
year, plus the lender list, from the HMDA Data Browser API, then validates each download.

Why validate: the API publishes its own row count and total loan amount for each outcome
code (`action_taken`: 1 originated, 3 denied, ...; full list in config.ACTION_CODES and
the Glossary). The CSV's rows are grouped by `action_taken` and compared with those
numbers. Matching both shows the download is complete, not cut off or corrupted.

The HMDA API is not covered by the BA 810 materials, so this module follows the API's
official docs (https://ffiec.cfpb.gov/documentation/api/data-browser/) and the httpx and
DuckDB docs, using their simplest standard calls (RULES.md 2.3).

Reads:  the HMDA Data Browser API (csv, filers and aggregations endpoints).
Writes: data/raw/lar_{state}_{year}.csv (renamed to .csv.invalid if validation fails),
        data/raw/filers_{year}.json, data/raw/agg_{state}_{year}.json
"""

import json
import logging
import math
import time
from collections.abc import Callable
from pathlib import Path

import duckdb
import httpx

from mortgagelens import config

logger = logging.getLogger(__name__)


class DownloadValidationError(ValueError):
    """Raised when a downloaded CSV does not match the API's own counts."""


def build_query_params(state: str, year: int) -> dict[str, str]:
    """Build the API query for one state and year, with every action code.

    Args:
        state: Two-letter state code, e.g. "MA".
        year: HMDA activity year, e.g. 2025.

    Returns:
        Query parameters shared by the csv and aggregations endpoints.
    """
    # Decision D-009: ask for all action codes 1-8 so the raw layer mirrors the API
    action_codes = ",".join(str(code) for code in config.ACTION_CODES)
    return {"states": state, "years": str(year), "actions_taken": action_codes}


def _is_retryable(error: httpx.HTTPError) -> bool:
    """Return True for errors that may pass on their own: network failures and 5xx replies.

    Args:
        error: The error raised by httpx.

    Returns:
        False for client errors (4xx), which would fail the same way on every retry.
    """
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code >= 500
    return isinstance(error, httpx.TransportError)


# [T] (Python 3.12 generic syntax) says: this returns whatever type `action` returns
def _with_retries[T](action: Callable[[], T], description: str) -> T:
    """Run a network action, retrying with exponential backoff on network or server errors.

    Args:
        action: Function with no arguments that performs one attempt.
        description: Short label for log messages, e.g. "lar MA 2025".

    Returns:
        Whatever the successful attempt returns.

    Raises:
        httpx.HTTPError: If the error is not retryable, or the last attempt still fails.
    """
    for attempt in range(1, config.MAX_ATTEMPTS):
        try:
            return action()
        except httpx.HTTPError as error:
            if not _is_retryable(error):
                raise
            # Wait 5 s, 10 s, 20 s ... so a briefly overloaded server can recover
            wait_seconds = config.FIRST_RETRY_WAIT_SECONDS * 2 ** (attempt - 1)
            logger.warning(
                "%s: attempt %d failed (%s); retrying in %.0f s",
                description,
                attempt,
                error,
                wait_seconds,
            )
            time.sleep(wait_seconds)
    # Last attempt: any error now propagates to the caller
    return action()


def _make_client() -> httpx.Client:
    """Create an HTTP client pointed at the HMDA API with the configured timeouts."""
    timeout = httpx.Timeout(config.READ_TIMEOUT_SECONDS, connect=config.CONNECT_TIMEOUT_SECONDS)
    # The csv endpoint may answer 301 with a link to a prepared file on files.ffiec.cfpb.gov
    return httpx.Client(base_url=config.API_BASE_URL, timeout=timeout, follow_redirects=True)


def _stream_to_file(endpoint: str, params: dict[str, str], target_path: Path) -> None:
    """Stream one API response to disk, writing to a .part file renamed only on success.

    Args:
        endpoint: API endpoint relative to the base URL, e.g. "csv".
        params: Query parameters.
        target_path: Final file path; it appears only once the download is complete.
    """
    part_path = target_path.with_name(target_path.name + ".part")
    with _make_client() as client, client.stream("GET", endpoint, params=params) as response:
        response.raise_for_status()
        with part_path.open("wb") as part_file:
            for chunk in response.iter_bytes():
                part_file.write(chunk)
    part_path.replace(target_path)


def download_lar(state: str, year: int) -> Path:
    """Download all loan-level rows for one state and year as CSV.

    Skips the download if the final file already exists, so a rerun resumes where a
    previous run stopped (an interrupted file is left as .part and restarted).

    Args:
        state: Two-letter state code, e.g. "MA".
        year: HMDA activity year, e.g. 2025.

    Returns:
        Path to data/raw/lar_{state}_{year}.csv.
    """
    csv_path = config.RAW_DIR / f"lar_{state}_{year}.csv"
    if csv_path.exists():
        logger.info("lar %s %d: already downloaded, skipping (%s)", state, year, csv_path)
        return csv_path

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    params = build_query_params(state, year)
    start = time.perf_counter()
    # The lambda packages the call so _with_retries can repeat it on each attempt
    _with_retries(lambda: _stream_to_file("csv", params, csv_path), f"lar {state} {year}")
    size_mb = csv_path.stat().st_size / 1_000_000
    elapsed = time.perf_counter() - start
    logger.info("lar %s %d: %.1f MB in %.0f s", state, year, size_mb, elapsed)
    return csv_path


def download_filers(year: int) -> Path:
    """Download the lender list for one year.

    Each lender is identified in the LAR only by its LEI (Legal Entity Identifier, a
    20-character global ID for a company; see docs/PROJECT_BRIEF.md, Glossary); this list
    maps each LEI to the lender's name.

    Args:
        year: HMDA activity year, e.g. 2025.

    Returns:
        Path to data/raw/filers_{year}.json.
    """
    filers_path = config.RAW_DIR / f"filers_{year}.json"
    if filers_path.exists():
        logger.info("filers %d: already downloaded, skipping (%s)", year, filers_path)
        return filers_path

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    params = {"years": str(year)}
    # The lambda packages the call so _with_retries can repeat it on each attempt
    _with_retries(lambda: _stream_to_file("filers", params, filers_path), f"filers {year}")
    logger.info("filers %d: saved to %s", year, filers_path)
    return filers_path


def fetch_aggregations(state: str, year: int) -> dict:
    """Fetch the API's row count and loan-amount sum per action code, and save them.

    Always fetched fresh, so validation compares the CSV with the API as it is today.

    Args:
        state: Two-letter state code, e.g. "MA".
        year: HMDA activity year, e.g. 2025.

    Returns:
        The API's JSON response, with an "aggregations" list of
        {"actions_taken", "count", "sum"} entries.
    """

    def request_aggregations() -> dict:
        with _make_client() as client:
            response = client.get("aggregations", params=build_query_params(state, year))
            response.raise_for_status()
            return response.json()

    aggregations = _with_retries(request_aggregations, f"aggregations {state} {year}")
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    agg_path = config.RAW_DIR / f"agg_{state}_{year}.json"
    agg_path.write_text(json.dumps(aggregations, indent=2), encoding="utf-8")
    return aggregations


def parse_aggregations(aggregations: dict) -> tuple[dict[str, int], dict[str, float]]:
    """Split the API's aggregations response into counts and sums keyed by action code.

    Args:
        aggregations: JSON response from fetch_aggregations.

    Returns:
        (counts, loan_amount_sums), each keyed by action code as a string, e.g. "3".
    """
    # Keys stay strings ("3"), because that is how both the API and the all-text CSV
    # spell the code, so the two sides compare without any conversion
    counts = {}
    loan_amount_sums = {}
    for entry in aggregations["aggregations"]:
        action_code = entry["actions_taken"]
        counts[action_code] = int(entry["count"])
        loan_amount_sums[action_code] = float(entry["sum"])
    return counts, loan_amount_sums


def summarize_csv(csv_path: Path) -> tuple[dict[str, int], dict[str, float]]:
    """Count rows and sum loan_amount per action code in a downloaded CSV.

    Args:
        csv_path: Path to a lar_{state}_{year}.csv file.

    Returns:
        (counts, loan_amount_sums), each keyed by action code as a string, e.g. "3".
    """
    # all_varchar stops DuckDB guessing column types; only loan_amount is cast, to sum it.
    # $csv_path is a bound parameter: DuckDB fills it in safely from the dict below.
    query = """
        select
            action_taken,
            count(*) as row_count,
            sum(cast(loan_amount as double)) as loan_amount_sum
        from read_csv($csv_path, header = true, all_varchar = true)
        group by action_taken
    """
    rows = duckdb.execute(query, {"csv_path": str(csv_path)}).fetchall()
    counts = {action_code: row_count for action_code, row_count, _ in rows}
    loan_amount_sums = {action_code: amount_sum for action_code, _, amount_sum in rows}
    return counts, loan_amount_sums


def compare_counts(observed: dict[str, int], expected: dict[str, int]) -> list[str]:
    """List every action code whose row count differs between the CSV and the API.

    Args:
        observed: Row counts per action code found in the CSV.
        expected: Row counts per action code reported by the API.

    Returns:
        One readable message per mismatch; an empty list means every count matches exactly.
    """
    mismatches = []
    # The union (|) of both key sets also catches a code present on only one side
    for action_code in sorted(observed.keys() | expected.keys()):
        observed_count = observed.get(action_code, 0)
        expected_count = expected.get(action_code, 0)
        if observed_count != expected_count:
            mismatches.append(
                f"action_taken={action_code}: CSV has {observed_count:,} rows, "
                f"API reports {expected_count:,}"
            )
    return mismatches


def compare_sums(observed: dict[str, float], expected: dict[str, float]) -> list[str]:
    """List every action code whose loan_amount sum differs between the CSV and the API.

    Args:
        observed: loan_amount sums per action code found in the CSV.
        expected: loan_amount sums per action code reported by the API.

    Returns:
        One readable message per mismatch beyond config.LOAN_AMOUNT_SUM_TOLERANCE_DOLLARS; an empty
        list means every sum matches.
    """
    mismatches = []
    # The union (|) of both key sets also catches a code present on only one side
    for action_code in sorted(observed.keys() | expected.keys()):
        observed_sum = observed.get(action_code, 0.0)
        expected_sum = expected.get(action_code, 0.0)
        if not math.isclose(
            observed_sum,
            expected_sum,
            rel_tol=0.0,
            abs_tol=config.LOAN_AMOUNT_SUM_TOLERANCE_DOLLARS,
        ):
            mismatches.append(
                f"action_taken={action_code}: CSV loan_amount sum is {observed_sum:,.0f}, "
                f"API reports {expected_sum:,.0f}"
            )
    return mismatches


def validate_download(csv_path: Path, aggregations: dict) -> dict[str, int]:
    """Check a downloaded CSV against the API's counts and loan-amount sums.

    A CSV that fails is renamed to .csv.invalid, so the next run downloads it again
    instead of skipping it.

    Args:
        csv_path: Path to a lar_{state}_{year}.csv file.
        aggregations: JSON response from fetch_aggregations for the same state and year.

    Returns:
        Row counts per action code, for logging.

    Raises:
        DownloadValidationError: If any count or sum differs from the API.
    """
    expected_counts, expected_sums = parse_aggregations(aggregations)
    observed_counts, observed_sums = summarize_csv(csv_path)
    mismatches = compare_counts(observed_counts, expected_counts)
    mismatches += compare_sums(observed_sums, expected_sums)
    if mismatches:
        invalid_path = csv_path.with_name(csv_path.name + ".invalid")
        csv_path.replace(invalid_path)
        details = "\n  ".join(mismatches)
        raise DownloadValidationError(
            f"{csv_path.name} does not match the API:\n  {details}\n"
            f"Renamed it to {invalid_path.name}; rerun the command to download it again."
        )
    logger.info("%s: matches the API for every action code", csv_path.name)
    return observed_counts
