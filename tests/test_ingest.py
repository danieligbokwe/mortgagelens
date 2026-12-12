"""Tests for mortgagelens.ingest: query building, retries and the CSV-versus-API checks.

No network. Two kinds of real data are used:
- the API's aggregation responses for Massachusetts, all 8 action codes, one query for
  2024 and one for 2025, copied verbatim on 2026-12-12;
- tests/fixtures/sample_lar.csv, 500 real MA 2025 rows built by
  scripts/make_sample_fixture.py. Expected values for it are computed here with Python's
  csv module, a different method from the pandas code under test.
"""

import csv
import shutil
from pathlib import Path

import httpx
import pytest

from mortgagelens import config, ingest


@pytest.fixture
def ma_2024_aggregations() -> dict:
    """The API's real aggregations response for MA 2024, all 8 action codes."""
    return {
        "parameters": {"state": "MA", "actions_taken": "1,2,3,4,5,6,7,8"},
        "aggregations": [
            {"count": 4613, "sum": 1.764705e9, "actions_taken": "2"},
            {"count": 35712, "sum": 1.03213e10, "actions_taken": "3"},
            {"count": 172, "sum": 1.0055e8, "actions_taken": "7"},
            {"count": 19124, "sum": 1.039644e10, "actions_taken": "6"},
            {"count": 24863, "sum": 1.0962745e10, "actions_taken": "4"},
            {"count": 119673, "sum": 5.1658665e10, "actions_taken": "1"},
            {"count": 10325, "sum": 3.070465e9, "actions_taken": "5"},
            {"count": 590, "sum": 3.2616e8, "actions_taken": "8"},
        ],
        "servedFrom": "cache",
    }


@pytest.fixture
def ma_2025_aggregations() -> dict:
    """The API's real aggregations response for MA 2025, all 8 action codes."""
    return {
        "parameters": {"state": "MA", "actions_taken": "1,2,3,4,5,6,7,8"},
        "aggregations": [
            {"count": 5275, "sum": 2.001115e9, "actions_taken": "2"},
            {"count": 35105, "sum": 1.0487815e10, "actions_taken": "3"},
            {"count": 238, "sum": 1.2714e8, "actions_taken": "7"},
            {"count": 28457, "sum": 1.7254915e10, "actions_taken": "6"},
            {"count": 28509, "sum": 1.5521855e10, "actions_taken": "4"},
            {"count": 135614, "sum": 6.428061e10, "actions_taken": "1"},
            {"count": 12124, "sum": 4.28806e9, "actions_taken": "5"},
            {"count": 1827, "sum": 9.88875e8, "actions_taken": "8"},
        ],
        "servedFrom": "cache",
    }


def summarize_with_csv_module(csv_path: Path) -> tuple[dict[str, int], dict[str, float]]:
    """Count rows and sum loan_amount per action code with the csv module, as a cross-check."""
    counts: dict[str, int] = {}
    loan_amount_sums: dict[str, float] = {}
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            action_code = row["action_taken"]
            counts[action_code] = counts.get(action_code, 0) + 1
            loan_amount_sums[action_code] = loan_amount_sums.get(action_code, 0.0) + float(
                row["loan_amount"]
            )
    return counts, loan_amount_sums


def to_api_shape(counts: dict[str, int], loan_amount_sums: dict[str, float]) -> dict:
    """Arrange counts and sums the way the aggregations endpoint returns them."""
    entries = [
        {"count": counts[code], "sum": loan_amount_sums[code], "actions_taken": code}
        for code in counts
    ]
    return {"aggregations": entries}


@pytest.fixture
def fixture_copy(tmp_path: Path) -> Path:
    """A throwaway copy of the real-row fixture, so a failed validation can rename it."""
    copy_path = tmp_path / "lar_MA_2025.csv"
    shutil.copy(config.FIXTURE_PATH, copy_path)
    return copy_path


def http_status_error(status_code: int) -> httpx.HTTPStatusError:
    """Build the error httpx raises for a reply with this status code."""
    request = httpx.Request("GET", config.API_BASE_URL + "csv")
    response = httpx.Response(status_code, request=request)
    return httpx.HTTPStatusError(f"HTTP {status_code}", request=request, response=response)


# Query building


def test_build_query_params_requests_every_action_code():
    params = ingest.build_query_params("MA", 2025)

    assert params == {"states": "MA", "years": "2025", "actions_taken": "1,2,3,4,5,6,7,8"}


# Parsing the API's aggregations


def test_parse_aggregations_totals_match_published_counts(
    ma_2024_aggregations, ma_2025_aggregations
):
    counts_2024, _ = ingest.parse_aggregations(ma_2024_aggregations)
    counts_2025, sums_2025 = ingest.parse_aggregations(ma_2025_aggregations)

    # Totals over all 8 action codes, from the API for MA, copied 2026-12-12: 215,072 rows in
    # 2024 and 247,149 in 2025
    assert sum(counts_2024.values()) == 215_072
    assert sum(counts_2025.values()) == 247_149
    # MA 2025 denials (code 3): 35,105 applications whose loan amounts add up to
    # $10,487,815,000 (the API writes it as 1.0487815E10)
    assert counts_2025["3"] == 35_105
    assert sums_2025["3"] == 10_487_815_000


# Comparing counts and sums


def test_compare_counts_passes_when_every_count_matches(ma_2025_aggregations):
    expected, _ = ingest.parse_aggregations(ma_2025_aggregations)
    observed = dict(expected)

    assert ingest.compare_counts(observed, expected) == []


def test_compare_counts_flags_a_short_download(ma_2025_aggregations):
    expected, _ = ingest.parse_aggregations(ma_2025_aggregations)
    # A download cut off one row early: one denial missing
    observed = dict(expected)
    observed["3"] -= 1

    mismatches = ingest.compare_counts(observed, expected)

    assert mismatches == ["action_taken=3: CSV has 35,104 rows, API reports 35,105"]


def test_compare_counts_flags_an_action_code_missing_from_the_csv(ma_2025_aggregations):
    expected, _ = ingest.parse_aggregations(ma_2025_aggregations)
    # A download that only asked for codes 1-3 would lack codes 4-8 entirely
    observed = {code: count for code, count in expected.items() if code in {"1", "2", "3"}}

    mismatches = ingest.compare_counts(observed, expected)

    assert len(mismatches) == 5
    assert mismatches[0] == "action_taken=4: CSV has 0 rows, API reports 28,509"


def test_compare_sums_passes_when_every_sum_matches(ma_2024_aggregations):
    _, expected = ingest.parse_aggregations(ma_2024_aggregations)
    observed = dict(expected)

    assert ingest.compare_sums(observed, expected) == []


def test_compare_sums_flags_one_missing_loan(ma_2024_aggregations):
    _, expected = ingest.parse_aggregations(ma_2024_aggregations)
    # One missing $5,000 loan, the smallest public amount (see the tolerance in config.py)
    observed = dict(expected)
    observed["2"] -= 5_000

    mismatches = ingest.compare_sums(observed, expected)

    assert mismatches == [
        "action_taken=2: CSV loan_amount sum is 1,764,700,000, API reports 1,764,705,000"
    ]


# Summarizing and validating a real CSV (the fixture)


def test_fixture_has_every_action_code_and_all_columns():
    with config.FIXTURE_PATH.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.reader(csv_file))
    header, data_rows = rows[0], rows[1:]
    code_index = header.index("action_taken")

    # The public LAR schema has 99 columns
    assert len(header) == 99
    assert len(data_rows) == config.FIXTURE_SAMPLE_ROWS
    assert {row[code_index] for row in data_rows} == {str(code) for code in config.ACTION_CODES}


def test_summarize_csv_matches_the_csv_module():
    expected_counts, expected_sums = summarize_with_csv_module(config.FIXTURE_PATH)

    observed_counts, observed_sums = ingest.summarize_csv(config.FIXTURE_PATH)

    assert observed_counts == expected_counts
    assert observed_sums == expected_sums


def test_validate_download_passes_and_keeps_the_csv(fixture_copy):
    counts, loan_amount_sums = summarize_with_csv_module(fixture_copy)

    result = ingest.validate_download(fixture_copy, to_api_shape(counts, loan_amount_sums))

    assert result == counts
    assert fixture_copy.exists()


def test_validate_download_renames_a_mismatched_csv_to_invalid(fixture_copy):
    counts, loan_amount_sums = summarize_with_csv_module(fixture_copy)
    # The API claims one more denial than the file holds
    counts["3"] += 1

    with pytest.raises(ingest.DownloadValidationError, match="rerun the command"):
        ingest.validate_download(fixture_copy, to_api_shape(counts, loan_amount_sums))

    assert not fixture_copy.exists()
    assert fixture_copy.with_name("lar_MA_2025.csv.invalid").exists()


# Retrying network errors


def test_is_retryable_rejects_client_errors():
    assert not ingest._is_retryable(http_status_error(404))


def test_is_retryable_accepts_server_and_network_errors():
    assert ingest._is_retryable(http_status_error(503))
    assert ingest._is_retryable(httpx.ConnectError("connection refused"))


def test_with_retries_waits_longer_each_time_then_succeeds(monkeypatch):
    waits = []
    monkeypatch.setattr(ingest.time, "sleep", waits.append)
    outcomes = [httpx.ConnectError("down"), httpx.ConnectError("down"), "done"]

    def flaky_action():
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    assert ingest._with_retries(flaky_action, "test") == "done"
    # Two failures, so two waits: 5 s (config.FIRST_RETRY_WAIT_SECONDS), then double, 10 s
    assert waits == [5.0, 10.0]


def test_with_retries_gives_up_after_max_attempts(monkeypatch):
    waits = []
    monkeypatch.setattr(ingest.time, "sleep", waits.append)
    calls = []

    def always_down():
        calls.append(1)
        raise http_status_error(503)

    with pytest.raises(httpx.HTTPStatusError):
        ingest._with_retries(always_down, "test")
    assert len(calls) == config.MAX_ATTEMPTS
    # MAX_ATTEMPTS is 4, so 3 waits: 5 s, 10 s and 20 s, each double the one before
    assert waits == [5.0, 10.0, 20.0]


def test_with_retries_does_not_retry_a_client_error(monkeypatch):
    waits = []
    monkeypatch.setattr(ingest.time, "sleep", waits.append)
    calls = []

    def not_found():
        calls.append(1)
        raise http_status_error(404)

    with pytest.raises(httpx.HTTPStatusError):
        ingest._with_retries(not_found, "test")
    assert len(calls) == 1
    assert waits == []
