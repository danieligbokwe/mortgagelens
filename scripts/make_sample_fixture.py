"""Build the small real-data test fixture: 500 rows sampled from the MA 2025 HMDA download,
then 9 more real rows, one for each rare case the cleaning tests need.

Every action_taken code (the application's outcome) gets at least 10 rows, so tests see rare
outcomes such as code 7 (preapproval denied, 238 of 247,149 rows); the remaining rows are split
in proportion to each code's share. Rows are copied unchanged, with all 99 columns and the
header. The random seed is fixed (config.RANDOM_STATE = 42, as in the BA 810 labs for
samplers), so rerunning gives the same file. Sizes and paths come from config.py.

The 9 extra rows cover cases a 500-row sample rarely holds once the cleaning filters have run
(see edge_case_checks). For each case the script takes the first row, by action code and then
file order, that passes the cleaning filters, matches the case and is not already in the
fixture, so these rows are the same on every run too.

Run with: uv run python scripts/make_sample_fixture.py  (after `uv run mortgagelens data`)

Reads:  data/raw/lar_MA_2025.csv
Writes: tests/fixtures/sample_lar.csv
"""

import csv
import logging
import math
import random
from collections.abc import Callable
from pathlib import Path

from mortgagelens import config

logger = logging.getLogger(__name__)


def read_rows_by_code(csv_path: Path) -> tuple[list[str], dict[str, list[list[str]]]]:
    """Read a LAR CSV and group its rows by action_taken.

    Args:
        csv_path: Path to a lar_{state}_{year}.csv file.

    Returns:
        (header, rows_by_code), where rows_by_code maps each code ("1".."8") to its rows
        in file order.
    """
    rows_by_code: dict[str, list[list[str]]] = {}
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.reader(csv_file)
        header = next(reader)
        code_index = header.index("action_taken")
        for row in reader:
            rows_by_code.setdefault(row[code_index], []).append(row)
    return header, rows_by_code


def allocate_sample_sizes(group_sizes: dict[str, int]) -> dict[str, int]:
    """Decide how many rows to sample per code: a fixed floor each, the rest by share.

    Args:
        group_sizes: Number of rows per action code in the full file.

    Returns:
        Rows to sample per code, adding up to exactly config.FIXTURE_SAMPLE_ROWS.
    """
    total_rows = sum(group_sizes.values())
    floor_rows = config.FIXTURE_MIN_ROWS_PER_CODE
    rows_left = config.FIXTURE_SAMPLE_ROWS - floor_rows * len(group_sizes)
    allocation = {
        code: floor_rows + rows_left * size // total_rows for code, size in group_sizes.items()
    }
    # Rounding down leaves a few rows unassigned; give them to the largest code
    largest_code = max(group_sizes, key=group_sizes.get)
    allocation[largest_code] += config.FIXTURE_SAMPLE_ROWS - sum(allocation.values())
    return allocation


def to_number(text: str) -> float:
    """Read a text cell as a number; placeholder codes such as 'NA' and 'Exempt' read as NaN.

    Args:
        text: One cell from the CSV.

    Returns:
        The number, or NaN, which is never greater than, less than or equal to anything.
    """
    try:
        return float(text)
    except ValueError:
        return math.nan


def passes_cleaning_filters(row: dict[str, str]) -> bool:
    """True if a text row would survive the row filters in mortgagelens.clean.

    Those filters keep decided applications for closed-end, first-lien, consumer loans on 1-4
    unit site-built homes; the kept values come from config.py.

    Args:
        row: One CSV row as {raw column name: text}.

    Returns:
        True if every filter keeps the row.
    """
    return (
        int(row["action_taken"]) in config.DECIDED_ACTION_CODES
        and row["reverse_mortgage"] in config.REVERSE_MORTGAGE_KEPT
        and row["business_or_commercial_purpose"] in config.BUSINESS_OR_COMMERCIAL_PURPOSE_KEPT
        and row["open-end_line_of_credit"] in config.OPEN_END_LINE_OF_CREDIT_KEPT
        and int(row["lien_status"]) in config.LIEN_STATUS_KEPT
        and row["total_units"] in config.TOTAL_UNITS_KEPT
        and int(row["construction_method"]) in config.CONSTRUCTION_METHOD_KEPT
    )


def edge_case_checks() -> dict[str, Callable[[dict[str, str]], bool]]:
    """Name each rare cleaning case and give a check that a text row is an example of it.

    Returns:
        {case description: function that takes a row and returns True for a match}, with
        config.FIXTURE_EDGE_CASE_ROWS entries.
    """
    not_applicable = config.NOT_APPLICABLE_CODE
    return {
        "loan-to-value ratio above the plausible maximum": lambda row: (
            to_number(row["loan_to_value_ratio"]) > config.LOAN_TO_VALUE_IMPOSSIBLE_ABOVE_PERCENT
        ),
        "negative income": lambda row: to_number(row["income"]) < 0,
        # 1111 here is a real income ($1,111,000), not the Exempt code, so it is written out
        "income of 1111 ($1,111,000)": lambda row: row["income"] == "1111",
        "no census tract in a known county": lambda row: (
            row["census_tract"] == not_applicable and row["county_code"] != not_applicable
        ),
        "no county": lambda row: row["county_code"] == not_applicable,
        "zero tract income ratio in a known tract": lambda row: (
            row["census_tract"] != not_applicable
            and to_number(row["tract_to_msa_income_percentage"]) == 0
        ),
        "Exempt property value": lambda row: row["property_value"] == config.EXEMPT_TEXT,
        "applicant age not applicable (8888)": lambda row: (
            row["applicant_age"] == config.AGE_NOT_APPLICABLE_CODE
        ),
        "loan term not applicable (NA)": lambda row: row["loan_term"] == not_applicable,
    }


def row_as_dict(header: list[str], row: list[str]) -> dict[str, str]:
    """Pair one CSV row with the header, giving {raw column name: text}."""
    return dict(zip(header, row, strict=True))


def rows_passing_filters(
    header: list[str], rows_by_code: dict[str, list[list[str]]]
) -> list[list[str]]:
    """List every row the cleaning filters keep, by action code and then file order.

    Args:
        header: Column names from the source file.
        rows_by_code: Every row, grouped by action code, from read_rows_by_code.

    Returns:
        The rows that pass passes_cleaning_filters, in a fixed order.
    """
    kept_rows = []
    # Sorted codes give a fixed order, so the same edge-case rows are picked on every run
    for code in sorted(rows_by_code):
        for row in rows_by_code[code]:
            if passes_cleaning_filters(row_as_dict(header, row)):
                kept_rows.append(row)
    return kept_rows


def pick_edge_case_rows(
    header: list[str], rows_by_code: dict[str, list[list[str]]], sampled_rows: list[list[str]]
) -> list[list[str]]:
    """Pick one real row per rare cleaning case.

    Args:
        header: Column names from the source file.
        rows_by_code: Every row, grouped by action code, from read_rows_by_code.
        sampled_rows: Rows already in the fixture, which are never picked again.

    Returns:
        One row per case, in the order of edge_case_checks.

    Raises:
        ValueError: If no row in the file matches a case.
    """
    candidates = rows_passing_filters(header, rows_by_code)
    picked_rows: list[list[str]] = []
    for case, matches in edge_case_checks().items():
        already_used = sampled_rows + picked_rows
        match = None
        # Take the first candidate that matches the case and is not in the fixture yet
        for row in candidates:
            if matches(row_as_dict(header, row)) and row not in already_used:
                match = row
                break
        if match is None:
            raise ValueError(f"no row in the file is an example of: {case}")
        picked_rows.append(match)
    return picked_rows


def write_fixture(header: list[str], rows: list[list[str]], fixture_path: Path) -> None:
    """Write the sampled rows to CSV with the original header.

    Args:
        header: Column names from the source file.
        rows: Sampled rows.
        fixture_path: Where to write the fixture.
    """
    fixture_path.parent.mkdir(parents=True, exist_ok=True)
    # "\n" endings match the source file and the repo's LF rule (.gitattributes)
    with fixture_path.open("w", newline="", encoding="utf-8") as fixture_file:
        writer = csv.writer(fixture_file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    """Sample the fixture rows, add the edge-case rows and write them."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    header, rows_by_code = read_rows_by_code(config.FIXTURE_SOURCE_CSV)
    group_sizes = {code: len(rows) for code, rows in rows_by_code.items()}
    allocation = allocate_sample_sizes(group_sizes)

    rng = random.Random(config.RANDOM_STATE)
    sampled_rows = []
    # Sorted codes give a fixed sampling order, so the seed always draws the same rows
    for code in sorted(rows_by_code):
        sampled_rows += rng.sample(rows_by_code[code], allocation[code])
    edge_case_rows = pick_edge_case_rows(header, rows_by_code, sampled_rows)
    # The tests count on config.FIXTURE_ROWS rows, so the cases and the setting must agree
    if len(edge_case_rows) != config.FIXTURE_EDGE_CASE_ROWS:
        raise ValueError(
            f"{len(edge_case_rows)} edge cases, but config.FIXTURE_EDGE_CASE_ROWS is "
            f"{config.FIXTURE_EDGE_CASE_ROWS}"
        )

    write_fixture(header, sampled_rows + edge_case_rows, config.FIXTURE_PATH)
    logger.info(
        "wrote %d sampled rows (per code: %s) and %d edge-case rows to %s",
        len(sampled_rows),
        allocation,
        len(edge_case_rows),
        config.FIXTURE_PATH,
    )


if __name__ == "__main__":
    main()
