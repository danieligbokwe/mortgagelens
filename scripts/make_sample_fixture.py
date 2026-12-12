"""Build the small real-data test fixture: 500 rows sampled from the MA 2025 HMDA download.

Every action_taken code (the application's outcome; see docs/PROJECT_BRIEF.md, Glossary)
gets at least 10 rows, so tests see rare outcomes such as code 7 (preapproval denied, 238 of
247,149 rows); the remaining rows are split in proportion to each code's share. Rows are
copied unchanged, with all 99 columns and the header. The random seed is fixed
(config.RANDOM_STATE = 42, as in the BA 810 labs for samplers), so rerunning gives the same
file. Sizes and paths come from config.py (RULES.md 3.9).

Run with: uv run python scripts/make_sample_fixture.py  (after `uv run mortgagelens data`)

Reads:  data/raw/lar_MA_2025.csv
Writes: tests/fixtures/sample_lar.csv
"""

import csv
import logging
import random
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
    """Sample the fixture rows and write them."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    header, rows_by_code = read_rows_by_code(config.FIXTURE_SOURCE_CSV)
    group_sizes = {code: len(rows) for code, rows in rows_by_code.items()}
    allocation = allocate_sample_sizes(group_sizes)

    rng = random.Random(config.RANDOM_STATE)
    sampled_rows = []
    # Sorted codes give a fixed sampling order, so the seed always draws the same rows
    for code in sorted(rows_by_code):
        sampled_rows += rng.sample(rows_by_code[code], allocation[code])

    write_fixture(header, sampled_rows, config.FIXTURE_PATH)
    logger.info(
        "wrote %d rows to %s; rows per code: %s",
        len(sampled_rows),
        config.FIXTURE_PATH,
        allocation,
    )


if __name__ == "__main__":
    main()
