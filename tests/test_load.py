"""Tests for mortgagelens.load: CSV and JSON to Parquet, the raw views and the row-count check.

No network. Real data only:
- tests/fixtures/sample_lar.csv, 500 real MA 2025 rows (scripts/make_sample_fixture.py);
- two lender records copied verbatim from the API's filers response for 2025
  (data/raw/filers_2025.json, downloaded 2026-12-12).
"""

import json
import os
import shutil
from pathlib import Path

import duckdb
import pytest

from mortgagelens import config, load


@pytest.fixture
def filers_2025_excerpt() -> dict:
    """Two real records from the API's filers response for 2025, copied verbatim.

    "period" is the activity year; "count" is the lender's nationwide LAR row count.
    """
    return {
        "institutions": [
            {
                "lei": "1TMVIO1SD0RLIPEIW803",
                "name": "Great Southern Bank",
                "count": 1954,
                "period": 2025,
            },
            {
                "lei": "20TVKH7M13MUBGE80C53",
                "name": "Independent Bank",
                "count": 3493,
                "period": 2025,
            },
        ],
        "servedFrom": "cache",
    }


@pytest.fixture
def interim_dir(tmp_path: Path, filers_2025_excerpt: dict) -> Path:
    """An interim folder holding the fixture's LAR and the filers excerpt as Parquet."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    csv_path = raw_dir / "lar_MA_2025.csv"
    shutil.copy(config.FIXTURE_PATH, csv_path)
    json_path = raw_dir / "filers_2025.json"
    json_path.write_text(json.dumps(filers_2025_excerpt), encoding="utf-8")

    interim = tmp_path / "interim"
    load.convert_lar_to_parquet(csv_path, load.lar_parquet_path(interim, "MA", 2025))
    load.convert_filers_to_parquet(json_path, load.filers_parquet_path(interim, 2025))
    return interim


def test_lar_parquet_keeps_every_row_and_column_as_text(interim_dir):
    parquet_path = str(load.lar_parquet_path(interim_dir, "MA", 2025))

    columns = duckdb.execute("describe select * from read_parquet($p)", {"p": parquet_path})
    column_types = {col_type for _, col_type, *_ in columns.fetchall()}
    row_count = duckdb.execute("select count(*) from read_parquet($p)", {"p": parquet_path})

    assert column_types == {"VARCHAR"}
    assert row_count.fetchone()[0] == config.FIXTURE_SAMPLE_ROWS


def test_lar_parquet_is_not_rebuilt_when_newer_than_the_csv(interim_dir, tmp_path):
    csv_path = tmp_path / "raw" / "lar_MA_2025.csv"
    parquet_path = load.lar_parquet_path(interim_dir, "MA", 2025)
    # Make the Parquet file clearly newer than the CSV (60 seconds), then remember its timestamp
    csv_mtime = csv_path.stat().st_mtime
    os.utime(parquet_path, (csv_mtime + 60, csv_mtime + 60))
    before = parquet_path.stat().st_mtime_ns

    load.convert_lar_to_parquet(csv_path, parquet_path)

    assert parquet_path.stat().st_mtime_ns == before


def test_filers_parquet_keeps_every_field_as_text(interim_dir):
    parquet_path = str(load.filers_parquet_path(interim_dir, 2025))

    query = "select * from read_parquet($p) order by lei"
    rows = duckdb.execute(query, {"p": parquet_path}).fetchall()

    # The two lenders' real values from the excerpt: LEI, year, name and their nationwide
    # 2025 LAR row counts (1,954 and 3,493), all stored as text
    assert rows == [
        ("1TMVIO1SD0RLIPEIW803", "2025", "Great Southern Bank", "1954"),
        ("20TVKH7M13MUBGE80C53", "2025", "Independent Bank", "3493"),
    ]


def test_raw_views_cover_the_interim_files(interim_dir):
    with duckdb.connect() as con:
        load.create_raw_views(con, interim_dir)

        lar_counts = load.count_rows_by_state_year(con, "raw_lar")
        filer_count = con.execute("select count(*) from raw_filers").fetchone()[0]

    assert lar_counts == {("MA", 2025): config.FIXTURE_SAMPLE_ROWS}
    # The filers excerpt holds 2 lenders
    assert filer_count == 2


def test_check_row_counts_passes_on_the_validated_total(interim_dir):
    with duckdb.connect() as con:
        load.create_raw_views(con, interim_dir)

        load.check_row_counts(con, "raw_lar", {("MA", 2025): config.FIXTURE_SAMPLE_ROWS})


def test_check_row_counts_flags_a_missing_row(interim_dir):
    with duckdb.connect() as con:
        load.create_raw_views(con, interim_dir)

        # The fixture's 500 rows, checked against a claimed total one row higher (501)
        with pytest.raises(load.RowCountError, match="raw_lar has 500 rows"):
            load.check_row_counts(con, "raw_lar", {("MA", 2025): config.FIXTURE_SAMPLE_ROWS + 1})
