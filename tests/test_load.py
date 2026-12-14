"""Tests for mortgagelens.load: CSV and JSON to Parquet, reading them back and the row-count check.

No network. Real data only:
- tests/fixtures/sample_lar.csv, 509 real MA 2025 rows (scripts/make_sample_fixture.py);
- two lender records copied verbatim from the API's filers response for 2025
  (data/raw/filers_2025.json, downloaded 2026-12-12).
"""

import json
import os
import shutil
from pathlib import Path

import pandas as pd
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
    lar = pd.read_parquet(load.lar_parquet_path(interim_dir, "MA", 2025))

    # pandas 3 names its text type "str" (pandas 2 showed "object")
    assert set(lar.dtypes.astype(str)) == {"str"}
    assert len(lar) == config.FIXTURE_ROWS


def test_lar_parquet_keeps_na_as_text_and_blank_cells_as_missing(interim_dir):
    lar = pd.read_parquet(load.lar_parquet_path(interim_dir, "MA", 2025))

    # Counted in the fixture on 2026-12-14: 298 discount_points cells hold the text 'NA'
    assert (lar["discount_points"] == "NA").sum() == 298
    # and 115 of its cells are blank in the CSV (a blank cell means missing)
    assert lar["discount_points"].isna().sum() == 115
    assert (lar == "").sum().sum() == 0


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
    filers = pd.read_parquet(load.filers_parquet_path(interim_dir, 2025)).sort_values("lei")

    # The two lenders' real values from the excerpt: LEI, year, name and their nationwide
    # 2025 LAR row counts (1,954 and 3,493), all stored as text
    assert filers.columns.tolist() == ["lei", "activity_year", "institution_name", "lar_count"]
    assert filers.values.tolist() == [
        ["1TMVIO1SD0RLIPEIW803", "2025", "Great Southern Bank", "1954"],
        ["20TVKH7M13MUBGE80C53", "2025", "Independent Bank", "3493"],
    ]


def test_read_interim_lar_stacks_every_file(interim_dir):
    # A second year's file: the fixture copied under another name (a copy of the same rows,
    # used here only to check that two files are stacked)
    fixture_2024 = interim_dir / "lar_MA_2024.parquet"
    shutil.copy(load.lar_parquet_path(interim_dir, "MA", 2025), fixture_2024)

    lar = load.read_interim_lar(interim_dir)

    assert len(lar) == 2 * config.FIXTURE_ROWS


def test_read_interim_lar_skips_the_staged_table(interim_dir):
    # The staged table lives in the same folder; a copy of the fixture stands in for it
    staged_path = interim_dir / config.LAR_STAGED_PATH.name
    shutil.copy(load.lar_parquet_path(interim_dir, "MA", 2025), staged_path)

    lar = load.read_interim_lar(interim_dir)

    assert len(lar) == config.FIXTURE_ROWS


def test_read_interim_filers_stacks_every_year(interim_dir):
    # A second year's file: the 2025 excerpt copied under another name, only to check stacking
    shutil.copy(load.filers_parquet_path(interim_dir, 2025), interim_dir / "filers_2024.parquet")

    filers = load.read_interim_filers(interim_dir)

    # The excerpt's 2 lenders, once per file
    assert len(filers) == 4
    assert filers.columns.tolist() == ["lei", "activity_year", "institution_name", "lar_count"]


def test_check_row_counts_passes_on_the_validated_total(interim_dir):
    lar = load.read_interim_lar(interim_dir)

    load.check_row_counts(lar, "interim LAR", {("MA", 2025): config.FIXTURE_ROWS})


def test_check_row_counts_flags_a_missing_row(interim_dir):
    lar = load.read_interim_lar(interim_dir)

    # The fixture's 509 rows, checked against a claimed total one row higher (510)
    with pytest.raises(load.RowCountError, match="interim LAR has 509 rows"):
        load.check_row_counts(lar, "interim LAR", {("MA", 2025): config.FIXTURE_ROWS + 1})
