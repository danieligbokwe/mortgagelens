"""Tests for mortgagelens.split: the time split never trains on a later year, and the random
split and the stratified sample keep the denial rate.

The tests use the cleaned fixture (151 real MA 2025 rows). For the time split, its rows are
relabeled with three years in turn, as test_clean does for the metro recode, since only
activity_year matters to that split.
"""

import pandas as pd
import pytest

from mortgagelens import config, split


@pytest.fixture(scope="module")
def years_and_outcomes(lar_clean: pd.DataFrame) -> pd.DataFrame:
    """The cleaned fixture with its rows labeled 2023, 2024 and 2025 in turn."""
    years = [2023, 2024, 2025] * (len(lar_clean) // 3 + 1)
    return lar_clean.assign(activity_year=years[: len(lar_clean)])


def test_split_by_year_takes_each_side_from_its_years(years_and_outcomes):
    train, test = split.split_by_year(years_and_outcomes, (2023, 2024), 2025)

    assert set(train["activity_year"]) == {2023, 2024}
    assert set(test["activity_year"]) == {2025}
    assert len(train) + len(test) == len(years_and_outcomes)


def test_split_by_year_fails_when_the_test_year_is_not_later(years_and_outcomes):
    with pytest.raises(ValueError, match="must come after"):
        split.split_by_year(years_and_outcomes, (2023, 2025), 2024)


def test_config_years_run_in_time_order():
    assert max(config.TRAIN_YEARS) < config.VALIDATION_YEAR < config.TEST_YEAR
    assert max(config.FINAL_TRAIN_YEARS) < config.TEST_YEAR


def test_random_split_keeps_a_quarter_and_the_denial_rate(lar_clean):
    train, test = split.random_split(lar_clean)

    assert len(test) == pytest.approx(len(lar_clean) * config.RANDOM_SPLIT_TEST_SHARE, abs=1)
    assert set(train.index) & set(test.index) == set()
    test_rate = test[config.TARGET].mean()
    assert test_rate == pytest.approx(lar_clean[config.TARGET].mean(), abs=0.02)


def test_random_split_is_repeatable(lar_clean):
    _, first_test = split.random_split(lar_clean)
    _, second_test = split.random_split(lar_clean)

    assert first_test.index.equals(second_test.index)


def test_stratified_sample_keeps_the_denial_rate(lar_clean):
    sample = split.stratified_sample(lar_clean, n_rows=75)

    assert abs(len(sample) - 75) <= 1
    expected_rate = lar_clean[config.TARGET].mean()
    assert abs(sample[config.TARGET].mean() - expected_rate) < 0.01


def test_stratified_sample_returns_every_row_of_a_small_table(lar_clean):
    sample = split.stratified_sample(lar_clean, n_rows=10_000)

    pd.testing.assert_frame_equal(sample, lar_clean)
