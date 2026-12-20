"""Split the cleaned table into training and test rows (by year or at random), or sample it.

The headline evaluation splits by year, so the model is always scored on a later year than it
learned from, as it will be in the app. The random split, stratified on the outcome, is the
usual comparison: it mixes the years, so it shows how much easier a test set is when it comes
from the same years as the training rows.

Reads:  the cleaned LAR table, passed in by the caller.
Writes: nothing.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from mortgagelens import config


def split_by_year(
    lar: pd.DataFrame, train_years: tuple[int, ...], test_year: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Take the training rows from some years and the test rows from a later one.

    Args:
        lar: The cleaned LAR table, with activity_year.
        train_years: The years to learn from, e.g. config.TRAIN_YEARS.
        test_year: The year to score, e.g. config.VALIDATION_YEAR or config.TEST_YEAR.

    Returns:
        The training rows and the test rows.

    Raises:
        ValueError: If the test year is not after every training year, which would let the
            model learn from the future.
    """
    if test_year <= max(train_years):
        raise ValueError(f"test year {test_year} must come after the training years {train_years}")
    train = lar[lar["activity_year"].isin(train_years)]
    test = lar[lar["activity_year"] == test_year]
    return train, test


def random_split(lar: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the rows at random, keeping the denial rate the same on both sides.

    Args:
        lar: The cleaned LAR table, with denied.

    Returns:
        The training rows (75%) and the test rows (25%).
    """
    train, test = train_test_split(
        lar,
        test_size=config.RANDOM_SPLIT_TEST_SHARE,
        random_state=config.SPLIT_RANDOM_STATE,
        stratify=lar[config.TARGET],
    )
    return train, test


def stratified_sample(lar: pd.DataFrame, n_rows: int) -> pd.DataFrame:
    """Draw about n_rows rows, keeping the denial rate, or return every row if there are fewer.

    Args:
        lar: Cleaned rows, with denied.
        n_rows: The sample size.

    Returns:
        The sample.
    """
    if len(lar) <= n_rows:
        return lar
    share = n_rows / len(lar)
    return lar.groupby(config.TARGET, group_keys=False).sample(
        frac=share, random_state=config.RANDOM_STATE
    )
