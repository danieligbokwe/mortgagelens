"""Summary tables for exploring the cleaned LAR table: denial rates by group and lender names.

The helpers follow the BA 810 Lab 12 habit of writing a small function for work that repeats
(its print_scores and evaluate), and use pandas groupby as in the pandas docs.

Reads:  a cleaned LAR table, e.g. data/processed/lar.parquet, passed in by the caller.
Writes: nothing; every function returns a new table.
"""

import pandas as pd
from pandas.io.formats.style import Styler

MISSING_GROUP_NAME = "Missing"


def denial_rate_by(
    lar: pd.DataFrame, groups: pd.Series, labels: dict | None = None
) -> pd.DataFrame:
    """Count applications and denials in lar for each group.

    Args:
        lar: A cleaned LAR table with the denied column.
        groups: The group of each row, indexed like lar. It can be one of lar's columns or a
            Series built from one, such as income bands.
        labels: Optional dict from codes to words, used as the group names.

    Returns:
        A table with applications, denials and denial_rate for each group, in the groups'
        order. Rows with no group are counted as "Missing", at the bottom.
    """
    rates = lar.groupby(groups, observed=True, dropna=False)["denied"].agg(
        applications="size", denials="sum", denial_rate="mean"
    )
    group_names = []
    for group in rates.index:
        if pd.isna(group):
            group_names.append(MISSING_GROUP_NAME)
        elif labels is not None:
            group_names.append(labels[group])
        else:
            group_names.append(str(group))
    rates.index = pd.Index(group_names, name=groups.name)
    return rates


def show_rates(rates: pd.DataFrame) -> Styler:
    """Format a table from denial_rate_by for reading.

    Args:
        rates: A table from denial_rate_by.

    Returns:
        The table with commas in the counts and the denial rates as percents.
    """
    return rates.style.format({"applications": "{:,}", "denials": "{:,}", "denial_rate": "{:.1%}"})


def latest_lender_names(lar: pd.DataFrame) -> pd.Series:
    """Name each lender by the name it used in the latest year it appears.

    A few lenders change name between years, so grouping by name would split one lender in
    two; grouping by LEI and showing the latest name keeps it whole.

    Args:
        lar: A cleaned LAR table with lei, activity_year and lender_name.

    Returns:
        The latest name of each lender, indexed by LEI.
    """
    return lar.sort_values("activity_year").groupby("lei")["lender_name"].last()
