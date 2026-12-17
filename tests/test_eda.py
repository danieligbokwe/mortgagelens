"""Tests for mortgagelens.eda: denial rates by group and each lender's latest name.

The cleaned table comes from the real-row fixture (see tests/conftest.py). Expected counts are
taken from the same rows with collections.Counter, a different method from the pandas groupby
under test.
"""

from collections import Counter

import pandas as pd
import pytest

from mortgagelens import config, eda


def test_denial_rate_by_counts_each_group(lar_clean):
    applications = Counter(lar_clean["loan_type"])
    denials = Counter(lar_clean.loc[lar_clean["denied"] == 1, "loan_type"])

    rates = eda.denial_rate_by(lar_clean, lar_clean["loan_type"])

    for loan_type, count in applications.items():
        assert rates.loc[str(loan_type), "applications"] == count
        assert rates.loc[str(loan_type), "denials"] == denials[loan_type]
        assert rates.loc[str(loan_type), "denial_rate"] == pytest.approx(denials[loan_type] / count)


def test_denial_rate_by_names_groups_with_labels(lar_clean):
    rates = eda.denial_rate_by(lar_clean, lar_clean["loan_type"], config.LOAN_TYPE_LABELS)

    assert set(rates.index) <= set(config.LOAN_TYPE_LABELS.values())
    assert rates["applications"].sum() == len(lar_clean)


def test_denial_rate_by_keeps_band_order_and_puts_missing_last(lar_clean):
    rates = eda.denial_rate_by(lar_clean, lar_clean["debt_to_income_ratio"])
    bands = [band for band in config.DEBT_TO_INCOME_CATEGORIES if band in rates.index]

    assert rates.index.tolist() == [*bands, eda.MISSING_GROUP_NAME]
    # 4 fixture rows report no debt-to-income ratio
    assert rates.loc[eda.MISSING_GROUP_NAME, "applications"] == 4


def test_show_rates_writes_rates_as_percents(lar_clean):
    rates = eda.denial_rate_by(lar_clean, lar_clean["loan_type"])

    html = eda.show_rates(rates).to_html()

    assert f"{rates['denial_rate'].iloc[0]:.1%}" in html


def test_latest_lender_names_uses_the_latest_year():
    # One real lender that changed its name between the years, as in data/raw/filers_2024.json
    # and filers_2025.json (downloaded 2026-12-12)
    lar = pd.DataFrame(
        {
            "lei": ["549300HW662MN1WU8550", "549300HW662MN1WU8550"],
            "activity_year": [2025, 2024],
            "lender_name": ["United Wholesale Mortgage", "UNITED SHORE FINANCIAL SERVICES, LLC"],
        }
    )

    names = eda.latest_lender_names(lar)

    assert names.to_dict() == {"549300HW662MN1WU8550": "United Wholesale Mortgage"}
