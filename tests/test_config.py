"""Tests for mortgagelens.config: the single HMDA codes the notebooks use match their labels.

A code constant that drifted from its label dictionary would make a notebook select the wrong
rows while its table still showed the right words.
"""

from mortgagelens import config


def test_code_constants_name_the_labelled_codes():
    assert config.LOAN_PURPOSE_LABELS[config.HOME_PURCHASE_CODE] == "Home purchase"
    assert config.LOAN_PURPOSE_LABELS[config.CASH_OUT_REFINANCE_CODE] == "Cash-out refinance"
    assert config.PREAPPROVAL_LABELS[config.PREAPPROVAL_REQUESTED_CODE] == "Preapproval requested"
    payable_label = config.INITIALLY_PAYABLE_TO_INSTITUTION_LABELS[
        config.PAYABLE_NOT_APPLICABLE_CODE
    ]
    assert payable_label == "Not applicable"
    assert config.CREDIT_SCORE_TYPE_LABELS[config.CREDIT_SCORE_OTHER_MODEL_CODE] == "Other model"
    not_applicable_code = config.CREDIT_SCORE_NOT_APPLICABLE_CODE
    assert config.CREDIT_SCORE_TYPE_LABELS[not_applicable_code] == "Not applicable"


def test_reverse_mortgage_labels_cover_every_value_in_the_fixture(lar_staged):
    assert set(lar_staged["reverse_mortgage"]) <= set(config.REVERSE_MORTGAGE_LABELS)


def test_denial_reason_columns_are_kept_columns():
    assert set(config.DENIAL_REASON_COLUMNS) <= set(config.CLEANED_KEPT_COLUMNS)


def test_cra_income_levels_rise():
    assert (
        0
        < config.CRA_MODERATE_INCOME_FROM_PERCENT
        < config.CRA_MIDDLE_INCOME_FROM_PERCENT
        < config.CRA_UPPER_INCOME_FROM_PERCENT
    )


def test_debt_to_income_display_labels_cover_every_band_in_order():
    labels = config.DEBT_TO_INCOME_DISPLAY_LABELS

    assert list(labels) == list(config.DEBT_TO_INCOME_CATEGORIES)
    assert labels["36"] == "36%"
    assert labels[">60%"] == "Over 60%"
