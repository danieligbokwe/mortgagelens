"""Tests for mortgagelens.features: no outcome or protected column can reach the model, and the
preprocessing fits on real rows.

The fitted tests use the cleaned fixture (151 real MA 2025 rows that pass every row filter;
see tests/conftest.py). It holds missing values in five of the numeric and band columns and
every reference category, so the imputers and the one-hot encoder all have work to do.
"""

import numpy as np
import pandas as pd
import pytest

from mortgagelens import config, features


@pytest.fixture(scope="module")
def X_and_y(lar_clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """The fixture's feature columns and outcome."""
    return features.split_features_target(lar_clean)


@pytest.fixture(scope="module")
def X_prepared(X_and_y: tuple[pd.DataFrame, pd.Series]) -> pd.DataFrame:
    """The fixture's features after the preprocessing is fit on them."""
    X, _ = X_and_y
    return features.build_preprocess_pipeline().fit_transform(X)


def test_no_feature_is_an_outcome_or_protected_column():
    assert set(features.FEATURE_COLUMNS) & set(features.POST_DECISION_COLUMNS) == set()
    assert set(features.FEATURE_COLUMNS) & set(features.OUTCOME_GIVEAWAY_COLUMNS) == set()
    assert set(features.FEATURE_COLUMNS) & set(features.PROTECTED_COLUMNS) == set()


def test_protected_columns_cover_every_demographic_column_the_cleaning_drops():
    assert set(config.DROPPED_DEMOGRAPHIC_DETAIL_COLUMNS) <= set(features.PROTECTED_COLUMNS)


def test_lender_and_census_tract_fields_are_not_features():
    tract_and_lender = ["lei", "lender_name", "census_tract", "county_code", *config.TRACT_COLUMNS]

    assert set(features.FEATURE_COLUMNS) & set(tract_and_lender) == set()


def test_split_features_target_returns_only_the_feature_columns(X_and_y, lar_clean):
    X, y = X_and_y

    assert list(X.columns) == features.FEATURE_COLUMNS
    assert len(X) == len(lar_clean)
    assert set(y) == {0, 1}


def test_split_features_target_fails_if_an_excluded_column_is_listed(lar_clean, monkeypatch):
    for excluded in ["action_taken", "preapproval", "derived_race", "applicant_age"]:
        monkeypatch.setattr(features, "FEATURE_COLUMNS", [*features.FEATURE_COLUMNS, excluded])

        with pytest.raises(ValueError, match=excluded):
            features.split_features_target(lar_clean)
        monkeypatch.undo()


def test_preprocessing_fills_every_missing_value(X_and_y, X_prepared):
    X, _ = X_and_y

    # The fixture has gaps to fill: 12 of its 151 rows miss at least one feature
    assert (~features.complete_rows(X)).sum() == 12
    assert len(X_prepared) == len(X)
    assert not X_prepared.isna().any().any()


def test_no_excluded_column_reaches_the_prepared_matrix(X_prepared):
    prepared_names = list(X_prepared.columns)

    for excluded in features.EXCLUDED_COLUMNS:
        assert [name for name in prepared_names if excluded in name] == [], excluded


def test_reference_categories_are_left_out(X_prepared):
    for column, reference in features.CAT_REFERENCES.items():
        assert f"cat__{column}_{reference}" not in X_prepared.columns
    # A category that isn't the reference keeps its column
    assert "cat__loan_purpose_32" in X_prepared.columns


def test_numeric_columns_are_standardized(X_prepared):
    numeric = [name for name in X_prepared.columns if not name.startswith("cat__")]

    assert np.allclose(X_prepared[numeric].mean(), 0)
    # StandardScaler divides by the population standard deviation (ddof=0)
    assert np.allclose(X_prepared[numeric].std(ddof=0), 1)


def test_loan_to_income_ratio_divides_dollars_by_thousands():
    # A $300,000 loan on an income of 100 (thousand dollars) is three times income
    loans_and_incomes = np.array([[300_000.0, 100.0], [150_000.0, 50.0], [90_000.0, 120.0]])

    ratios = features.loan_to_income_ratio(loans_and_incomes)

    assert ratios.shape == (3, 1)
    assert np.allclose(ratios.ravel(), [3.0, 3.0, 0.75])


def test_to_text_categories_keeps_missing_values_missing(X_and_y):
    X, _ = X_and_y
    bands = X[["debt_to_income_ratio"]]

    text = features.to_text_categories(bands)

    assert text["debt_to_income_ratio"].isna().sum() == bands["debt_to_income_ratio"].isna().sum()
    assert set(text["debt_to_income_ratio"].dropna()) <= set(config.DEBT_TO_INCOME_CATEGORIES)


def test_complete_rows_flags_rows_with_any_missing_feature(X_and_y):
    X, _ = X_and_y

    complete = features.complete_rows(X)

    assert complete.sum() == X.dropna().shape[0]


def test_reference_categories_cover_every_category_column():
    assert list(features.CAT_REFERENCES) == features.CAT_ATTRIBS


def test_loan_to_income_ratio_is_off_by_default(X_and_y, X_prepared):
    X, _ = X_and_y

    with_ratio = features.build_preprocess_pipeline(include_loan_to_income=True).fit_transform(X)

    ratio_column = "loan_to_income__loan_to_income_ratio"
    assert ratio_column not in X_prepared.columns
    assert ratio_column in with_ratio.columns
    assert len(with_ratio.columns) == len(X_prepared.columns) + 1


def test_to_text_categories_writes_whole_float_codes_as_integers():
    codes = pd.DataFrame({"loan_type": [2.0, 1.0, np.nan], "loan_purpose": [31, 32, 1]})

    text = features.to_text_categories(codes)

    assert text["loan_type"].tolist()[:2] == ["2", "1"]
    assert pd.isna(text.loc[2, "loan_type"])
    assert text["loan_purpose"].tolist() == ["31", "32", "1"]


def test_check_categories_fails_on_an_unknown_dti_band(X_and_y):
    X, _ = X_and_y
    preprocess_pipeline = features.build_preprocess_pipeline().fit(X)
    unknown_band = X.head(1).astype({"debt_to_income_ratio": "object"})
    unknown_band["debt_to_income_ratio"] = "35%-<40%"

    features.check_categories(preprocess_pipeline, X)
    with pytest.raises(ValueError, match="debt_to_income_ratio"):
        features.check_categories(preprocess_pipeline, unknown_band)


def test_every_input_has_a_label_in_words():
    assert set(features.FEATURE_LABELS) == set(features.FEATURE_COLUMNS)
    assert set(features.CATEGORY_FEATURE_LABELS) == set(features.CAT_ATTRIBS)
