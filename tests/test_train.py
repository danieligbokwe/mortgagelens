"""Tests for mortgagelens.train: the pipeline fits on real rows and its coefficients come out as
labeled odds ratios.

The pipeline is fit on the cleaned fixture (151 real MA 2025 rows, 23 of them denied).
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from mortgagelens import features, predict, train


@pytest.fixture(scope="module")
def fitted_pipe(lar_clean: pd.DataFrame) -> Pipeline:
    """The unweighted baseline fit on the fixture."""
    X, y = features.split_features_target(lar_clean)
    return train.build_logit_pipeline(class_weight=None).fit(X, y)


def test_pipeline_predicts_a_probability_for_every_row(fitted_pipe, lar_clean):
    X, _ = features.split_features_target(lar_clean)

    p_denied = predict.predict_denial(fitted_pipe, X)

    assert p_denied.shape == (len(lar_clean),)
    assert ((p_denied > 0) & (p_denied < 1)).all()


def test_float_and_integer_codes_give_the_same_prediction(fitted_pipe, lar_clean):
    X, _ = features.split_features_target(lar_clean)
    # A row whose loan type is not the reference (1, conventional), so the code matters
    fha_row = X[X["loan_type"] == 2].head(1)
    as_float = fha_row.astype({"loan_type": "float64", "loan_purpose": "float64"})

    p_integer = predict.predict_denial(fitted_pipe, fha_row)
    p_float = predict.predict_denial(fitted_pipe, as_float)

    assert len(fha_row) == 1
    assert p_float == pytest.approx(p_integer)


def test_balanced_weights_raise_the_average_prediction(lar_clean, fitted_pipe):
    X, y = features.split_features_target(lar_clean)
    balanced_pipe = train.build_logit_pipeline(class_weight="balanced").fit(X, y)

    # Weighting denials up moves every probability toward denial on average
    unweighted_mean = predict.predict_denial(fitted_pipe, X).mean()
    assert predict.predict_denial(balanced_pipe, X).mean() > unweighted_mean


def test_odds_ratio_table_labels_every_coefficient(fitted_pipe):
    odds_ratios = train.odds_ratio_table(fitted_pipe)

    feature_count = len(fitted_pipe.named_steps["preprocess"].get_feature_names_out())
    assert len(odds_ratios) == feature_count
    assert odds_ratios["label"].notna().all()
    assert np.allclose(odds_ratios["odds_ratio"], np.exp(odds_ratios["coefficient"]))
    # Largest effect first
    assert odds_ratios["coefficient"].abs().is_monotonic_decreasing


@pytest.mark.parametrize(
    ("feature_name", "label"),
    [
        ("log__income", "Income (log)"),
        ("cat__loan_purpose_32", "Loan purpose: Cash-out refinance"),
        ("cat__derived_msa_md_44140", "Metro: Springfield, MA"),
        ("cat__debt_to_income_ratio_>60%", "DTI: Over 60%"),
        ("cat__total_units_3", "Units: 3 units"),
    ],
)
def test_feature_label_writes_names_in_words(feature_name, label):
    assert train.feature_label(feature_name) == label


def test_feature_label_fails_on_an_unknown_name():
    with pytest.raises(ValueError, match="no label"):
        train.feature_label("cat__lei_ABC")
