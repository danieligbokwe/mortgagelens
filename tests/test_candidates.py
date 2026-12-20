"""Tests for mortgagelens.candidates: every candidate fits on real rows, sees only the model's
inputs, and resamples only while fitting.

The pipelines are fit on the cleaned fixture (151 real MA 2025 rows, 23 of them denied).
"""

import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.pipeline import Pipeline

from mortgagelens import candidates, config, features, predict, train

BUILDERS = {
    "logit": lambda: train.build_logit_pipeline(class_weight=None),
    "tree": candidates.build_tree_pipeline,
    "forest": candidates.build_forest_pipeline,
    "hgb": candidates.build_hgb_pipeline,
    "svm": candidates.build_svm_pipeline,
}


@pytest.fixture(scope="module")
def X_and_y(lar_clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return features.split_features_target(lar_clean)


@pytest.mark.parametrize("name", BUILDERS)
def test_each_candidate_fits_and_predicts_a_probability_per_row(name, X_and_y):
    X, y = X_and_y

    pipe = BUILDERS[name]().fit(X, y)
    p_denied = predict.predict_denial(pipe, X)

    assert candidates.model_step_name(pipe) == name
    assert p_denied.shape == (len(X),)
    assert ((p_denied >= 0) & (p_denied <= 1)).all()


@pytest.mark.parametrize("name", BUILDERS)
def test_no_excluded_column_reaches_any_candidate(name, lar_clean):
    X, y = features.split_features_target(lar_clean)
    # Fit on the whole cleaned table, outcome and protected columns included: the
    # preprocessing must pick out the model's inputs by name and drop everything else
    pipe = BUILDERS[name]().fit(lar_clean, y)

    preprocess = pipe.named_steps["preprocess"]
    # The fitted transformer lists the columns it drops under "remainder"
    used = {
        column
        for _, transformer, columns in preprocess.transformers_
        if transformer != "drop"
        for column in columns
    }
    assert used <= set(features.FEATURE_COLUMNS)
    prepared_names = " ".join(preprocess.get_feature_names_out())
    for column in features.EXCLUDED_COLUMNS:
        assert column not in prepared_names


def test_tree_models_add_the_loan_to_income_ratio_and_linear_models_do_not(X_and_y):
    X, y = X_and_y

    for name, builder in BUILDERS.items():
        names = builder().named_steps["preprocess"].fit(X, y).get_feature_names_out()
        has_ratio = "loan_to_income__loan_to_income_ratio" in names
        assert has_ratio == (name in {"tree", "forest", "hgb"})


def test_undersampling_shrinks_only_the_training_rows(X_and_y):
    X, y = X_and_y
    pipe = candidates.with_sampler(
        candidates.build_tree_pipeline(), RandomUnderSampler(random_state=config.RANDOM_STATE)
    )

    pipe.fit(X, y)

    # The tree learned from every denial and as many approvals
    assert pipe.named_steps["tree"].tree_.n_node_samples[0] == 2 * y.sum()
    assert predict.predict_denial(pipe, X).shape == (len(X),)


def test_smote_adds_denials_only_while_fitting(X_and_y):
    X, y = X_and_y
    pipe = candidates.with_sampler(
        candidates.build_tree_pipeline(), SMOTE(random_state=config.RANDOM_STATE)
    )

    pipe.fit(X, y)

    approvals = int((y == 0).sum())
    assert pipe.named_steps["tree"].tree_.n_node_samples[0] == 2 * approvals
    assert predict.predict_denial(pipe, X).shape == (len(X),)


def test_imbalance_variants_change_only_the_strategy():
    pipe = candidates.build_hgb_pipeline(learning_rate=0.1)

    variants = candidates.imbalance_variants(pipe)

    assert list(variants) == ["none", "class weights", "undersampling", "SMOTE"]
    assert variants["class weights"].named_steps["hgb"].class_weight == "balanced"
    assert variants["none"].named_steps["hgb"].class_weight is None
    assert "sampler" in variants["SMOTE"].named_steps
    for variant in variants.values():
        assert variant.named_steps["hgb"].learning_rate == 0.1


def test_class_weights_reach_the_svm_inside_its_calibration():
    weighted = candidates.with_class_weights(candidates.build_svm_pipeline())

    assert weighted.named_steps["svm"].estimator.class_weight == "balanced"


def test_calibrated_pipeline_keeps_the_sampler_inside_calibration(X_and_y):
    X, y = X_and_y
    pipe = candidates.with_sampler(
        candidates.build_hgb_pipeline(), RandomUnderSampler(random_state=config.RANDOM_STATE)
    )

    calibrated = candidates.calibrate(pipe).fit(X, y)

    assert list(calibrated.named_steps) == ["preprocess", "calibrated"]
    inner = calibrated.named_steps["calibrated"].calibrated_classifiers_[0].estimator
    assert list(inner.named_steps) == ["sampler", "hgb"]
    assert predict.predict_denial(calibrated, X).shape == (len(X),)


def test_final_pipeline_scores_one_applicant_typed_as_plain_values(X_and_y):
    X, y = X_and_y
    final_pipe = candidates.calibrate(candidates.build_hgb_pipeline()).fit(X, y)
    # What the app sends: plain numbers and codes, with the reference categories, which the
    # fixture holds
    applicant = pd.DataFrame(
        [
            {
                "loan_amount": 405_000,
                "property_value": 505_000,
                "income": 150,
                "loan_to_value_ratio": 80.0,
                "loan_term": 360,
                "loan_type": 1,
                "loan_purpose": 1,
                "occupancy_type": 1,
                "total_units": 1,
                "derived_msa_md": "14454",
                "debt_to_income_ratio": "20%-<30%",
            }
        ]
    )

    p_denied = predict.predict_denial(final_pipe, applicant)

    assert p_denied.shape == (1,)
    assert 0 <= p_denied[0] <= 1


def test_final_pipeline_refuses_a_metro_it_never_saw(X_and_y):
    X, y = X_and_y
    final_pipe = candidates.calibrate(candidates.build_hgb_pipeline()).fit(X, y)
    applicant = X.head(1).copy()
    applicant["derived_msa_md"] = "35620"

    with pytest.raises(ValueError, match="derived_msa_md"):
        predict.predict_denial(final_pipe, applicant)


def test_calibrate_returns_an_unfitted_copy():
    pipe = candidates.build_tree_pipeline()

    calibrated = candidates.calibrate(pipe)

    assert isinstance(calibrated, Pipeline)
    assert not hasattr(calibrated.named_steps["calibrated"], "calibrated_classifiers_")
    assert np.isclose(calibrated.named_steps["calibrated"].cv.n_splits, config.CALIBRATION_FOLDS)
