"""Tests for mortgagelens.predict: the saved model loads only with the scikit-learn that saved
it, bad numbers fail clearly, and the module runs without the charting and tuning
libraries.

Models are fit on the cleaned fixture (151 real MA 2025 rows, 23 of them denied).
"""

import json
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.pipeline import Pipeline

from mortgagelens import config, features, predict, train


@pytest.fixture(scope="module")
def X_and_y(lar_clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return features.split_features_target(lar_clean)


@pytest.fixture(scope="module")
def fitted_pipe(X_and_y) -> Pipeline:
    X, y = X_and_y
    return train.build_logit_pipeline(class_weight=None).fit(X, y)


def _save(tmp_path, pipe: Pipeline, scikit_learn_version: str, needs_imblearn: bool = False):
    model_path = tmp_path / "model.joblib"
    metadata_path = tmp_path / "metadata.json"
    joblib.dump(pipe, model_path)
    metadata = {
        "scikit_learn_version": scikit_learn_version,
        "needs_imblearn": needs_imblearn,
        "cost_threshold": 0.24,
    }
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    return model_path, metadata_path


def test_load_model_returns_the_pipeline_and_its_metadata(tmp_path, fitted_pipe, X_and_y):
    X, _ = X_and_y
    model_path, metadata_path = _save(tmp_path, fitted_pipe, sklearn.__version__)

    pipe, metadata = predict.load_model(model_path, metadata_path)

    assert metadata["cost_threshold"] == 0.24
    assert np.allclose(predict.predict_denial(pipe, X), predict.predict_denial(fitted_pipe, X))


def test_load_model_refuses_a_model_saved_by_another_scikit_learn(tmp_path, fitted_pipe):
    model_path, metadata_path = _save(tmp_path, fitted_pipe, "0.0.1")

    with pytest.raises(RuntimeError, match="scikit-learn 0.0.1"):
        predict.load_model(model_path, metadata_path)


def test_load_model_names_imbalanced_learn_when_the_model_needs_it(
    tmp_path, fitted_pipe, monkeypatch
):
    model_path, metadata_path = _save(tmp_path, fitted_pipe, sklearn.__version__, True)
    monkeypatch.setattr(predict, "find_spec", lambda name: None)

    with pytest.raises(RuntimeError, match="imbalanced-learn is not installed"):
        predict.load_model(model_path, metadata_path)


CHECKED_INPUTS = [*predict.POSITIVE_INPUTS, *predict.BOUNDED_INPUTS]


@pytest.mark.parametrize("bad_value", [0, -50, float("inf"), "lots"])
@pytest.mark.parametrize("column", CHECKED_INPUTS)
def test_predict_denial_refuses_a_number_that_is_not_positive(
    fitted_pipe, X_and_y, column, bad_value
):
    X, _ = X_and_y
    applicant = X.head(1).astype({column: "object"})
    applicant[column] = [bad_value]

    with pytest.raises(ValueError, match=f"{column} must be a positive number"):
        predict.predict_denial(fitted_pipe, applicant)


@pytest.mark.parametrize("column", predict.BOUNDED_INPUTS)
def test_predict_denial_refuses_a_number_above_its_limit(fitted_pipe, X_and_y, column):
    X, _ = X_and_y
    applicant = X.head(1).copy()
    applicant[column] = predict.BOUNDED_INPUTS[column] + 1

    with pytest.raises(ValueError, match=f"{column} must be at most"):
        predict.predict_denial(fitted_pipe, applicant)


def test_a_number_at_its_limit_is_scored(fitted_pipe, X_and_y):
    X, _ = X_and_y
    applicant = X.head(1).copy()
    applicant["loan_term"] = config.LOAN_TERM_MAX_MONTHS

    assert 0 < predict.predict_denial(fitted_pipe, applicant)[0] < 1


@pytest.mark.parametrize("column", CHECKED_INPUTS)
def test_missing_numbers_are_filled_by_the_pipeline(fitted_pipe, X_and_y, column):
    X, _ = X_and_y
    applicant = X.head(1).copy()
    applicant[column] = np.nan

    p_denied = predict.predict_denial(fitted_pipe, applicant)

    assert 0 < p_denied[0] < 1


def test_predict_for_evaluation_scores_an_unseen_category(fitted_pipe, X_and_y):
    X, _ = X_and_y
    later = X.head(3).copy()
    # 35620 is the HMDA code for the New York metro, which no Massachusetts row holds
    later["derived_msa_md"] = "35620"

    with pytest.raises(ValueError, match="derived_msa_md"):
        predict.predict_denial(fitted_pipe, later)
    assert predict.predict_for_evaluation(fitted_pipe, later).shape == (3,)


def test_predict_imports_without_charting_or_tuning_libraries():
    blocked = (
        "import sys\nfor name in ['matplotlib', 'optuna', 'imblearn']: sys.modules[name] = None\n"
    )
    code = blocked + "import mortgagelens.predict\n"

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr
