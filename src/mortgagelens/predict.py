"""Load the saved final model and predict the chance of denial, with checks on the inputs.

This is the module the app uses. It needs only scikit-learn and pandas, not the charting or
tuning libraries, so the API can install the main dependencies alone. A joblib file is a
pickle of scikit-learn objects and loads reliably only with the scikit-learn version that
saved it, so load_model checks the version recorded next to the model. A model that kept a
resampling step also needs imbalanced-learn, which the metadata records.

Reads:  models/final_model.joblib and models/final_model_metadata.json (load_model).
Writes: nothing.
"""

import json
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from mortgagelens import config, features

# Inputs that are logged inside the pipeline, so zero or a negative number can't be scored
POSITIVE_INPUTS = ["loan_amount", "property_value", "income"]
# Inputs with an upper limit as well: a positive number up to the limit
BOUNDED_INPUTS = {
    "loan_term": config.LOAN_TERM_MAX_MONTHS,
    "loan_to_value_ratio": config.LOAN_TO_VALUE_IMPOSSIBLE_ABOVE_PERCENT,
}


def load_model(
    model_path: Path = config.FINAL_MODEL_PATH, metadata_path: Path = config.FINAL_METADATA_PATH
) -> tuple[Pipeline, dict]:
    """Load the final model and the metadata saved with it.

    Args:
        model_path: The joblib file written by `mortgagelens train`.
        metadata_path: The JSON file written next to it.

    Returns:
        The fitted pipeline and the metadata (threshold, inputs, typical applicants, ...).

    Raises:
        RuntimeError: If the installed scikit-learn is not the version that saved the model,
            or the model needs imbalanced-learn and it is not installed.
    """
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    saved_version = metadata["scikit_learn_version"]
    if saved_version != sklearn.__version__:
        raise RuntimeError(
            f"the model was saved with scikit-learn {saved_version}, but {sklearn.__version__} "
            "is installed; install the saved version or retrain with `mortgagelens train`"
        )
    if metadata["needs_imblearn"] and find_spec("imblearn") is None:
        raise RuntimeError(
            "the model keeps an imbalanced-learn resampling step, but imbalanced-learn is not "
            "installed; install it with `uv sync` (the dev group)"
        )
    return joblib.load(model_path), metadata


@contextmanager
def unknown_categories_allowed() -> Iterator[None]:
    """Silence the encoder's warning about categories it never saw, inside a with block.

    Scoring a later year, or a search's validation rows, can bring a code the training rows
    never had: loan_purpose 5 (not applicable) appears only in 2025. The encoder scores such a
    row with the reference group's effect, which is the intended behavior there.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories")
        yield


def check_inputs(X: pd.DataFrame) -> None:
    """Fail clearly if a number input is not a positive number, or is above its limit.

    A missing value is allowed: the pipeline fills it with the training median.

    Args:
        X: Feature columns.

    Raises:
        ValueError: If loan_amount, property_value, income, loan_term or loan_to_value_ratio
            holds text, zero, a negative number or infinity, or if loan_term or
            loan_to_value_ratio is above its limit in BOUNDED_INPUTS.
    """
    for column in [*POSITIVE_INPUTS, *BOUNDED_INPUTS]:
        given = X[column][X[column].notna()]
        numbers = pd.to_numeric(given, errors="coerce")
        bad = given[numbers.isna() | ~np.isfinite(numbers) | (numbers <= 0)]
        if len(bad):
            raise ValueError(f"{column} must be a positive number, got {bad.iloc[0]!r}")
        limit = BOUNDED_INPUTS.get(column)
        if limit is not None and (numbers > limit).any():
            raise ValueError(
                f"{column} must be at most {limit}, got {given[numbers > limit].iloc[0]!r}"
            )


def predict_denial(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Predict each application's chance of denial, failing on inputs the model can't score.

    Args:
        pipe: A fitted pipeline whose first step, preprocess, comes from
            features.build_preprocess_pipeline.
        X: Feature columns.

    Returns:
        The probability of denial for each row.

    Raises:
        ValueError: If a number input is not a positive number or is above its limit, or a
            code or band is outside the categories the model was fit on.
    """
    check_inputs(X)
    features.check_categories(pipe.named_steps["preprocess"], X)
    return pipe.predict_proba(X)[:, 1]


def predict_for_evaluation(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Predict a later year's applications, letting unseen categories take the reference group.

    Args:
        pipe: A fitted pipeline that takes features.FEATURE_COLUMNS.
        X: Feature columns from a year after the training years.

    Returns:
        The probability of denial for each row.
    """
    with unknown_categories_allowed():
        return pipe.predict_proba(X)[:, 1]
