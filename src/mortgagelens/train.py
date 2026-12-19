"""Train and evaluate the baseline model: logistic regression on the application's own details.

The steps (logistic regression in a pipeline with coefficients as odds ratios, a
cost-based threshold, bootstrap intervals and class weights):
1. Fit two versions on 2023, one unweighted and one with class_weight="balanced", which
   weighs each denial about seven times as much as an approval, so both outcomes carry the
   same total weight. Score both on 2024 and keep the one with the higher PR-AUC.
2. On the 2024 predictions of the kept 2023-only model, find the threshold with the lowest
   cost per applicant.
3. Refit the kept version on 2023 and 2024 and score 2025 once, at that threshold, with
   bootstrap intervals, on all rows and on the rows with no missing feature.
4. For comparison, fit and score the same model on a random 75/25 split of all three years.
LogisticRegression keeps its default L2 penalty (C=1), so the odds ratios are slightly shrunk
toward 1; with about 145,000 training rows the shrinkage is small.

Reads:  data/processed/lar.parquet.
Writes: models/baseline_logit.joblib (the fitted pipeline), reports/metrics.json,
        reports/baseline_odds_ratios.csv, reports/figures/baseline_calibration.png and
        reports/figures/baseline_pr_curve.png.
"""

import json
import logging
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from mortgagelens import config, evaluate, features, plots, split

logger = logging.getLogger(__name__)

# class_weight for each version of the model compared on the validation year
CLASS_WEIGHT_VARIANTS = {"unweighted": None, "balanced": "balanced"}
DEFAULT_THRESHOLD = 0.5

# Words for the feature names in the odds ratio table
NUMERIC_FEATURE_LABELS = {
    "log__loan_amount": "Loan amount (log)",
    "log__property_value": "Property value (log)",
    "log__income": "Income (log)",
    "num__loan_to_value_ratio": "Loan-to-value ratio",
    "num__loan_term": "Loan term",
}
CATEGORY_FEATURE_LABELS = {
    "loan_type": ("Loan type", {str(code): name for code, name in config.LOAN_TYPE_LABELS.items()}),
    "loan_purpose": (
        "Loan purpose",
        {str(code): name for code, name in config.LOAN_PURPOSE_LABELS.items()},
    ),
    "occupancy_type": (
        "Occupancy",
        {str(code): name for code, name in config.OCCUPANCY_TYPE_LABELS.items()},
    ),
    "total_units": ("Units", {units: f"{units} units" for units in config.TOTAL_UNITS_KEPT}),
    "derived_msa_md": ("Metro", config.MSA_MD_NAMES),
    "debt_to_income_ratio": ("DTI", config.DEBT_TO_INCOME_DISPLAY_LABELS),
}


def build_logit_pipeline(class_weight: str | None) -> Pipeline:
    """Build the preprocessing and logistic regression as one pipeline.

    Args:
        class_weight: None to count every application once, or "balanced".

    Returns:
        An unfitted pipeline that takes features.FEATURE_COLUMNS and predicts denial.
    """
    logit = LogisticRegression(
        max_iter=config.LOGIT_MAX_ITER,
        class_weight=class_weight,
        random_state=config.RANDOM_STATE,
    )
    return Pipeline([("preprocess", features.build_preprocess_pipeline()), ("logit", logit)])


def predict_denial(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Predict each application's chance of denial, failing on a category the model never saw.

    Args:
        pipe: A fitted pipeline from build_logit_pipeline.
        X: Feature columns.

    Returns:
        The probability of denial for each row.

    Raises:
        ValueError: If a code or band is outside the categories the model was fit on.
    """
    features.check_categories(pipe.named_steps["preprocess"], X)
    return pipe.predict_proba(X)[:, 1]


def predict_for_evaluation(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Predict a later year's applications, letting unseen categories take the reference group.

    Args:
        pipe: A fitted pipeline from build_logit_pipeline.
        X: Feature columns from a year after the training years.

    Returns:
        The probability of denial for each row.
    """
    # A later year can bring a code the training years never had: loan_purpose 5 (not
    # applicable) appears only in 2025. Scoring it with the reference group's effect is the
    # intended behavior here, so the encoder's warning is silenced for this call only
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories")
        return pipe.predict_proba(X)[:, 1]


def fit_and_predict(
    lar_train: pd.DataFrame, lar_test: pd.DataFrame, class_weight: str | None
) -> tuple[Pipeline, np.ndarray, np.ndarray]:
    """Fit the pipeline on the training rows and predict the test rows.

    Args:
        lar_train: Cleaned rows to learn from.
        lar_test: Cleaned rows to score.
        class_weight: None or "balanced".

    Returns:
        The fitted pipeline, the test outcomes and the test predictions.
    """
    X_train, y_train = features.split_features_target(lar_train)
    X_test, y_test = features.split_features_target(lar_test)
    pipe = build_logit_pipeline(class_weight).fit(X_train, y_train)
    return pipe, y_test.to_numpy(), predict_for_evaluation(pipe, X_test)


def compare_class_weights(lar: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Fit each class-weight version on the training years and score the validation year.

    Each version gets its own lowest-cost threshold, because class weights push the
    probabilities up.

    Args:
        lar: The cleaned LAR table.

    Returns:
        The validation scores of each version, keyed by its name in CLASS_WEIGHT_VARIANTS.
    """
    lar_train, lar_validation = split.split_by_year(lar, config.TRAIN_YEARS, config.VALIDATION_YEAR)
    validation = {}
    for variant, class_weight in CLASS_WEIGHT_VARIANTS.items():
        _, y_validation, p_validation = fit_and_predict(lar_train, lar_validation, class_weight)
        threshold = evaluate.lowest_cost_threshold(y_validation, p_validation)
        validation[variant] = evaluate.classification_metrics(y_validation, p_validation, threshold)
        logger.info("validation %s: %s", variant, validation[variant])
    return validation


def score_test_year(
    lar: pd.DataFrame, class_weight: str | None, threshold: float
) -> tuple[Pipeline, dict, np.ndarray, np.ndarray]:
    """Refit on the final training years and score the test year once.

    Args:
        lar: The cleaned LAR table.
        class_weight: The version kept on the validation year.
        threshold: The lowest-cost threshold found on the validation year.

    Returns:
        The fitted pipeline; the test scores (at the threshold with bootstrap intervals, at
        0.5, with no model, on complete and incomplete rows, and the calibration table); and
        the test outcomes and predictions, for the charts.
    """
    lar_train, lar_test = split.split_by_year(lar, config.FINAL_TRAIN_YEARS, config.TEST_YEAR)
    pipe, y_test, p_test = fit_and_predict(lar_train, lar_test, class_weight)
    X_test, _ = features.split_features_target(lar_test)
    complete = features.complete_rows(X_test).to_numpy()
    test = {
        "train_rows": int(len(lar_train)),
        "at_cost_threshold": evaluate.classification_metrics(y_test, p_test, threshold),
        "intervals": evaluate.bootstrap_intervals(y_test, p_test, threshold),
        "at_default_threshold": evaluate.classification_metrics(y_test, p_test, DEFAULT_THRESHOLD),
        "cost_with_no_model": evaluate.cost_per_applicant(y_test, np.zeros_like(y_test)),
        "complete_row_share": float(complete.mean()),
        "complete_rows": evaluate.classification_metrics(
            y_test[complete], p_test[complete], threshold
        ),
        "incomplete_rows": evaluate.classification_metrics(
            y_test[~complete], p_test[~complete], threshold
        ),
        "calibration": evaluate.calibration_table(y_test, p_test).to_dict(orient="list"),
    }
    return pipe, test, y_test, p_test


def score_random_split(lar: pd.DataFrame, class_weight: str | None, threshold: float) -> dict:
    """Fit and score the same model on a random 75/25 split of every year.

    Args:
        lar: The cleaned LAR table.
        class_weight: The version kept on the validation year.
        threshold: The lowest-cost threshold found on the validation year.

    Returns:
        The test scores of the random split, with the number of training rows.
    """
    lar_train, lar_test = split.random_split(lar)
    _, y_test, p_test = fit_and_predict(lar_train, lar_test, class_weight)
    return {
        "train_rows": int(len(lar_train)),
        **evaluate.classification_metrics(y_test, p_test, threshold),
    }


def feature_label(feature_name: str) -> str:
    """Write a preprocessed column name in words, e.g. cat__loan_purpose_32 as
    "Loan purpose: Cash-out refinance".

    Args:
        feature_name: A name from the fitted ColumnTransformer's get_feature_names_out.

    Returns:
        The name in words.
    """
    if feature_name in NUMERIC_FEATURE_LABELS:
        return NUMERIC_FEATURE_LABELS[feature_name]
    column_and_value = feature_name.removeprefix("cat__")
    for column, (column_label, value_labels) in CATEGORY_FEATURE_LABELS.items():
        if column_and_value.startswith(column + "_"):
            value = column_and_value.removeprefix(column + "_")
            return f"{column_label}: {value_labels.get(value, value)}"
    raise ValueError(f"no label for feature {feature_name}")


def odds_ratio_table(pipe: Pipeline) -> pd.DataFrame:
    """List each coefficient as an odds ratio, largest absolute coefficient first.

    An odds ratio of 2 means twice the odds of denial: for a numeric feature, per standard
    deviation; for a category, against its reference group (features.CAT_REFERENCES).

    Args:
        pipe: A fitted pipeline from build_logit_pipeline.

    Returns:
        One row per preprocessed column: feature, label, coefficient and odds_ratio.
    """
    feature_names = pipe.named_steps["preprocess"].get_feature_names_out()
    coefficients = pipe.named_steps["logit"].coef_[0]
    odds_ratios = pd.DataFrame(
        {
            "feature": feature_names,
            "label": [feature_label(name) for name in feature_names],
            "coefficient": coefficients,
            "odds_ratio": np.exp(coefficients),
        }
    )
    largest_first = odds_ratios["coefficient"].abs().sort_values(ascending=False).index
    return odds_ratios.loc[largest_first].reset_index(drop=True)


def plot_test_calibration(calibration: pd.DataFrame, ax: Axes | None = None) -> Axes:
    """Draw the test-year calibration curve, titled with its largest gap.

    Args:
        calibration: The calibration table from evaluate.calibration_table.
        ax: Axes to draw on; by default a new figure.

    Returns:
        The chart's axes.
    """
    largest_gap = (calibration["observed_rate"] - calibration["mean_predicted"]).abs().max()
    title = (
        f"In {config.TEST_YEAR}, predicted and actual denial rates differ\n"
        f"by at most {largest_gap * 100:.1f} percentage points in any tenth"
    )
    return plots.plot_calibration(calibration, title, ax=ax)


def plot_test_precision_recall(
    y_test: np.ndarray, p_test: np.ndarray, ax: Axes | None = None
) -> Axes:
    """Draw the test-year precision-recall curve, titled with PR-AUC against the denial rate.

    Args:
        y_test: Test outcomes.
        p_test: Test predictions.
        ax: Axes to draw on; by default a new figure.

    Returns:
        The chart's axes.
    """
    pr_auc = average_precision_score(y_test, p_test)
    title = (
        f"In {config.TEST_YEAR}, PR-AUC is {pr_auc:.2f}, against {np.mean(y_test):.2f}\n"
        "for a model that guesses at random"
    )
    return plots.plot_precision_recall(y_test, p_test, title, ax=ax)


def save_figures(y_test: np.ndarray, p_test: np.ndarray) -> None:
    """Save the test-year calibration and precision-recall charts to reports/figures/.

    Args:
        y_test: Test outcomes.
        p_test: Test predictions from the pipeline refit on the final training years.
    """
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plots.set_chart_style()
    figure_paths = [config.CALIBRATION_FIGURE_PATH, config.PR_CURVE_FIGURE_PATH]
    axes = [
        plot_test_calibration(evaluate.calibration_table(y_test, p_test)),
        plot_test_precision_recall(y_test, p_test),
    ]
    for ax, figure_path in zip(axes, figure_paths, strict=True):
        ax.figure.savefig(figure_path, dpi=plots.FIGURE_DPI)
        plt.close(ax.figure)


def run_baseline() -> dict:
    """Train, evaluate and save the baseline logistic regression.

    Returns:
        The metrics written to reports/metrics.json.
    """
    lar = pd.read_parquet(config.LAR_PROCESSED_PATH)
    validation = compare_class_weights(lar)
    chosen = max(validation, key=lambda variant: validation[variant]["pr_auc"])
    threshold = validation[chosen]["threshold"]
    class_weight = CLASS_WEIGHT_VARIANTS[chosen]
    pipe, test, y_test, p_test = score_test_year(lar, class_weight, threshold)
    metrics = {
        "model": "logistic regression",
        "features": features.FEATURE_COLUMNS,
        "train_years": list(config.TRAIN_YEARS),
        "validation_year": config.VALIDATION_YEAR,
        "final_train_years": list(config.FINAL_TRAIN_YEARS),
        "test_year": config.TEST_YEAR,
        "validation": validation,
        "chosen_variant": chosen,
        "break_even_threshold": config.FALSE_DENIAL_COST
        / (config.FALSE_DENIAL_COST + config.FALSE_APPROVAL_COST),
        "cost_threshold": threshold,
        "test": test,
        "random_split": score_random_split(lar, class_weight, threshold),
    }
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, config.BASELINE_MODEL_PATH)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    odds_ratio_table(pipe).to_csv(config.ODDS_RATIOS_PATH, index=False)
    save_figures(y_test, p_test)
    logger.info("test %d: %s", config.TEST_YEAR, test["at_cost_threshold"])
    return metrics
