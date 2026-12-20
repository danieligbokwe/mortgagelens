"""Score predicted denial probabilities: ranking, calibration, cost and confidence intervals.

Denial is the positive class, about one application in eight. The scores are PR-AUC and ROC-AUC
for ranking, read against the denial rate a random guess scores; the Brier score, the mean
prediction against the actual denial rate (calibration-in-the-large) and a calibration table,
because the app shows the probability itself; and balanced accuracy, precision, recall and a
cost per applicant at one threshold. The lowest-cost threshold is found on a grid. Confidence
intervals come from the bootstrap (Efron and Tibshirani, 1993) on the test rows only: the model
stays fixed, so an interval shows how much a score depends on which applications landed in the
test set. The calibration table uses scikit-learn's
calibration_curve (https://scikit-learn.org/stable/modules/generated/sklearn.calibration.calibration_curve.html).

Reads:  outcomes (0/1) and predicted probabilities, passed in by the caller.
Writes: nothing; every function returns numbers or a table.
"""

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.utils import resample

from mortgagelens import config


def _confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    """Count the four outcomes of the yes/no calls, with denial as the positive class.

    Args:
        y_true: Outcomes, 1 denied and 0 approved.
        y_pred: Calls, 1 "likely denied" and 0 "likely approved".

    Returns:
        true_negatives, false_positives (false denials), false_negatives (false approvals)
        and true_positives.
    """
    counts = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    names = ["true_negatives", "false_positives", "false_negatives", "true_positives"]
    return {name: int(count) for name, count in zip(names, counts, strict=True)}


def _cost_from_counts(counts: dict[str, int]) -> float:
    """Average cost per applicant from the counts of _confusion_counts."""
    total_cost = (
        config.FALSE_APPROVAL_COST * counts["false_negatives"]
        + config.FALSE_DENIAL_COST * counts["false_positives"]
    )
    return total_cost / sum(counts.values())


def cost_per_applicant(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Average cost per applicant of the yes/no calls.

    Args:
        y_true: Outcomes, 1 denied and 0 approved.
        y_pred: Calls, 1 "likely denied" and 0 "likely approved".

    Returns:
        (config.FALSE_APPROVAL_COST x false approvals + config.FALSE_DENIAL_COST x false
        denials) / number of applicants.
    """
    return _cost_from_counts(_confusion_counts(y_true, y_pred))


def threshold_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Balanced accuracy, precision, recall and cost of the yes/no calls.

    All four come from one confusion matrix, because the bootstrap repeats them hundreds of
    times; they match scikit-learn's balanced_accuracy_score, precision_score and
    recall_score (tests/test_evaluate.py checks this).

    Args:
        y_true: Outcomes, 1 denied and 0 approved.
        y_pred: Calls, 1 "likely denied" and 0 "likely approved".

    Returns:
        balanced_accuracy, precision (0 when nothing is called denied), recall and
        cost_per_applicant.
    """
    counts = _confusion_counts(y_true, y_pred)
    denials = counts["true_positives"] + counts["false_negatives"]
    approvals = counts["true_negatives"] + counts["false_positives"]
    called_denied = counts["true_positives"] + counts["false_positives"]
    recall = counts["true_positives"] / denials
    specificity = counts["true_negatives"] / approvals
    precision = counts["true_positives"] / called_denied if called_denied else 0.0
    return {
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision,
        "recall": recall,
        "cost_per_applicant": _cost_from_counts(counts),
    }


def cost_by_threshold(y_true: np.ndarray, p_denied: np.ndarray) -> pd.DataFrame:
    """Cost per applicant at each threshold on the grid 0, 0.01, ..., 1.

    Args:
        y_true: Outcomes, 1 denied and 0 approved.
        p_denied: Predicted probabilities of denial.

    Returns:
        One row per threshold, with threshold and cost.
    """
    # Rounding keeps each threshold exact: linspace gives 0.35000000000000003, which would
    # call a probability of exactly 0.35 "likely approved" at the 0.35 threshold
    thresholds = np.linspace(0, 1, config.THRESHOLD_GRID_POINTS).round(2)
    costs = [
        cost_per_applicant(y_true, (p_denied >= threshold).astype(int)) for threshold in thresholds
    ]
    return pd.DataFrame({"threshold": thresholds, "cost": costs})


def break_even_threshold() -> float:
    """The probability of denial at which both calls cost the same on average.

    FALSE_DENIAL_COST / (FALSE_DENIAL_COST + FALSE_APPROVAL_COST) = 1 / (1 + 3) = 0.25: above
    it, calling an application "likely denied" costs less than "likely approved".

    Returns:
        The break-even probability of denial, from the two costs in config.
    """
    return config.FALSE_DENIAL_COST / (config.FALSE_DENIAL_COST + config.FALSE_APPROVAL_COST)


def lowest_cost_threshold(y_true: np.ndarray, p_denied: np.ndarray) -> float:
    """The threshold on the grid with the lowest cost per applicant.

    For calibrated probabilities the lowest cost falls at break_even_threshold(), 0.25, so
    the search is a check on calibration as much as a choice.

    Args:
        y_true: Outcomes, 1 denied and 0 approved.
        p_denied: Predicted probabilities of denial.

    Returns:
        The threshold; the lowest one if several tie.
    """
    costs = cost_by_threshold(y_true, p_denied)
    return float(costs.loc[costs["cost"].idxmin(), "threshold"])


def classification_metrics(
    y_true: np.ndarray, p_denied: np.ndarray, threshold: float
) -> dict[str, float]:
    """Every score the reports quote, for one set of predictions.

    Args:
        y_true: Outcomes, 1 denied and 0 approved.
        p_denied: Predicted probabilities of denial.
        threshold: Probability at or above which the call is "likely denied".

    Returns:
        rows, denial_rate, mean_predicted (to set against denial_rate), pr_auc, roc_auc,
        brier, threshold, and at the threshold: balanced_accuracy, precision, recall and
        cost_per_applicant.
    """
    y_true = np.asarray(y_true)
    p_denied = np.asarray(p_denied)
    y_pred = (p_denied >= threshold).astype(int)
    return {
        "rows": int(len(y_true)),
        "denial_rate": float(y_true.mean()),
        "mean_predicted": float(p_denied.mean()),
        "pr_auc": float(average_precision_score(y_true, p_denied)),
        "roc_auc": float(roc_auc_score(y_true, p_denied)),
        "brier": float(brier_score_loss(y_true, p_denied)),
        "threshold": float(threshold),
        **threshold_scores(y_true, y_pred),
    }


def bootstrap_intervals(
    y_true: np.ndarray, p_denied: np.ndarray, threshold: float
) -> dict[str, list[float]]:
    """Bootstrap confidence intervals for the scores in classification_metrics.

    Each resample draws as many test rows as there are, with replacement; resample b uses
    random_state=config.RANDOM_STATE + b, so reruns give the same intervals.

    Args:
        y_true: Outcomes, 1 denied and 0 approved.
        p_denied: Predicted probabilities of denial.
        threshold: The threshold for the yes/no scores.

    Returns:
        For each score except rows, [lower, upper] at config.CONFIDENCE_LEVEL.
    """
    y_true = np.asarray(y_true)
    p_denied = np.asarray(p_denied)
    resampled_scores = []
    for b in range(config.BOOTSTRAP_RESAMPLES):
        y_resample, p_resample = resample(y_true, p_denied, random_state=config.RANDOM_STATE + b)
        resampled_scores.append(classification_metrics(y_resample, p_resample, threshold))
    scores = pd.DataFrame(resampled_scores).drop(columns=["rows", "threshold"])
    tail_percent = (1 - config.CONFIDENCE_LEVEL) / 2 * 100
    lower = np.percentile(scores, tail_percent, axis=0)
    upper = np.percentile(scores, 100 - tail_percent, axis=0)
    return {
        score: [float(low), float(high)]
        for score, low, high in zip(scores.columns, lower, upper, strict=True)
    }


def calibration_table(y_true: np.ndarray, p_denied: np.ndarray) -> pd.DataFrame:
    """Compare predicted and actual denial rates in bins of equal size.

    Args:
        y_true: Outcomes, 1 denied and 0 approved.
        p_denied: Predicted probabilities of denial.

    Returns:
        One row per bin, lowest predictions first, with mean_predicted and observed_rate.
    """
    # Equal-size bins, because most predictions sit below 0.2 and equal-width bins would
    # leave the top bins with a handful of rows each
    observed_rate, mean_predicted = calibration_curve(
        y_true, p_denied, n_bins=config.CALIBRATION_BINS, strategy="quantile"
    )
    return pd.DataFrame({"mean_predicted": mean_predicted, "observed_rate": observed_rate})
