"""Tests for mortgagelens.evaluate on small arrays whose answers can be worked out by hand.

Denial is the positive class: 1 denied, 0 approved. A false approval (a denied applicant
called "likely approved") costs config.FALSE_APPROVAL_COST and a false denial costs
config.FALSE_DENIAL_COST.
"""

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score, precision_score, recall_score

from mortgagelens import config, evaluate

# Ten applicants, three denied, with predictions that rank most denials high
Y_TRUE = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
P_DENIED = np.array([0.05, 0.10, 0.15, 0.20, 0.30, 0.35, 0.60, 0.40, 0.70, 0.90])


def test_cost_per_applicant_weighs_false_approvals_more():
    one_false_approval = evaluate.cost_per_applicant(np.array([1, 0]), np.array([0, 0]))
    one_false_denial = evaluate.cost_per_applicant(np.array([0, 0]), np.array([1, 0]))

    assert one_false_approval == config.FALSE_APPROVAL_COST / 2
    assert one_false_denial == config.FALSE_DENIAL_COST / 2


def test_threshold_scores_match_scikit_learn():
    y_pred = (P_DENIED >= 0.5).astype(int)

    scores = evaluate.threshold_scores(Y_TRUE, y_pred)

    assert scores["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(Y_TRUE, y_pred))
    assert scores["precision"] == pytest.approx(precision_score(Y_TRUE, y_pred))
    assert scores["recall"] == pytest.approx(recall_score(Y_TRUE, y_pred))


def test_precision_is_zero_when_nobody_is_called_denied():
    scores = evaluate.threshold_scores(Y_TRUE, np.zeros_like(Y_TRUE))

    assert scores["precision"] == 0.0
    assert scores["recall"] == 0.0
    # Every denial is a false approval
    assert scores["cost_per_applicant"] == pytest.approx(3 * config.FALSE_APPROVAL_COST / 10)


def test_lowest_cost_threshold_picks_the_lowest_cost_on_the_grid():
    costs = evaluate.cost_by_threshold(Y_TRUE, P_DENIED)

    threshold = evaluate.lowest_cost_threshold(Y_TRUE, P_DENIED)

    assert len(costs) == config.THRESHOLD_GRID_POINTS
    # Calling the 0.40 denial "denied" costs one false denial (0.60), which beats missing it:
    # any threshold from 0.36 to 0.40 flags all three denials and only that one approval
    assert threshold == pytest.approx(0.36)
    assert costs["cost"].min() == pytest.approx(1 / 10)


def test_classification_metrics_reports_every_score():
    metrics = evaluate.classification_metrics(Y_TRUE, P_DENIED, 0.5)

    assert metrics["rows"] == 10
    assert metrics["denial_rate"] == pytest.approx(0.3)
    # 20 of the 21 denied-approved pairs are ranked the right way round
    assert metrics["roc_auc"] == pytest.approx(20 / 21)
    assert metrics["brier"] == pytest.approx(np.mean((P_DENIED - Y_TRUE) ** 2))
    assert set(metrics) >= {"pr_auc", "balanced_accuracy", "precision", "recall"}


def test_bootstrap_intervals_are_ordered_and_repeatable():
    # Twenty copies of the ten applicants, so every resample holds denials and approvals
    y_true = np.tile(Y_TRUE, 20)
    p_denied = np.tile(P_DENIED, 20)

    first = evaluate.bootstrap_intervals(y_true, p_denied, 0.5)
    second = evaluate.bootstrap_intervals(y_true, p_denied, 0.5)

    assert first == second
    for lower, upper in first.values():
        assert lower <= upper
    brier = evaluate.classification_metrics(y_true, p_denied, 0.5)["brier"]
    assert first["brier"][0] <= brier <= first["brier"][1]


def test_calibration_table_has_one_row_per_filled_bin():
    calibration = evaluate.calibration_table(Y_TRUE, P_DENIED)

    assert list(calibration.columns) == ["mean_predicted", "observed_rate"]
    assert len(calibration) <= config.CALIBRATION_BINS
    assert calibration["mean_predicted"].is_monotonic_increasing


def test_break_even_threshold_follows_the_two_costs():
    expected = config.FALSE_DENIAL_COST / (config.FALSE_DENIAL_COST + config.FALSE_APPROVAL_COST)

    assert evaluate.break_even_threshold() == expected == 0.25
