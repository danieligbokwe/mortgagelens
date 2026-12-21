"""Tests for mortgagelens.compare: each comparison step scores the validation rows, the
simpler choice stays unless a challenger wins clearly, and the saved metadata records what
the model needs.

The cleaned fixture's alternate rows stand in for a training and a validation year (see
tests/conftest.py).
"""

import json

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from mortgagelens import candidates, compare, config, evaluate, features, train


@pytest.fixture(autouse=True)
def agg_backend():
    """Draw without a screen, and close every figure after each test."""
    plt.switch_backend("Agg")
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def tuned(lar_halves) -> dict[str, compare.Candidate]:
    """Two candidates with fixed settings, standing in for the tuned ones."""
    lar_train, _ = lar_halves
    return {
        "logit": compare.Candidate(
            train.build_logit_pipeline(None), {"class_weight": None}, lar_train
        ),
        "hgb": compare.Candidate(
            candidates.build_hgb_pipeline(learning_rate=0.1), {"learning_rate": 0.1}, lar_train
        ),
    }


@pytest.fixture(scope="module")
def candidate_comparison(tuned, lar_halves) -> tuple[pd.DataFrame, str]:
    _, lar_validation = lar_halves
    return compare.compare_candidates(tuned, lar_validation)


def test_score_on_validation_scores_at_the_lowest_cost_threshold(tuned, lar_halves):
    lar_train, lar_validation = lar_halves

    scores, seconds, y_validation, p_validation = compare.score_on_validation(
        tuned["logit"].pipe, lar_train, lar_validation
    )

    assert scores["rows"] == len(lar_validation) == len(p_validation) == len(y_validation)
    assert seconds > 0
    assert 0 <= scores["threshold"] <= 1
    assert set(scores["calibration"]) == {"mean_predicted", "observed_rate"}


def test_compare_candidates_keeps_the_highest_pr_auc(candidate_comparison):
    rows, winner = candidate_comparison

    assert len(rows) == 2
    assert (rows["stage"] == "candidate").all()
    best_label = rows.loc[rows["pr_auc"].idxmax(), "model"]
    assert candidates.MODEL_LABELS[winner] == best_label
    assert json.loads(rows.loc[0, "params"]) == {"class_weight": None}


def test_compare_imbalance_scores_every_strategy_and_threshold_moving(tuned, lar_halves):
    _, lar_validation = lar_halves

    rows, kept, pipe, scores = compare.compare_imbalance("hgb", tuned["hgb"], lar_validation)

    assert list(rows["variant"]) == [
        "none",
        compare.THRESHOLD_MOVING_VARIANT,
        "class weights",
        "undersampling",
        "SMOTE",
    ]
    strategies = rows[rows["variant"] != compare.THRESHOLD_MOVING_VARIANT].set_index("variant")
    assert kept == compare.choose_strategy(strategies["pr_auc"].to_dict())
    assert scores["pr_auc"] == strategies.loc[kept, "pr_auc"]
    at_half = rows.set_index("variant").loc[compare.THRESHOLD_MOVING_VARIANT]
    assert at_half["threshold"] == train.DEFAULT_THRESHOLD
    assert candidates.model_step_name(pipe) == "hgb"


@pytest.mark.parametrize(
    "class_weight_gain, kept",
    [
        (config.MIN_PR_AUC_GAIN / 5, "none"),
        (config.MIN_PR_AUC_GAIN, "class weights"),
        (config.MIN_PR_AUC_GAIN * 2, "class weights"),
    ],
)
def test_a_strategy_replaces_none_only_with_a_clear_gain(class_weight_gain, kept):
    pr_auc = {"none": 0.6, "class weights": 0.6 + class_weight_gain, "SMOTE": 0.58}

    assert compare.choose_strategy(pr_auc) == kept


def test_none_stays_when_every_strategy_scores_lower():
    assert compare.choose_strategy({"none": 0.6, "class weights": 0.59, "SMOTE": 0.58}) == "none"


def test_calibration_row_uses_the_calibrated_threshold(tuned, lar_halves):
    _, lar_validation = lar_halves
    candidate = tuned["hgb"]

    row, calibrated, scores = compare.calibrate_on_validation(
        "hgb", candidate, "none", candidate.pipe, lar_validation
    )

    assert row["stage"] == "calibration"
    assert row["variant"] == "none, isotonic calibration"
    assert row["threshold"] == scores["threshold"]
    assert list(calibrated.named_steps) == ["preprocess", "calibrated"]
    # Returned unfitted, so the final fit starts fresh
    assert not hasattr(calibrated.named_steps["calibrated"], "calibrated_classifiers_")


def test_plot_comparison_highlights_the_winner(candidate_comparison):
    rows, winner = candidate_comparison

    ax = compare.plot_comparison(rows)

    assert (
        ax.get_yticklabels()[0].get_text()
        == rows.sort_values("pr_auc", ascending=False).iloc[0]["model"]
    )
    assert str(config.VALIDATION_YEAR) in ax.get_title(loc="left")
    assert len(ax.containers[0]) == len(rows)


def test_allowed_categories_list_every_value_the_model_knows(lar_clean):
    X, y = features.split_features_target(lar_clean)
    pipe = candidates.build_hgb_pipeline().fit(X, y)

    allowed = compare.allowed_categories(pipe)

    assert list(allowed) == features.CAT_ATTRIBS
    assert set(allowed["derived_msa_md"]) == set(X["derived_msa_md"].dropna())
    assert "20%-<30%" in allowed["debt_to_income_ratio"]


def test_git_commit_is_a_full_hash_marked_if_dirty_or_unknown():
    commit = compare.git_commit()

    assert commit == "unknown" or len(commit.removesuffix("-dirty")) == 40


def _selection(
    uncalibrated, strategy: str = "none", keep_calibration: bool = True
) -> compare.Selection:
    return compare.Selection(
        comparison=pd.DataFrame(),
        search_results=pd.DataFrame(),
        optuna_study=None,
        winner="hgb",
        params={},
        tree_params={},
        strategy=strategy,
        uncalibrated=uncalibrated,
        calibrated=candidates.calibrate(uncalibrated),
        keep_calibration=keep_calibration,
        threshold=0.25,
        validation={},
    )


@pytest.mark.parametrize("keep_calibration", [True, False])
def test_final_pipe_is_the_kept_version(tuned, keep_calibration):
    selection = _selection(tuned["hgb"].pipe, keep_calibration=keep_calibration)

    expected = selection.calibrated if keep_calibration else selection.uncalibrated
    assert selection.final_pipe is expected


def test_metadata_records_whether_the_model_needs_imblearn(tuned, lar_clean):
    X, y = features.split_features_target(lar_clean)
    pipe = tuned["hgb"].pipe
    variants = candidates.imbalance_variants(pipe)
    fitted = candidates.build_hgb_pipeline().fit(X, y)

    for strategy, needs_imblearn in [("class weights", False), ("SMOTE", True)]:
        selection = _selection(variants[strategy], strategy)
        metadata = compare.final_model_metadata(selection, fitted, {}, "abc123")
        assert metadata["needs_imblearn"] is needs_imblearn


def test_headline_table_puts_both_models_and_the_random_split_side_by_side(lar_halves, tuned):
    lar_train, lar_validation = lar_halves
    tests = {}
    for name in ["logit", "hgb"]:
        _, y, p_denied = train.fit_and_predict(tuned[name].pipe, lar_train, lar_validation)
        tests[name] = {
            "at_cost_threshold": evaluate.classification_metrics(y, p_denied, 0.25),
            "intervals": evaluate.bootstrap_intervals(y, p_denied, 0.25),
        }
    random_split = tests["hgb"]["at_cost_threshold"]
    metrics = {
        "test": tests["logit"],
        "final_model": {"test": tests["hgb"], "random_split": random_split},
    }

    table = compare.headline_table(metrics)

    assert list(table.index) == [
        "Baseline, time split",
        "Final, time split",
        "Final, random 75/25 split",
    ]
    assert table.loc["Final, time split", "pr_auc"] == tests["hgb"]["at_cost_threshold"]["pr_auc"]
    assert table["lift"].tolist() == (table["pr_auc"] / table["denial_rate"]).tolist()
    low, high = tests["logit"]["intervals"]["pr_auc"]
    assert table.loc["Baseline, time split", "pr_auc 95% CI"] == f"{low:.3f} to {high:.3f}"
    assert pd.isna(table.loc["Final, random 75/25 split", "brier 95% CI"])


def test_metadata_records_the_commit_it_is_given(tuned, lar_clean):
    X, y = features.split_features_target(lar_clean)
    fitted = candidates.build_hgb_pipeline().fit(X, y)

    metadata = compare.final_model_metadata(_selection(tuned["hgb"].pipe), fitted, {}, "abc123")

    assert metadata["git_commit"] == "abc123"


class _StopRun(Exception):
    """Raised by a stand-in step to end run_comparison before any fitting."""


def test_run_comparison_reads_the_commit_before_any_fitting(monkeypatch, lar_clean):
    calls = []

    def record_commit() -> str:
        calls.append("git_commit")
        return "abc123"

    def stop_at_selection(*args):
        calls.append("select_model")
        raise _StopRun

    monkeypatch.setattr(compare, "git_commit", record_commit)
    monkeypatch.setattr(compare.pd, "read_parquet", lambda *args, **kwargs: lar_clean)
    monkeypatch.setattr(compare, "select_model", stop_at_selection)

    with pytest.raises(_StopRun):
        compare.run_comparison({"chosen_variant": "unweighted"})

    assert calls == ["git_commit", "select_model"]


@pytest.mark.parametrize("kept", [True, False])
def test_calibration_chart_title_names_the_kept_version(tuned, lar_halves, kept):
    lar_train, lar_validation = lar_halves
    calibration_check = {}
    # Two real fits stand in for the uncalibrated and calibrated versions
    for version, name in [("uncalibrated", "logit"), ("calibrated", "hgb")]:
        _, y, p_denied = train.fit_and_predict(tuned[name].pipe, lar_train, lar_validation)
        calibration_check[version] = {
            **evaluate.classification_metrics(y, p_denied, 0.25),
            "calibration": evaluate.calibration_table(y, p_denied).to_dict(orient="list"),
        }
    final_model = {"calibration_check": calibration_check, "calibration": {"kept": kept}}

    title = compare.plot_final_calibration(final_model).get_title(loc="left")

    assert ("not calibrated" in title) is not kept
    kept_version = "calibrated" if kept else "uncalibrated"
    assert f"{calibration_check[kept_version]['mean_predicted']:.1%}" in title
