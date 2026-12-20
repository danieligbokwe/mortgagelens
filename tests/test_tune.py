"""Tests for mortgagelens.tune: every search scores only the validation rows and returns its
settings best first.

The cleaned fixture's alternate rows stand in for a training and a validation year (see
tests/conftest.py); the searches run with two or three settings.
"""

import numpy as np

from mortgagelens import candidates, config, tune


def test_validation_split_scores_only_the_validation_rows(lar_halves):
    lar_train, lar_validation = lar_halves

    X, y, cv = tune.validation_split(lar_train, lar_validation)

    ((train_index, validation_index),) = list(cv.split())
    assert len(X) == len(y) == len(lar_train) + len(lar_validation)
    assert np.array_equal(train_index, np.arange(len(lar_train)))
    assert np.array_equal(validation_index, np.arange(len(lar_train), len(X)))


def test_search_results_put_the_best_setting_first(lar_halves):
    results = tune.search_tree(*lar_halves, n_alphas=3)

    assert list(results.columns) == ["params", "validation_pr_auc", "fit_seconds"]
    assert results["validation_pr_auc"].is_monotonic_decreasing
    assert set(results.loc[0, "params"]) == {"tree__ccp_alpha"}


def test_tree_alpha_candidates_come_from_the_pruning_path(lar_halves):
    lar_train, _ = lar_halves

    alphas = tune.tree_alpha_candidates(lar_train, n_alphas=4)

    assert 1 <= len(alphas) <= 4
    assert (np.diff(alphas) > 0).all()
    assert (alphas >= 0).all()


def test_search_forest_tries_the_asked_number_of_settings(lar_halves):
    results = tune.search_forest(*lar_halves, n_candidates=2)

    assert len(results) == 2
    assert set(results.loc[0, "params"]) == set(config.FOREST_SEARCH_SPACE)


def test_forest_leaf_sizes_start_at_the_forest_default():
    ((low, high),) = config.FOREST_SEARCH_SPACE.values()
    (distribution,) = tune.forest_distributions().values()

    draws = distribution.rvs(size=500, random_state=config.RANDOM_STATE)

    assert low <= draws.min() and draws.max() <= high
    default = candidates.build_forest_pipeline().named_steps["forest"].min_samples_leaf
    assert default == low


def test_search_svm_tries_every_c(lar_halves):
    results = tune.search_svm(*lar_halves)

    tried = sorted(params["svm__estimator__C"] for params in results["params"])
    assert tried == sorted(config.SVM_C_CANDIDATES)


def test_tune_hgb_records_each_trial_and_its_fit_time(lar_halves):
    optuna_study = tune.tune_hgb(*lar_halves, n_trials=2)

    assert len(optuna_study.trials) == 2
    assert 0 <= optuna_study.best_value <= 1
    assert all(trial.user_attrs["fit_seconds"] > 0 for trial in optuna_study.trials)
    assert all(
        0 < trial.user_attrs["trees"] <= config.HGB_MAX_ITER for trial in optuna_study.trials
    )
    assert set(optuna_study.best_params) == set(config.HGB_SEARCH_SPACE)
    for name, (low, high, _) in config.HGB_SEARCH_SPACE.items():
        assert low <= optuna_study.best_params[name] <= high
