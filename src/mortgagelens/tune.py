"""Tune each candidate on the validation year: fit on 2023, score PR-AUC on 2024.

Every search uses the same single split instead of k-fold cross-validation, so settings are
judged on a later year than they learned from, as the app will use them. scikit-learn's
PredefinedSplit hands that split to the searches: a grid search for the SVM's C, a grid over the
cost-complexity pruning path for the decision tree and a random search for the forest.
Gradient boosting has more settings that work together, so it is tuned with Optuna's TPE
sampler, a Bayesian search
(https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html).

Reads:  cleaned training and validation rows, passed in by the caller.
Writes: nothing; mortgagelens.compare saves the Optuna trials.
"""

import logging
import time
from dataclasses import dataclass

import numpy as np
import optuna
import pandas as pd
from scipy.stats import randint
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV, PredefinedSplit, RandomizedSearchCV

from mortgagelens import candidates, config, features, predict, split, train

logger = logging.getLogger(__name__)

SCORING = "average_precision"
# PredefinedSplit marks rows that are never scored with -1 and the scored fold with 0
TRAIN_FOLD = -1
VALIDATION_FOLD = 0


@dataclass(frozen=True)
class SearchBudget:
    """How many settings each search tries."""

    optuna_trials: int
    tree_alphas: int
    forest_candidates: int


FULL_BUDGET = SearchBudget(
    config.OPTUNA_TRIALS, config.TREE_ALPHA_CANDIDATES, config.FOREST_CANDIDATES
)
QUICK_BUDGET = SearchBudget(
    config.QUICK_OPTUNA_TRIALS, config.QUICK_TREE_ALPHA_CANDIDATES, config.QUICK_FOREST_CANDIDATES
)


def validation_split(
    lar_train: pd.DataFrame, lar_validation: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series, PredefinedSplit]:
    """Stack the training and validation rows with a split that scores only the validation rows.

    Args:
        lar_train: Cleaned rows to learn from.
        lar_validation: Cleaned rows to score.

    Returns:
        X and y for both sets of rows, and the PredefinedSplit to pass as cv.
    """
    X_train, y_train = features.split_features_target(lar_train)
    X_validation, y_validation = features.split_features_target(lar_validation)
    X = pd.concat([X_train, X_validation], ignore_index=True)
    y = pd.concat([y_train, y_validation], ignore_index=True)
    test_fold = np.r_[
        np.full(len(X_train), TRAIN_FOLD), np.full(len(X_validation), VALIDATION_FOLD)
    ]
    return X, y, PredefinedSplit(test_fold)


def search_results(search: GridSearchCV | RandomizedSearchCV) -> pd.DataFrame:
    """Each setting a search tried, best validation PR-AUC first.

    Args:
        search: A fitted search.

    Returns:
        One row per setting: params, validation_pr_auc and fit_seconds.
    """
    results = pd.DataFrame(search.cv_results_)
    table = pd.DataFrame(
        {
            "params": results["params"],
            "validation_pr_auc": results["mean_test_score"],
            "fit_seconds": results["mean_fit_time"],
        }
    )
    return table.sort_values("validation_pr_auc", ascending=False, ignore_index=True)


def tree_alpha_candidates(lar_train: pd.DataFrame, n_alphas: int) -> np.ndarray:
    """Pick pruning penalties from the full tree's cost-complexity path.

    Args:
        lar_train: Cleaned rows to learn from.
        n_alphas: How many penalties to return.

    Returns:
        n_alphas penalties at evenly spaced quantiles of the path's band
        config.ALPHA_PATH_QUANTILES.
    """
    X_train, y_train = features.split_features_target(lar_train)
    full_tree = candidates.build_tree_pipeline().fit(X_train, y_train)
    X_transformed = full_tree.named_steps["preprocess"].transform(X_train)
    path = full_tree.named_steps["tree"].cost_complexity_pruning_path(X_transformed, y_train)
    quantiles = np.linspace(*config.ALPHA_PATH_QUANTILES, n_alphas)
    return np.unique(np.quantile(path.ccp_alphas, quantiles))


def _run_search(
    search: GridSearchCV | RandomizedSearchCV, X: pd.DataFrame, y: pd.Series
) -> pd.DataFrame:
    """Fit a search with the encoder's unseen-category warning silenced, and log its best."""
    with predict.unknown_categories_allowed():
        search.fit(X, y)
    results = search_results(search)
    logger.info("best %s: %s", type(search).__name__, results.iloc[0].to_dict())
    return results


def search_tree(
    lar_train: pd.DataFrame, lar_validation: pd.DataFrame, n_alphas: int
) -> pd.DataFrame:
    """Grid-search the tree's pruning penalty on the validation year.

    Args:
        lar_train: Cleaned rows to learn from.
        lar_validation: Cleaned rows to score.
        n_alphas: How many penalties to try.

    Returns:
        The settings tried, best first (see search_results).
    """
    X, y, cv = validation_split(lar_train, lar_validation)
    grid = {"tree__ccp_alpha": tree_alpha_candidates(lar_train, n_alphas)}
    grid_search = GridSearchCV(
        candidates.build_tree_pipeline(),
        grid,
        scoring=SCORING,
        cv=cv,
        refit=False,
        n_jobs=config.N_JOBS,
    )
    return _run_search(grid_search, X, y)


def forest_distributions() -> dict:
    """Turn each (low, high) range in config.FOREST_SEARCH_SPACE into a whole-number
    distribution for the random search.

    Returns:
        scipy randint distributions keyed by pipeline parameter, both ends included.
    """
    return {
        name: randint(low, high + 1) for name, (low, high) in config.FOREST_SEARCH_SPACE.items()
    }


def search_forest(
    lar_train: pd.DataFrame, lar_validation: pd.DataFrame, n_candidates: int
) -> pd.DataFrame:
    """Random-search the forest's leaf size.

    Args:
        lar_train: Cleaned rows to learn from.
        lar_validation: Cleaned rows to score.
        n_candidates: How many settings to try.

    Returns:
        The settings tried, best first (see search_results).
    """
    X, y, cv = validation_split(lar_train, lar_validation)
    # The forest already builds its trees in parallel, so the search runs one fit at a time
    random_search = RandomizedSearchCV(
        candidates.build_forest_pipeline(),
        forest_distributions(),
        n_iter=n_candidates,
        scoring=SCORING,
        cv=cv,
        refit=False,
        random_state=config.RANDOM_STATE,
    )
    return _run_search(random_search, X, y)


def search_svm(lar_train: pd.DataFrame, lar_validation: pd.DataFrame) -> pd.DataFrame:
    """Grid-search the linear SVM's C, learning from a sample of the training rows.

    Args:
        lar_train: Cleaned rows to learn from; at most config.SVM_SAMPLE_ROWS are used.
        lar_validation: Cleaned rows to score, all of them.

    Returns:
        The settings tried, best first (see search_results).
    """
    sample = split.stratified_sample(lar_train, config.SVM_SAMPLE_ROWS)
    X, y, cv = validation_split(sample, lar_validation)
    grid = {"svm__estimator__C": list(config.SVM_C_CANDIDATES)}
    grid_search = GridSearchCV(
        candidates.build_svm_pipeline(),
        grid,
        scoring=SCORING,
        cv=cv,
        refit=False,
        n_jobs=config.N_JOBS,
    )
    return _run_search(grid_search, X, y)


def suggest_hgb_params(trial: optuna.Trial) -> dict:
    """Ask Optuna for one setting of each range in config.HGB_SEARCH_SPACE.

    Args:
        trial: The Optuna trial asking for settings.

    Returns:
        HistGradientBoostingClassifier settings for build_hgb_pipeline.
    """
    params = {}
    for name, (low, high, log) in config.HGB_SEARCH_SPACE.items():
        # Whole-number bounds mark whole-number settings, such as the number of leaves
        if isinstance(low, int):
            params[name] = trial.suggest_int(name, low, high, log=log)
        else:
            params[name] = trial.suggest_float(name, low, high, log=log)
    return params


def tune_hgb(lar_train: pd.DataFrame, lar_validation: pd.DataFrame, n_trials: int) -> optuna.Study:
    """Tune gradient boosting with Optuna: each trial fits on the training rows and returns the
    validation PR-AUC.

    Args:
        lar_train: Cleaned rows to learn from.
        lar_validation: Cleaned rows to score.
        n_trials: How many settings to try.

    Returns:
        The finished study; each trial also records its fit_seconds.
    """

    def objective(trial: optuna.Trial) -> float:
        start = time.perf_counter()
        pipe = candidates.build_hgb_pipeline(**suggest_hgb_params(trial))
        _, y_validation, p_validation = train.fit_and_predict(pipe, lar_train, lar_validation)
        trial.set_user_attr("fit_seconds", time.perf_counter() - start)
        # The number of trees early stopping kept, to check it stops well before the cap
        trial.set_user_attr("trees", int(pipe.named_steps["hgb"].n_iter_))
        return float(average_precision_score(y_validation, p_validation))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=config.RANDOM_STATE)
    optuna_study = optuna.create_study(direction="maximize", sampler=sampler)
    optuna_study.optimize(objective, n_trials=n_trials)
    logger.info(
        "best Optuna trial: PR-AUC %.4f with %s", optuna_study.best_value, optuna_study.best_params
    )
    return optuna_study
