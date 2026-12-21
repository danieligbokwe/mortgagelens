"""Compare candidate models on the validation year, then calibrate, refit and test the winner.

How the modules connect: tune searches each candidate built in candidates; train fits and
scores them; evaluate turns predictions into scores; explain describes the final model; and
this module runs the steps and saves the outputs, which predict loads for the app.

The protocol keeps 2025 untouched until the end, as the baseline does:
1. Tune each candidate on 2023 and score it on 2024 (mortgagelens.tune), then refit each
   candidate's best setting on 2023 and score 2024 in full: PR-AUC (the score that picks the
   winner), ROC-AUC, Brier and the cost at its own lowest-cost threshold.
2. For the winning family, compare the imbalance strategies on 2024: none,
   class weights, random undersampling and SMOTE, plus threshold moving (the lowest-cost
   threshold against 0.5). The simpler choice stays unless a challenger wins clearly: the
   best strategy replaces none only if it raises 2024 PR-AUC by at least
   config.MIN_PR_AUC_GAIN.
3. Wrap the kept version in isotonic calibration, fit it on 2023 and score 2024 again. The
   calibrated version is kept only if it lowers the 2024 Brier score of the same version
   uncalibrated; the kept version's 2024 predictions set the cost threshold, as in the
   baseline.
4. Refit the kept version on 2023 and 2024, score 2025 once with bootstrap intervals, and
   score the random split. Also refit the other version on 2023 and 2024, only to show
   calibration before and after on 2025.
5. Explain the result: the pruned tree's rules, permutation importance on a sample of 2025,
   and the typical applicants the app compares a user with.

Reads:  data/processed/lar.parquet and the baseline metrics from mortgagelens.train.
Writes: reports/model_comparison.csv, reports/search_results.csv (every setting the tree,
        forest and SVM searches tried), reports/optuna_histgb.csv, reports/tree_rules.csv,
        reports/permutation_importance.csv, the final_model section of reports/metrics.json,
        reports/figures/model_comparison.png, final_calibration.png and
        permutation_importance.png, models/final_model.joblib and
        models/final_model_metadata.json.
"""

import gc
import json
import logging
import subprocess
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version

import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from mortgagelens import candidates, config, evaluate, explain, features, plots, split, train, tune

logger = logging.getLogger(__name__)

NO_STRATEGY = "none"
THRESHOLD_MOVING_VARIANT = "none, threshold 0.5"
CALIBRATION_VARIANT = "isotonic calibration"
# The two selection rules, recorded in reports/metrics.json next to what they kept
IMBALANCE_RULE = (
    f"a strategy replaces {NO_STRATEGY} only if it raises {config.VALIDATION_YEAR} PR-AUC by "
    f"at least {config.MIN_PR_AUC_GAIN}"
)
CALIBRATION_RULE = (
    f"kept only if it lowers the {config.VALIDATION_YEAR} Brier score of the same model "
    "uncalibrated"
)
MODEL_TABLE_COLUMNS = [*features.FEATURE_COLUMNS, config.TARGET, "activity_year"]
SCORE_COLUMNS = [
    "rows",
    "denial_rate",
    "mean_predicted",
    "pr_auc",
    "roc_auc",
    "brier",
    "threshold",
    "balanced_accuracy",
    "precision",
    "recall",
    "cost_per_applicant",
]


@dataclass
class Candidate:
    """One tuned candidate: its unfitted pipeline, its settings and the rows it learns from."""

    pipe: Pipeline
    params: dict
    lar_train: pd.DataFrame


@dataclass
class Selection:
    """Everything chosen on the validation year, for the final fit."""

    comparison: pd.DataFrame
    search_results: pd.DataFrame
    optuna_study: optuna.Study
    winner: str
    params: dict
    tree_params: dict
    strategy: str
    uncalibrated: Pipeline
    calibrated: Pipeline
    keep_calibration: bool
    threshold: float
    validation: dict

    @property
    def final_pipe(self) -> Pipeline:
        """The kept version, unfitted: calibrated if calibration lowered the 2024 Brier score."""
        return self.calibrated if self.keep_calibration else self.uncalibrated


def validation_row(
    stage: str, model: str, variant: str, candidate: Candidate, seconds: float, scores: dict
) -> dict:
    """One row of the comparison table.

    Args:
        stage: candidate, imbalance or calibration.
        model: The classifier's step name, e.g. hgb.
        variant: The imbalance strategy or calibration.
        candidate: The candidate that was fit.
        seconds: Time to fit it.
        scores: Its 2024 scores from evaluate.classification_metrics.

    Returns:
        The row, with the model's name in words and its settings as JSON.
    """
    return {
        "stage": stage,
        "model": candidates.MODEL_LABELS[model],
        "variant": variant,
        "params": json.dumps(candidate.params, default=str),
        "train_rows": len(candidate.lar_train),
        "fit_seconds": seconds,
        **{column: scores[column] for column in SCORE_COLUMNS},
    }


def score_on_validation(
    pipe: Pipeline, lar_train: pd.DataFrame, lar_validation: pd.DataFrame
) -> tuple[dict, float, np.ndarray, np.ndarray]:
    """Fit on the training rows, score the validation rows at their lowest-cost threshold.

    Args:
        pipe: An unfitted pipeline.
        lar_train: Cleaned rows to learn from.
        lar_validation: Cleaned rows to score.

    Returns:
        The scores with the calibration table, the fit time in seconds, and the validation
        outcomes and predictions.
    """
    start = time.perf_counter()
    _, y_validation, p_validation = train.fit_and_predict(pipe, lar_train, lar_validation)
    seconds = time.perf_counter() - start
    threshold = evaluate.lowest_cost_threshold(y_validation, p_validation)
    scores = evaluate.classification_metrics(y_validation, p_validation, threshold)
    calibration = evaluate.calibration_table(y_validation, p_validation)
    scores["calibration"] = calibration.to_dict(orient="list")
    return scores, seconds, y_validation, p_validation


def tune_candidates(
    lar_train: pd.DataFrame,
    lar_validation: pd.DataFrame,
    class_weight: str | None,
    budget: tune.SearchBudget,
) -> tuple[dict[str, Candidate], pd.DataFrame, optuna.Study]:
    """Tune every candidate on the validation year and build each one's best pipeline.

    Args:
        lar_train: Cleaned rows to learn from.
        lar_validation: Cleaned rows to score.
        class_weight: The baseline's kept class weight, for the logistic regression.
        budget: How many settings each search tries.

    Returns:
        The candidates keyed by step name; every setting the tree, forest and SVM searches
        tried, with a model column; and the Optuna study for gradient boosting.
    """
    searches = {
        "tree": tune.search_tree(lar_train, lar_validation, budget.tree_alphas),
        "forest": tune.search_forest(lar_train, lar_validation, budget.forest_candidates),
        "svm": tune.search_svm(lar_train, lar_validation),
    }
    tree_params, forest_params, svm_params = (
        searches[name].loc[0, "params"] for name in ["tree", "forest", "svm"]
    )
    optuna_study = tune.tune_hgb(lar_train, lar_validation, budget.optuna_trials)
    svm_rows = split.stratified_sample(lar_train, config.SVM_SAMPLE_ROWS)
    tuned = {
        "logit": Candidate(
            train.build_logit_pipeline(class_weight), {"class_weight": class_weight}, lar_train
        ),
        "tree": Candidate(
            candidates.build_tree_pipeline().set_params(**tree_params), tree_params, lar_train
        ),
        "forest": Candidate(
            candidates.build_forest_pipeline().set_params(**forest_params), forest_params, lar_train
        ),
        "hgb": Candidate(
            candidates.build_hgb_pipeline(**optuna_study.best_params),
            optuna_study.best_params,
            lar_train,
        ),
        "svm": Candidate(
            candidates.build_svm_pipeline().set_params(**svm_params), svm_params, svm_rows
        ),
    }
    search_results = pd.concat(
        [results.assign(model=candidates.MODEL_LABELS[name]) for name, results in searches.items()],
        ignore_index=True,
    )
    return tuned, search_results, optuna_study


def compare_candidates(
    tuned: dict[str, Candidate], lar_validation: pd.DataFrame
) -> tuple[pd.DataFrame, str]:
    """Refit each tuned candidate on its training rows and score the validation year.

    Args:
        tuned: The candidates from tune_candidates.
        lar_validation: Cleaned rows to score.

    Returns:
        One comparison row per candidate, and the step name of the one with the highest PR-AUC.
    """
    rows, pr_auc = [], {}
    for name, candidate in tuned.items():
        scores, seconds, _, _ = score_on_validation(
            clone(candidate.pipe), candidate.lar_train, lar_validation
        )
        pr_auc[name] = scores["pr_auc"]
        rows.append(validation_row("candidate", name, NO_STRATEGY, candidate, seconds, scores))
        logger.info("candidate %s: PR-AUC %.4f in %.0f s", name, scores["pr_auc"], seconds)
    return pd.DataFrame(rows), max(pr_auc, key=pr_auc.get)


def choose_strategy(pr_auc_by_strategy: dict[str, float]) -> str:
    """Keep no strategy unless the best one raises validation PR-AUC by MIN_PR_AUC_GAIN.

    Args:
        pr_auc_by_strategy: Each strategy's validation PR-AUC, including NO_STRATEGY.

    Returns:
        The best strategy if it clears config.MIN_PR_AUC_GAIN over NO_STRATEGY, else
        NO_STRATEGY.
    """
    best = max(pr_auc_by_strategy, key=pr_auc_by_strategy.get)
    gain = pr_auc_by_strategy[best] - pr_auc_by_strategy[NO_STRATEGY]
    return best if gain >= config.MIN_PR_AUC_GAIN else NO_STRATEGY


def compare_imbalance(
    winner: str, candidate: Candidate, lar_validation: pd.DataFrame
) -> tuple[pd.DataFrame, str, Pipeline, dict]:
    """Score the winning family under each imbalance strategy on the validation year.

    Args:
        winner: The winning candidate's step name.
        candidate: The winning candidate.
        lar_validation: Cleaned rows to score.

    Returns:
        One comparison row per strategy plus the threshold-moving row; the kept strategy (see
        choose_strategy), its unfitted pipeline and its validation scores.
    """
    rows, scores_by_strategy = [], {}
    variants = candidates.imbalance_variants(candidate.pipe)
    for strategy, pipe in variants.items():
        scores, seconds, y_validation, p_validation = score_on_validation(
            clone(pipe), candidate.lar_train, lar_validation
        )
        scores_by_strategy[strategy] = scores
        rows.append(validation_row("imbalance", winner, strategy, candidate, seconds, scores))
        if strategy == NO_STRATEGY:
            at_half = evaluate.classification_metrics(
                y_validation, p_validation, train.DEFAULT_THRESHOLD
            )
            rows.append(
                validation_row("imbalance", winner, THRESHOLD_MOVING_VARIANT, candidate, 0, at_half)
            )
    kept = choose_strategy(
        {strategy: scores["pr_auc"] for strategy, scores in scores_by_strategy.items()}
    )
    logger.info("imbalance strategy kept: %s (%s)", kept, IMBALANCE_RULE)
    return pd.DataFrame(rows), kept, variants[kept], scores_by_strategy[kept]


def calibrate_on_validation(
    winner: str,
    candidate: Candidate,
    strategy: str,
    uncalibrated: Pipeline,
    lar_validation: pd.DataFrame,
) -> tuple[dict, Pipeline, dict]:
    """Fit the calibrated version on the training rows and score the validation year.

    Args:
        winner: The winning candidate's step name.
        candidate: The winning candidate, for its training rows and settings.
        strategy: The kept imbalance strategy, for the row's label.
        uncalibrated: The kept imbalance version, unfitted.
        lar_validation: Cleaned rows to score.

    Returns:
        The comparison row, the unfitted calibrated pipeline and its validation scores,
        whose threshold is the final cost threshold.
    """
    calibrated = candidates.calibrate(uncalibrated)
    scores, seconds, _, _ = score_on_validation(
        clone(calibrated), candidate.lar_train, lar_validation
    )
    variant = f"{strategy}, {CALIBRATION_VARIANT}"
    row = validation_row("calibration", winner, variant, candidate, seconds, scores)
    return row, calibrated, scores


def select_model(
    lar: pd.DataFrame, class_weight: str | None, budget: tune.SearchBudget
) -> Selection:
    """Run steps 1 to 3: tune and compare candidates, imbalance strategies and calibration.

    The imbalance strategy follows choose_strategy, and calibration is kept only if it lowers
    the validation Brier score of the same version uncalibrated; the cost threshold comes from
    the validation predictions of whichever version is kept.

    Args:
        lar: The cleaned LAR table.
        class_weight: The baseline's kept class weight.
        budget: How many settings each search tries.

    Returns:
        The choices and the comparison table.
    """
    lar_train, lar_validation = split.split_by_year(lar, config.TRAIN_YEARS, config.VALIDATION_YEAR)
    tuned, search_results, optuna_study = tune_candidates(
        lar_train, lar_validation, class_weight, budget
    )
    candidate_rows, winner = compare_candidates(tuned, lar_validation)
    imbalance_rows, strategy, uncalibrated, before = compare_imbalance(
        winner, tuned[winner], lar_validation
    )
    calibration_row, calibrated, after = calibrate_on_validation(
        winner, tuned[winner], strategy, uncalibrated, lar_validation
    )
    comparison = pd.concat(
        [candidate_rows, imbalance_rows, pd.DataFrame([calibration_row])], ignore_index=True
    )
    keep_calibration = after["brier"] < before["brier"]
    logger.info(
        "calibration kept: %s (2024 Brier %.5f before, %.5f after)",
        keep_calibration,
        before["brier"],
        after["brier"],
    )
    return Selection(
        comparison=comparison,
        search_results=search_results,
        optuna_study=optuna_study,
        winner=winner,
        params=tuned[winner].params,
        tree_params=tuned["tree"].params,
        strategy=strategy,
        uncalibrated=uncalibrated,
        calibrated=calibrated,
        keep_calibration=keep_calibration,
        threshold=after["threshold"] if keep_calibration else before["threshold"],
        validation={"before_calibration": before, "after_calibration": after},
    )


def evaluate_final(lar: pd.DataFrame, selection: Selection) -> tuple[Pipeline, dict]:
    """Run step 4: refit on 2023 and 2024, score 2025 once, and score the random split.

    Args:
        lar: The cleaned LAR table.
        selection: The choices from select_model.

    Returns:
        The fitted final pipeline; its test scores; the 2025 scores and calibration table of
        both the uncalibrated and the calibrated version, at the same threshold, to compare;
        and the random-split scores.
    """
    threshold = selection.threshold
    final_pipe, test, y_test, p_test = train.score_test_year(
        lar, clone(selection.final_pipe), threshold
    )
    other = selection.uncalibrated if selection.keep_calibration else selection.calibrated
    lar_final_train, lar_test = split.split_by_year(lar, config.FINAL_TRAIN_YEARS, config.TEST_YEAR)
    _, _, p_other = train.fit_and_predict(clone(other), lar_final_train, lar_test)
    p_calibrated, p_uncalibrated = (
        (p_test, p_other) if selection.keep_calibration else (p_other, p_test)
    )
    calibration_check = {
        version_name: {
            **evaluate.classification_metrics(y_test, p_version, threshold),
            "calibration": evaluate.calibration_table(y_test, p_version).to_dict(orient="list"),
        }
        for version_name, p_version in [
            ("uncalibrated", p_uncalibrated),
            ("calibrated", p_calibrated),
        ]
    }
    random_split = train.score_random_split(lar, clone(selection.final_pipe), threshold)
    logger.info("final model on %d: %s", config.TEST_YEAR, test["at_cost_threshold"])
    return final_pipe, {
        "test": test,
        "calibration_check": calibration_check,
        "random_split": random_split,
    }


def explain_final(lar: pd.DataFrame, selection: Selection, final_pipe: Pipeline) -> dict:
    """Run step 5: the tree's rules, permutation importance and the typical applicants.

    Args:
        lar: The cleaned LAR table.
        selection: The choices from select_model, for the tuned tree's settings.
        final_pipe: The fitted final pipeline.

    Returns:
        tree_rules and permutation_importance tables and the typical_applicants dict.
    """
    lar_final_train, lar_test = split.split_by_year(lar, config.FINAL_TRAIN_YEARS, config.TEST_YEAR)
    X_final_train, y_final_train = features.split_features_target(lar_final_train)
    X_sample, y_sample = features.split_features_target(
        split.stratified_sample(lar_test, config.PERMUTATION_SAMPLE_ROWS)
    )
    tree_pipe = candidates.build_tree_pipeline().set_params(**selection.tree_params)
    tree_pipe.fit(X_final_train, y_final_train)
    return {
        "tree_rules": explain.tree_rules(
            tree_pipe, X_final_train, y_final_train, config.TREE_RULES_SHOWN
        ),
        "permutation_importance": explain.permutation_importance_table(
            final_pipe, X_sample, y_sample
        ),
        "typical_applicants": explain.typical_applicants(X_final_train),
    }


def final_model_metrics(selection: Selection, final: dict, seconds: float, quick: bool) -> dict:
    """The final_model section of reports/metrics.json.

    Args:
        selection: The choices from select_model.
        final: The test and random-split scores from evaluate_final.
        seconds: How long the comparison took.
        quick: Whether the searches ran with the quick budget.

    Returns:
        The section, ready for JSON.
    """
    return {
        "model": candidates.MODEL_LABELS[selection.winner],
        "params": selection.params,
        "imbalance_strategy": selection.strategy,
        "imbalance_rule": IMBALANCE_RULE,
        "calibration": {
            "method": f"isotonic, {config.CALIBRATION_FOLDS} folds",
            "kept": selection.keep_calibration,
            "rule": CALIBRATION_RULE,
            "validation_brier_before": selection.validation["before_calibration"]["brier"],
            "validation_brier_after": selection.validation["after_calibration"]["brier"],
        },
        "features": features.FEATURE_COLUMNS,
        "train_years": list(config.TRAIN_YEARS),
        "validation_year": config.VALIDATION_YEAR,
        "final_train_years": list(config.FINAL_TRAIN_YEARS),
        "test_year": config.TEST_YEAR,
        "validation": selection.validation,
        "cost_threshold": selection.threshold,
        **final,
        "optuna_trials": len(selection.optuna_study.trials),
        "tree_settings_tried": int(
            (selection.search_results["model"] == candidates.MODEL_LABELS["tree"]).sum()
        ),
        "quick": quick,
        "runtime_seconds": seconds,
    }


# The files that decide what a training run produces
CODE_PATHS = ("src", "scripts", "pyproject.toml", "uv.lock")


def git_commit() -> str:
    """Record which code trained the model.

    Only the code is checked (src/, scripts/, pyproject.toml, uv.lock), so the reports this
    run rewrites, notebooks and the README don't mark it as changed.

    Returns:
        The commit hash, with "-dirty" appended if tracked code files have uncommitted
        changes, or "unknown" outside git.
    """

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=config.REPO_ROOT, capture_output=True, text=True)

    head = git("rev-parse", "HEAD")
    if head.returncode != 0:
        return "unknown"
    changes = git("status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS)
    return head.stdout.strip() + ("-dirty" if changes.stdout.strip() else "")


def allowed_categories(final_pipe: Pipeline) -> dict[str, list[str]]:
    """Each category input's values the fitted model knows, for the app's dropdowns.

    Args:
        final_pipe: The fitted final pipeline.

    Returns:
        The known values of each column in features.CAT_ATTRIBS, as text.
    """
    preprocess = final_pipe.named_steps["preprocess"]
    encoder = preprocess.named_transformers_["cat"].named_steps["cat_encoder"]
    return {
        column: [str(value) for value in values]
        for column, values in zip(features.CAT_ATTRIBS, encoder.categories_, strict=True)
    }


def final_model_metadata(
    selection: Selection, final_pipe: Pipeline, typical_applicants: dict, commit: str
) -> dict:
    """What the app needs next to models/final_model.joblib.

    Args:
        selection: The choices from select_model.
        final_pipe: The fitted final pipeline.
        typical_applicants: From explain.typical_applicants.
        commit: The code's git commit when the run started, from git_commit.

    Returns:
        The model's name, inputs and their allowed values, years, threshold, library versions,
        whether loading it needs imbalanced-learn, the code's git commit, the training time
        and the typical applicants.
    """
    return {
        "model": candidates.MODEL_LABELS[selection.winner],
        "imbalance_strategy": selection.strategy,
        # A kept sampler is saved inside the model, so loading it needs imbalanced-learn
        "needs_imblearn": "sampler" in selection.uncalibrated.named_steps,
        "calibrated": selection.keep_calibration,
        "features": features.FEATURE_COLUMNS,
        "final_train_years": list(config.FINAL_TRAIN_YEARS),
        "test_year": config.TEST_YEAR,
        "cost_threshold": selection.threshold,
        "mortgagelens_version": version("mortgagelens"),
        # A joblib file loads reliably only with the scikit-learn version that saved it
        "scikit_learn_version": sklearn.__version__,
        "git_commit": commit,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "allowed_categories": allowed_categories(final_pipe),
        "typical_applicants": typical_applicants,
    }


def headline_table(metrics: dict) -> pd.DataFrame:
    """The baseline and the final model on the test year, plus the final model's random split.

    Args:
        metrics: reports/metrics.json, with its final_model section.

    Returns:
        One row per model and split: rows, denial rate, PR-AUC with its 95% interval and its
        lift over a random guess, ROC-AUC and Brier with their intervals. The random split has
        no intervals.
    """
    final = metrics["final_model"]
    tests = {"Baseline, time split": metrics["test"], "Final, time split": final["test"]}
    table = pd.DataFrame({name: test["at_cost_threshold"] for name, test in tests.items()}).T
    table.loc["Final, random 75/25 split"] = pd.Series(final["random_split"])
    table["lift"] = table["pr_auc"] / table["denial_rate"]
    table["rows"] = table["rows"].astype(int)
    for score in ["pr_auc", "roc_auc", "brier"]:
        table[f"{score} 95% CI"] = pd.Series(
            {
                name: "{:.3f} to {:.3f}".format(*test["intervals"][score])
                for name, test in tests.items()
            }
        )
    columns = ["rows", "denial_rate", "pr_auc", "pr_auc 95% CI", "lift", "roc_auc"]
    return table[[*columns, "roc_auc 95% CI", "brier", "brier 95% CI"]]


def plot_comparison(comparison: pd.DataFrame) -> plt.Axes:
    """Draw each candidate's 2024 PR-AUC, the winner in the accent color.

    Args:
        comparison: The comparison table from select_model.

    Returns:
        The chart's axes.
    """
    candidate_rows = comparison[comparison["stage"] == "candidate"].set_index("model")
    scores = candidate_rows["pr_auc"].sort_values(ascending=False)
    lead = scores.iloc[0] - candidate_rows.loc[candidates.MODEL_LABELS["logit"], "pr_auc"]
    title = (
        f"{scores.index[0]} ranks {config.VALIDATION_YEAR} denials best,\n"
        f"{lead:.3f} PR-AUC above the logistic regression baseline"
    )
    return plots.plot_score_bars(
        scores,
        title,
        f"PR-AUC on {config.VALIDATION_YEAR}, every model fit on {config.TRAIN_YEARS[0]}",
        highlight=(scores.index[0],),
        reference=candidate_rows["denial_rate"].iloc[0],
        reference_label="random guess",
    )


def plot_final_calibration(final_model: dict) -> plt.Axes:
    """Draw the final model's 2025 calibration before and after isotonic calibration.

    Args:
        final_model: The final_model section of reports/metrics.json, with both versions'
            2025 scores (calibration_check) and whether calibration was kept.

    Returns:
        The chart's axes, titled for whichever version was kept.
    """
    before = final_model["calibration_check"]["uncalibrated"]
    after = final_model["calibration_check"]["calibrated"]
    denied = f"{after['denial_rate']:.1%} denied"
    if final_model["calibration"]["kept"]:
        title = (
            f"On {config.TEST_YEAR}, calibration moves the average prediction from "
            f"{before['mean_predicted']:.1%}\nto {after['mean_predicted']:.1%}, against {denied}"
        )
    else:
        title = (
            f"On {config.TEST_YEAR}, the final model (not calibrated) predicts "
            f"{before['mean_predicted']:.1%}\non average, against {denied}"
        )
    return plots.plot_calibration_before_after(
        pd.DataFrame(before["calibration"]), pd.DataFrame(after["calibration"]), title
    )


def plot_importance(importance: pd.DataFrame) -> plt.Axes:
    """Draw how far 2025 PR-AUC falls when each input is shuffled.

    Args:
        importance: The table from explain.permutation_importance_table.

    Returns:
        The chart's axes.
    """
    scores = importance.set_index("label")["pr_auc_drop"]
    title = (
        f"The model relies most on {scores.index[0]}: shuffling it cuts {config.TEST_YEAR} "
        f"PR-AUC by {scores.iloc[0]:.3f}"
    )
    return plots.plot_score_bars(
        scores, title, "Drop in PR-AUC when the input is shuffled", highlight=(scores.index[0],)
    )


def save_figures(comparison: pd.DataFrame, final_model: dict, importance: pd.DataFrame) -> None:
    """Save the comparison, calibration and importance charts to reports/figures/.

    Args:
        comparison: The comparison table.
        final_model: The final_model section of reports/metrics.json.
        importance: The permutation importance table.
    """
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plots.set_chart_style()
    charts = {
        config.COMPARISON_FIGURE_PATH: plot_comparison(comparison),
        config.FINAL_CALIBRATION_FIGURE_PATH: plot_final_calibration(final_model),
        config.IMPORTANCE_FIGURE_PATH: plot_importance(importance),
    }
    for figure_path, ax in charts.items():
        ax.figure.savefig(figure_path, dpi=plots.FIGURE_DPI)
        plt.close(ax.figure)


def save_outputs(
    selection: Selection, final_pipe: Pipeline, metrics: dict, explanations: dict, commit: str
) -> None:
    """Write every table, chart and model file the comparison produces.

    Args:
        selection: The choices from select_model.
        final_pipe: The fitted final pipeline.
        metrics: reports/metrics.json with its new final_model section.
        explanations: The tables and typical applicants from explain_final.
        commit: The code's git commit when the run started, from git_commit.
    """
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    selection.comparison.to_csv(config.MODEL_COMPARISON_PATH, index=False)
    selection.search_results.to_csv(config.SEARCH_RESULTS_PATH, index=False)
    trials = selection.optuna_study.trials_dataframe(
        attrs=("number", "value", "params", "user_attrs")
    )
    trials.rename(columns={"value": "validation_pr_auc"}).to_csv(
        config.OPTUNA_STUDY_PATH, index=False
    )
    explanations["tree_rules"].to_csv(config.TREE_RULES_PATH, index=False)
    explanations["permutation_importance"].to_csv(config.PERMUTATION_IMPORTANCE_PATH, index=False)
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, config.FINAL_MODEL_PATH)
    metadata = final_model_metadata(
        selection, final_pipe, explanations["typical_applicants"], commit
    )
    config.FINAL_METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    save_figures(
        selection.comparison,
        metrics["final_model"],
        explanations["permutation_importance"],
    )


def run_comparison(baseline: dict, quick: bool = False) -> dict:
    """Compare, tune, calibrate and test the candidates, then save every output.

    Args:
        baseline: The baseline metrics from train.run_baseline, kept in reports/metrics.json.
        quick: Run each search with a few settings only, for a fast check of the whole run.

    Returns:
        reports/metrics.json as written, with the final_model section.
    """
    start = time.perf_counter()
    # Read before any fitting: the run imports the code once, so files changed during a long
    # run would wrongly mark the saved model as trained by changed code
    commit = git_commit()
    budget = tune.QUICK_BUDGET if quick else tune.FULL_BUDGET
    # Only the columns the models and splits use, to keep memory low
    lar = pd.read_parquet(config.LAR_PROCESSED_PATH, columns=MODEL_TABLE_COLUMNS)
    class_weight = train.CLASS_WEIGHT_VARIANTS[baseline["chosen_variant"]]
    selection = select_model(lar, class_weight, budget)
    # Free the last stage's fitted models before the next large fit
    gc.collect()
    final_pipe, final = evaluate_final(lar, selection)
    gc.collect()
    explanations = explain_final(lar, selection, final_pipe)
    seconds = time.perf_counter() - start
    metrics = {**baseline, "final_model": final_model_metrics(selection, final, seconds, quick)}
    save_outputs(selection, final_pipe, metrics, explanations, commit)
    logger.info("model comparison finished in %.1f minutes", seconds / 60)
    return metrics
