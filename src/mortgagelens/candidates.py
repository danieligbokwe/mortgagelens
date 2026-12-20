"""Build the candidate models: each one is the shared preprocessing plus one classifier.

Every candidate is a pipeline whose first step, preprocess, is features.build_preprocess_pipeline,
so each fit learns its own medians, scaling and categories, and the app can score raw inputs.
The candidates are a pruned decision tree, a random forest, gradient boosting, a linear SVM,
and the baseline logistic regression from mortgagelens.train. The tree models also get the log
loan-to-income ratio, because a tree can't build it by subtracting one input from another.

In the imbalance strategies, class weights change the classifier's objective, and the
samplers (random undersampling, SMOTE) go inside an imbalanced-learn pipeline, which resamples
only while fitting, so predictions and calibration folds always see the real class mix.
Calibration uses scikit-learn's CalibratedClassifierCV
(https://scikit-learn.org/stable/modules/calibration.html).

Reads:  nothing.
Writes: nothing; every function returns an unfitted pipeline.
"""

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from mortgagelens import config, features

# Names in reports and charts, keyed by each pipeline's classifier step name
MODEL_LABELS = {
    "logit": "Logistic regression",
    "tree": "Pruned decision tree",
    "forest": "Random forest",
    "hgb": "Gradient boosting (HistGB)",
    "svm": f"Linear SVM ({config.SVM_SAMPLE_ROWS // 1000}k-row sample)",
}


def _calibration_folds() -> StratifiedKFold:
    """Stratified, shuffled folds for calibration, seeded for reproducibility."""
    return StratifiedKFold(
        n_splits=config.CALIBRATION_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )


def build_tree_pipeline(ccp_alpha: float = 0.0) -> Pipeline:
    """Build a decision tree with scikit-learn's minimal cost-complexity pruning.

    Args:
        ccp_alpha: The penalty per leaf; larger values prune more.

    Returns:
        An unfitted pipeline with steps preprocess and tree.
    """
    tree = DecisionTreeClassifier(ccp_alpha=ccp_alpha, random_state=config.RANDOM_STATE)
    return Pipeline(
        [
            ("preprocess", features.build_preprocess_pipeline(include_loan_to_income=True)),
            ("tree", tree),
        ]
    )


def build_forest_pipeline(min_samples_leaf: int = config.FOREST_MIN_SAMPLES_LEAF) -> Pipeline:
    """Build a random forest of config.FOREST_TREES trees in which each split picks from a
    random subset of the inputs, as many as the square root of their number (Breiman, 2001).

    Args:
        min_samples_leaf: The fewest training rows a leaf may hold.

    Returns:
        An unfitted pipeline with steps preprocess and forest.
    """
    forest = RandomForestClassifier(
        n_estimators=config.FOREST_TREES,
        min_samples_leaf=min_samples_leaf,
        max_features="sqrt",
        n_jobs=config.N_JOBS,
        random_state=config.RANDOM_STATE,
    )
    return Pipeline(
        [
            ("preprocess", features.build_preprocess_pipeline(include_loan_to_income=True)),
            ("forest", forest),
        ]
    )


def build_hgb_pipeline(**params: float | int) -> Pipeline:
    """Build histogram-based gradient boosting with early stopping (settings in config).

    Args:
        **params: HistGradientBoostingClassifier settings, such as the ones Optuna found.

    Returns:
        An unfitted pipeline with steps preprocess and hgb.
    """
    hgb = HistGradientBoostingClassifier(
        max_iter=config.HGB_MAX_ITER,
        early_stopping=True,
        n_iter_no_change=config.HGB_NO_CHANGE_ROUNDS,
        validation_fraction=config.HGB_VALIDATION_FRACTION,
        random_state=config.RANDOM_STATE,
        **params,
    )
    return Pipeline(
        [
            ("preprocess", features.build_preprocess_pipeline(include_loan_to_income=True)),
            ("hgb", hgb),
        ]
    )


def build_svm_pipeline(C: float = 1.0) -> Pipeline:
    """Build a linear SVM whose scores Platt scaling turns into probabilities.

    An SVM returns a distance from its boundary, not a probability, so CalibratedClassifierCV
    fits a logistic curve to those distances on held-out folds (method="sigmoid").

    Args:
        C: The cost per margin violation; smaller values allow a wider margin.

    Returns:
        An unfitted pipeline with steps preprocess and svm.
    """
    svm = CalibratedClassifierCV(
        LinearSVC(C=C, random_state=config.RANDOM_STATE),
        method="sigmoid",
        cv=_calibration_folds(),
    )
    return Pipeline([("preprocess", features.build_preprocess_pipeline()), ("svm", svm)])


def model_step_name(pipe: Pipeline) -> str:
    """Name the pipeline's classifier.

    Args:
        pipe: A candidate pipeline.

    Returns:
        The name of its last step, the classifier, e.g. "hgb".
    """
    return pipe.steps[-1][0]


def with_class_weights(pipe: Pipeline) -> Pipeline:
    """Copy the pipeline with class_weight="balanced" on its classifier.

    Args:
        pipe: A candidate pipeline.

    Returns:
        An unfitted copy in which all denials together weigh as much as all approvals
        together.
    """
    name = model_step_name(pipe)
    step = pipe.named_steps[name]
    # The SVM's classifier sits inside its calibration wrapper
    parameter = (
        "estimator__class_weight" if isinstance(step, CalibratedClassifierCV) else "class_weight"
    )
    return clone(pipe).set_params(**{f"{name}__{parameter}": "balanced"})


def with_sampler(pipe: Pipeline, sampler: RandomUnderSampler | SMOTE) -> ImbPipeline:
    """Copy the pipeline with a sampler between the preprocessing and the classifier.

    Args:
        pipe: A candidate pipeline.
        sampler: An imbalanced-learn sampler.

    Returns:
        An unfitted imbalanced-learn pipeline with steps preprocess, sampler and the classifier.
    """
    steps = [(name, clone(step)) for name, step in pipe.steps]
    return ImbPipeline([steps[0], ("sampler", sampler), *steps[1:]])


def imbalance_variants(pipe: Pipeline) -> dict[str, Pipeline]:
    """The candidate under each imbalance strategy compared on the validation year.

    Args:
        pipe: The winning candidate pipeline.

    Returns:
        Unfitted pipelines keyed by strategy: none, class weights, undersampling and SMOTE.
    """
    return {
        "none": clone(pipe),
        "class weights": with_class_weights(pipe),
        "undersampling": with_sampler(pipe, RandomUnderSampler(random_state=config.RANDOM_STATE)),
        "SMOTE": with_sampler(pipe, SMOTE(random_state=config.RANDOM_STATE)),
    }


def calibrate(pipe: Pipeline) -> Pipeline:
    """Wrap everything after the preprocessing in isotonic calibration.

    Isotonic calibration learns a step function that maps each predicted probability to the
    share actually denied at that level. CalibratedClassifierCV splits the training rows into
    config.CALIBRATION_FOLDS folds, fits the classifier on all folds but one and learns the map
    from its predictions on the fold left out, once per fold, then averages the fitted
    versions. A sampler stays inside each fit, so the map is learned on the real class mix.

    Args:
        pipe: A candidate pipeline, with or without a sampler.

    Returns:
        An unfitted pipeline with steps preprocess and calibrated.
    """
    calibrated = CalibratedClassifierCV(clone(pipe[1:]), method="isotonic", cv=_calibration_folds())
    return Pipeline(
        [("preprocess", clone(pipe.named_steps["preprocess"])), ("calibrated", calibrated)]
    )
