"""Explain the models: the pruned tree's rules, the inputs the model relies on, and one prediction.

- tree_rules lists the leaves of the pruned decision tree that hold the most denials, each as a
  plain rule ("DTI: Over 60%; Loan type other than VA; Income at most $113k a year"), read from
  the root down. Thresholds are turned back from the pipeline's logged and standardized scale
  into dollars and percents.
- permutation_importance_table shuffles one input at a time and measures how far PR-AUC falls
  (scikit-learn's permutation_importance,
  https://scikit-learn.org/stable/modules/permutation_importance.html). It works on the raw
  inputs, so one number covers all of a category's one-hot columns.
- explain_prediction splits the gap between one applicant's chance of denial and a typical
  applicant's into one Shapley value per input (Shapley, 1953; Lundberg and Lee, 2017,
  https://arxiv.org/abs/1705.07874). This follows the standard definition and computes it
  exactly: every mix of the applicant's and the typical applicant's inputs is scored, and each
  input gets its average effect over all of them. The values add up exactly to the gap. Loan
  amount, property value and loan-to-value ratio enter as one "loan size" input: HMDA's ratio
  is the combined loan-to-value, which counts any other loans on the home, so the three are
  closely tied rather than exactly set by each other. Moving them together keeps each scored
  mix a realistic loan, and leaves 9 inputs and 2^9 = 512 rows to score per explanation.

Reads:  fitted pipelines and cleaned rows, passed in by the caller.
Writes: nothing; mortgagelens.compare saves the tables.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from math import factorial

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from mortgagelens import config, evaluate, features, predict

# The format of each number in its original units, for rules and explanations
NUMBER_FORMATS = {
    "loan_amount": "${:,.0f}",
    "property_value": "${:,.0f}",
    "income": "${:,.0f}k a year",
    "loan_to_value_ratio": "{:.1f}%",
    "loan_term": "{:.0f} months",
    "loan_to_income_ratio": "{:.1f}",
}
NUMBER_ATTRIBS = features.LOG_ATTRIBS + features.NUM_ATTRIBS
# Typical applicants are listed for every metro plus this key for the whole state
ALL_METROS_KEY = "all"
PERCENT = 100
# The inputs of a Shapley explanation; loan size moves its three columns together
LOAN_SIZE_COLUMNS = ["loan_amount", "property_value", "loan_to_value_ratio"]
PLAYERS = {
    "loan_size": LOAN_SIZE_COLUMNS,
    **{column: [column] for column in features.FEATURE_COLUMNS if column not in LOAN_SIZE_COLUMNS},
}
PLAYER_LABELS = {
    "loan_size": "Loan size (amount, property value and loan-to-value ratio)",
    **{player: features.FEATURE_LABELS[player] for player in PLAYERS if player != "loan_size"},
}


def _leaf_paths(tree: DecisionTreeClassifier) -> dict[int, list[tuple[int, bool, float]]]:
    """For each leaf, the splits from the root down: (input index, went right, threshold).

    A row goes right when its value is above the threshold.
    """
    structure = tree.tree_
    paths = {0: []}
    leaves = {}
    nodes_to_visit = [0]
    while nodes_to_visit:
        node = nodes_to_visit.pop()
        left, right = structure.children_left[node], structure.children_right[node]
        if left == right:
            leaves[node] = paths[node]
            continue
        split = (structure.feature[node], structure.threshold[node])
        paths[left] = [*paths[node], (split[0], False, split[1])]
        paths[right] = [*paths[node], (split[0], True, split[1])]
        nodes_to_visit += [left, right]
    return leaves


def _original_units(preprocess: ColumnTransformer, feature_name: str, scaled_value: float) -> float:
    """Turn a threshold on a preprocessed number back into its original units.

    Args:
        preprocess: The fitted ColumnTransformer.
        feature_name: A preprocessed numeric column, e.g. log__income.
        scaled_value: A threshold on the standardized scale.

    Returns:
        The threshold in dollars, thousands of dollars, percent, months or a ratio.
    """
    transformer_name, column = feature_name.split("__", 1)
    number_pipeline = preprocess.named_transformers_[transformer_name]
    scaler = number_pipeline.named_steps["scaler"]
    position = list(scaler.feature_names_in_).index(column)
    value = scaled_value * scaler.scale_[position] + scaler.mean_[position]
    return float(np.exp(value)) if "log" in number_pipeline.named_steps else float(value)


def _category_and_value(feature_name: str) -> tuple[str, str]:
    """Split a one-hot column name such as cat__loan_purpose_32 into (loan_purpose, "32")."""
    column_and_value = feature_name.removeprefix("cat__")
    for column in features.CAT_ATTRIBS:
        if column_and_value.startswith(column + "_"):
            return column, column_and_value.removeprefix(column + "_")
    raise ValueError(f"not a one-hot column: {feature_name}")


def _either(names: list[str]) -> str:
    """Join names as "A", "A or B", or "A, B or C"."""
    if len(names) <= 2:
        return " or ".join(names)
    return f"{', '.join(names[:-1])} or {names[-1]}"


def _category_text(column: str, is_value: str | None, not_values: list[str]) -> str:
    """Write the conditions on one category: "Loan type: FHA" or "Loan type other than VA"."""
    column_label, value_labels = features.CATEGORY_FEATURE_LABELS[column]
    if is_value is not None:
        return f"{column_label}: {value_labels.get(is_value, is_value)}"
    names = [value_labels.get(value, value) for value in not_values]
    return f"{column_label} other than {_either(names)}"


def _number_label(feature_name: str) -> str:
    """The words for a preprocessed number, e.g. log__income as "Income"."""
    column = feature_name.split("__", 1)[1]
    return features.NUMERIC_INPUT_LABELS.get(column, features.LOAN_TO_INCOME_LABEL)


def _number_text(feature_name: str, low: float | None, high: float | None) -> str:
    """Write the bounds on one number: "Income over $85k a year", "... at most ...", or both."""
    label = _number_label(feature_name)
    value_format = NUMBER_FORMATS[feature_name.split("__", 1)[1]]
    if low is not None and high is not None:
        return f"{label} over {value_format.format(low)} and at most {value_format.format(high)}"
    if low is not None:
        return f"{label} over {value_format.format(low)}"
    return f"{label} at most {value_format.format(high)}"


def _merge_condition(conditions: dict, name: str, went_right: bool, bound: float) -> None:
    """Tighten the bounds kept for one number with one more split on it."""
    condition = conditions.setdefault(name, {"low": None, "high": None})
    if went_right:
        low = condition["low"]
        condition["low"] = bound if low is None else max(bound, low)
    else:
        high = condition["high"]
        condition["high"] = bound if high is None else min(bound, high)


def rule_text(pipe: Pipeline, path: list[tuple[int, bool, float]]) -> str:
    """Write one leaf's path as a rule, merging repeated splits on the same input.

    Args:
        pipe: A fitted pipeline from candidates.build_tree_pipeline.
        path: The leaf's splits, from _leaf_paths.

    Returns:
        The conditions joined by "; ", in the order the tree first tests each input.
    """
    preprocess = pipe.named_steps["preprocess"]
    names = preprocess.get_feature_names_out()
    conditions: dict[str, dict] = {}
    for feature_index, went_right, threshold in path:
        name = names[feature_index]
        if not name.startswith("cat__"):
            bound = _original_units(preprocess, name, threshold)
            _merge_condition(conditions, name, went_right, bound)
            continue
        column, value = _category_and_value(name)
        condition = conditions.setdefault(column, {"is": None, "not": []})
        if went_right:
            condition["is"] = value
        else:
            condition["not"].append(value)
    parts = [
        _category_text(key, value["is"], value["not"])
        if key in features.CAT_ATTRIBS
        else _number_text(key, value["low"], value["high"])
        for key, value in conditions.items()
    ]
    return "; ".join(parts)


def tree_rules(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, n_rules: int) -> pd.DataFrame:
    """List the tree's leaves that lean toward denial and hold the most denials.

    A leaf leans toward denial when its denial rate is at or above
    evaluate.break_even_threshold(), where calling it "likely denied" costs less.

    Args:
        pipe: A fitted pipeline from candidates.build_tree_pipeline.
        X: Feature columns of the rows to count, e.g. the training rows.
        y: Their outcomes.
        n_rules: How many leaves to list.

    Returns:
        Up to n_rules rows, most denials first: rule, applications, denied, denial_rate and
        share_of_denials (the leaf's share of every denial in y).
    """
    tree = pipe.named_steps["tree"]
    leaf_of_row = tree.apply(pipe.named_steps["preprocess"].transform(X))
    leaves = pd.DataFrame({"leaf": leaf_of_row, "denied": y.to_numpy()}).groupby("leaf")["denied"]
    counts = pd.DataFrame({"applications": leaves.size(), "denied": leaves.sum()})
    counts["denial_rate"] = counts["denied"] / counts["applications"]
    counts["share_of_denials"] = counts["denied"] / y.sum()
    leaning = counts[counts["denial_rate"] >= evaluate.break_even_threshold()]
    top = leaning.sort_values("denied", ascending=False).head(n_rules)
    paths = _leaf_paths(tree)
    top.insert(0, "rule", [rule_text(pipe, paths[leaf]) for leaf in top.index])
    return top.reset_index(drop=True)


def _pr_auc(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> float:
    """PR-AUC of a later year's rows, letting unseen categories take the reference group."""
    return float(average_precision_score(y, predict.predict_for_evaluation(pipe, X)))


def permutation_importance_table(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Measure how far PR-AUC falls when each input is shuffled.

    Args:
        pipe: A fitted pipeline that takes features.FEATURE_COLUMNS.
        X: Feature columns of held-out rows.
        y: Their outcomes.

    Returns:
        One row per input, largest drop first: feature, label, pr_auc_drop and pr_auc_drop_std
        (the spread over config.PERMUTATION_REPEATS shuffles).
    """
    result = permutation_importance(
        pipe,
        X,
        y,
        scoring=_pr_auc,
        n_repeats=config.PERMUTATION_REPEATS,
        n_jobs=config.N_JOBS,
        random_state=config.RANDOM_STATE,
    )
    table = pd.DataFrame(
        {
            "feature": X.columns,
            "label": [features.FEATURE_LABELS[column] for column in X.columns],
            "pr_auc_drop": result.importances_mean,
            "pr_auc_drop_std": result.importances_std,
        }
    )
    return table.sort_values("pr_auc_drop", ascending=False, ignore_index=True)


def _with_consistent_loan_to_value(record: dict) -> dict:
    """Set the loan-to-value ratio from the record's own loan amount and property value."""
    if record["loan_amount"] is not None and record["property_value"] is not None:
        ratio = PERCENT * record["loan_amount"] / record["property_value"]
        record["loan_to_value_ratio"] = round(ratio, 2)
    return record


def typical_applicant(X: pd.DataFrame) -> dict:
    """The median of every number and the most common value of every category.

    The loan-to-value ratio is recomputed from the median loan amount and median property
    value, so the three describe one consistent loan.

    Args:
        X: Feature columns, e.g. the training rows of one metro.

    Returns:
        A JSON-ready record of every column in features.FEATURE_COLUMNS; a column with no
        values in X is None.
    """
    typical = {column: X[column].median() for column in NUMBER_ATTRIBS}
    for column in features.CAT_ATTRIBS:
        most_common = X[column].mode()
        typical[column] = most_common.iloc[0] if len(most_common) else None
    table = pd.DataFrame([typical])[features.FEATURE_COLUMNS]
    record = json.loads(table.to_json(orient="records"))[0]
    return _with_consistent_loan_to_value(record)


def typical_applicants(X: pd.DataFrame) -> dict[str, dict]:
    """The typical applicant of the whole state and of each metro, for the app's comparisons.

    Args:
        X: Feature columns of the training rows.

    Returns:
        Each typical applicant as a JSON-ready record, keyed by metro code, plus ALL_METROS_KEY.
    """
    state = typical_applicant(X)
    applicants = {ALL_METROS_KEY: state}
    for metro, rows in X.groupby("derived_msa_md", observed=True):
        metro_record = typical_applicant(rows)
        # A small metro can lack every value of an input; the state's typical value stands in
        filled = {
            column: state[column] if value is None else value
            for column, value in metro_record.items()
        }
        applicants[str(metro)] = _with_consistent_loan_to_value(filled)
    return applicants


def _as_record(row: Mapping | pd.DataFrame) -> dict:
    """Turn one applicant, given as a mapping or a one-row table, into a plain record."""
    if isinstance(row, pd.DataFrame):
        return json.loads(row[features.FEATURE_COLUMNS].head(1).to_json(orient="records"))[0]
    return {column: row[column] for column in features.FEATURE_COLUMNS}


def _coalition_rows(applicant: dict, reference: dict) -> pd.DataFrame:
    """One row per subset of PLAYERS: the applicant's values for the subset, the reference's
    for the rest. Row number m holds player i when bit i of m is set."""
    players = list(PLAYERS)
    records = []
    for mask in range(2 ** len(players)):
        record = dict(reference)
        for position, player in enumerate(players):
            if mask >> position & 1:
                record.update({column: applicant[column] for column in PLAYERS[player]})
        records.append(record)
    return pd.DataFrame.from_records(records, columns=features.FEATURE_COLUMNS)


def _shapley_values(values: np.ndarray, n_players: int) -> np.ndarray:
    """Exact Shapley values from the prediction for every subset of players.

    Player i's value is the weighted average, over every subset S without i, of
    values[S with i] - values[S], with weight |S|! (n - |S| - 1)! / n!.
    """
    weights = [
        factorial(size) * factorial(n_players - size - 1) / factorial(n_players)
        for size in range(n_players)
    ]
    shapley = np.zeros(n_players)
    for mask in range(2**n_players):
        size = mask.bit_count()
        for player in range(n_players):
            if not mask >> player & 1:
                gain = values[mask | 1 << player] - values[mask]
                shapley[player] += weights[size] * gain
    return shapley


def display_value(column: str, value: object) -> str:
    """Write one input's value in words and units, e.g. "Cash-out refinance" or "$475,000".

    Args:
        column: A column in features.FEATURE_COLUMNS.
        value: Its value, as a code, a band or a number.

    Returns:
        The value as the app shows it, or "missing".
    """
    if value is None or pd.isna(value):
        return "missing"
    if column in NUMBER_FORMATS:
        return NUMBER_FORMATS[column].format(float(value))
    _, value_labels = features.CATEGORY_FEATURE_LABELS[column]
    return value_labels.get(str(value), str(value))


def _display_player(record: dict, player: str) -> str:
    """Write a player's values in one record, joined by "; " for loan size."""
    return "; ".join(display_value(column, record[column]) for column in PLAYERS[player])


@dataclass(frozen=True)
class Explanation:
    """One applicant's predicted chance of denial, set against a typical applicant's."""

    p_denied: float
    p_reference: float
    # One row per input: player, label, applicant_value and reference_value (in words and
    # units, see display_value) and contribution, the input's Shapley value; the
    # contributions add up to p_denied - p_reference
    contributions: pd.DataFrame


def explain_prediction(
    pipe: Pipeline, applicant: Mapping | pd.DataFrame, reference: Mapping | pd.DataFrame
) -> Explanation:
    """Split the gap between an applicant's and a typical applicant's chance of denial by input.

    A positive contribution means the applicant's own value of that input goes with a higher
    chance of denial than the typical applicant's value, averaged over every mix of the other
    inputs.

    Args:
        pipe: A fitted pipeline that takes features.FEATURE_COLUMNS.
        applicant: One applicant's inputs, e.g. what a user typed into the app.
        reference: The typical applicant to compare with, e.g. a record from
            typical_applicants for the user's metro.

    Returns:
        The two predictions and one contribution per input in PLAYERS, largest first.

    Raises:
        ValueError: If either holds a category the model never saw or a dollar amount that
            is not a positive number.
    """
    applicant_record, reference_record = _as_record(applicant), _as_record(reference)
    p_denied = predict.predict_denial(pipe, _coalition_rows(applicant_record, reference_record))
    shapley = _shapley_values(p_denied, len(PLAYERS))
    contributions = pd.DataFrame(
        {
            "player": list(PLAYERS),
            "label": [PLAYER_LABELS[player] for player in PLAYERS],
            "applicant_value": [_display_player(applicant_record, player) for player in PLAYERS],
            "reference_value": [_display_player(reference_record, player) for player in PLAYERS],
            "contribution": shapley,
        }
    )
    largest_first = contributions["contribution"].abs().sort_values(ascending=False).index
    contributions = contributions.loc[largest_first].reset_index(drop=True)
    # The first coalition row takes every input from the reference and the last row every
    # input from the applicant (see _coalition_rows), so they are the two full predictions
    return Explanation(float(p_denied[-1]), float(p_denied[0]), contributions)
