"""Tests for mortgagelens.explain: tree rules read in original units, permutation importance
covers every input, typical applicants are consistent, Shapley contributions add up
exactly to the gap between an applicant and a typical applicant, and the module runs without
the charting and tuning libraries, as the app needs.

Models are fit on the cleaned fixture (151 real MA 2025 rows, 23 of them denied).
"""

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from mortgagelens import candidates, explain, features


@pytest.fixture(scope="module")
def X_and_y(lar_clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return features.split_features_target(lar_clean)


@pytest.fixture(scope="module")
def tree_pipe(X_and_y) -> Pipeline:
    X, y = X_and_y
    return candidates.build_tree_pipeline().set_params(tree__max_depth=3).fit(X, y)


@pytest.fixture(scope="module")
def hgb_pipe(X_and_y) -> Pipeline:
    X, y = X_and_y
    return candidates.build_hgb_pipeline().fit(X, y)


@pytest.fixture(scope="module")
def boston_reference(X_and_y) -> dict:
    """The typical Boston applicant, after a trip through JSON as the app reads it."""
    X, _ = X_and_y
    return json.loads(json.dumps(explain.typical_applicants(X)["14454"]))


def test_tree_rules_list_denial_leaning_leaves_most_denials_first(tree_pipe, X_and_y):
    X, y = X_and_y

    rules = explain.tree_rules(tree_pipe, X, y, n_rules=3)

    assert 1 <= len(rules) <= 3
    assert rules["denied"].is_monotonic_decreasing
    assert (rules["denial_rate"] >= 0.25).all()
    assert rules["share_of_denials"].sum() <= 1
    assert rules["rule"].str.len().gt(0).all()
    assert np.allclose(rules["denial_rate"], rules["denied"] / rules["applications"])


@pytest.mark.parametrize(
    "feature_name, column",
    [("log__income", "income"), ("num__loan_to_value_ratio", "loan_to_value_ratio")],
)
def test_number_rule_thresholds_are_in_original_units(tree_pipe, X_and_y, feature_name, column):
    X, _ = X_and_y
    preprocess = tree_pipe.named_steps["preprocess"]
    index = list(preprocess.get_feature_names_out()).index(feature_name)
    # 0 on the standardized scale is the training mean, which lies inside the input's range
    bound = explain._original_units(preprocess, feature_name, 0.0)

    rule = explain.rule_text(tree_pipe, [(index, True, 0.0)])

    label = features.NUMERIC_INPUT_LABELS[column]
    assert rule == f"{label} over {explain.NUMBER_FORMATS[column].format(bound)}"
    assert X[column].min() <= bound <= X[column].max()


def test_rule_text_merges_repeated_splits_and_separates_conditions(tree_pipe):
    names = list(tree_pipe.named_steps["preprocess"].get_feature_names_out())
    income = names.index("log__income")
    fha = names.index("cat__loan_type_2")

    rule = explain.rule_text(
        tree_pipe, [(income, True, -1.0), (fha, True, 0.5), (income, True, 0.0)]
    )

    assert rule.count("Income") == 1
    assert rule.split("; ")[1] == "Loan type: FHA"


def test_category_rules_read_as_words(tree_pipe):
    names = list(tree_pipe.named_steps["preprocess"].get_feature_names_out())
    fha, va = names.index("cat__loan_type_2"), names.index("cat__loan_type_3")
    purposes = [names.index(f"cat__loan_purpose_{code}") for code in ["31", "32", "4"]]

    assert explain.rule_text(tree_pipe, [(fha, True, 0.5)]) == "Loan type: FHA"
    assert explain.rule_text(tree_pipe, [(fha, False, 0.5), (va, False, 0.5)]) == (
        "Loan type other than FHA or VA"
    )
    assert explain.rule_text(tree_pipe, [(index, False, 0.5) for index in purposes]) == (
        "Loan purpose other than Refinance, Cash-out refinance or Other purpose"
    )


def test_loan_to_income_rules_read_as_a_plain_ratio(tree_pipe):
    rule = explain._number_text("loan_to_income__loan_to_income_ratio", None, 5.73)

    assert rule == "Loan-to-income ratio at most 5.7"


def test_permutation_importance_covers_every_input(hgb_pipe, X_and_y):
    X, y = X_and_y

    importance = explain.permutation_importance_table(hgb_pipe, X, y)

    assert sorted(importance["feature"]) == sorted(features.FEATURE_COLUMNS)
    assert importance["pr_auc_drop"].is_monotonic_decreasing
    assert importance["label"].notna().all()


def test_typical_applicant_takes_medians_and_most_common_values(X_and_y):
    X, _ = X_and_y

    typical = explain.typical_applicant(X)

    assert list(typical) == features.FEATURE_COLUMNS
    assert typical["income"] == X["income"].median()
    assert typical["loan_type"] == X["loan_type"].mode().iloc[0]


def test_typical_loan_to_value_matches_its_own_loan_and_value(X_and_y):
    X, _ = X_and_y

    typical = explain.typical_applicant(X)

    expected = round(100 * typical["loan_amount"] / typical["property_value"], 2)
    assert typical["loan_to_value_ratio"] == expected


def test_typical_applicants_cover_the_state_and_each_metro(X_and_y):
    X, _ = X_and_y

    applicants = explain.typical_applicants(X)

    metros = set(X["derived_msa_md"].dropna().astype(str))
    assert set(applicants) == metros | {explain.ALL_METROS_KEY}
    for metro, applicant in applicants.items():
        assert set(applicant) == set(features.FEATURE_COLUMNS)
        assert all(value is not None for value in applicant.values())
        if metro != explain.ALL_METROS_KEY:
            assert applicant["derived_msa_md"] == metro


def test_contributions_add_up_exactly_to_the_gap(hgb_pipe, X_and_y, boston_reference):
    X, _ = X_and_y

    explanation = explain.explain_prediction(hgb_pipe, X.iloc[[0]], boston_reference)

    contributions = explanation.contributions
    assert sorted(contributions["player"]) == sorted(explain.PLAYERS)
    assert len(contributions) == 9
    assert contributions["contribution"].abs().is_monotonic_decreasing
    gap = explanation.p_denied - explanation.p_reference
    assert contributions["contribution"].sum() == pytest.approx(gap, abs=1e-12)


def test_an_int_typed_applicant_matches_a_json_reference(hgb_pipe, boston_reference):
    # What the app sends: plain ints for the metro, codes and loan-to-value ratio, against a
    # reference whose metro is text and whose numbers are floats after the JSON round trip
    applicant = {
        "loan_amount": 405_000,
        "property_value": 505_000,
        "income": 150,
        "loan_to_value_ratio": 80,
        "loan_term": 360,
        "loan_type": 1,
        "loan_purpose": 1,
        "occupancy_type": 1,
        "total_units": 1,
        "derived_msa_md": 14454,
        "debt_to_income_ratio": "20%-<30%",
    }

    explanation = explain.explain_prediction(hgb_pipe, applicant, boston_reference)

    metro = explanation.contributions.set_index("player").loc["derived_msa_md", "contribution"]
    assert metro == pytest.approx(0, abs=1e-12)
    gap = explanation.p_denied - explanation.p_reference
    assert explanation.contributions["contribution"].sum() == pytest.approx(gap, abs=1e-12)


def test_a_table_row_and_a_dict_give_the_same_explanation(hgb_pipe, X_and_y, boston_reference):
    X, _ = X_and_y
    row = X[features.complete_rows(X)].head(1)
    as_dict = json.loads(row.to_json(orient="records"))[0]

    from_table = explain.explain_prediction(hgb_pipe, row, boston_reference)
    from_dict = explain.explain_prediction(hgb_pipe, as_dict, boston_reference)

    pd.testing.assert_frame_equal(from_table.contributions, from_dict.contributions)


def test_only_the_changed_input_gets_credit(hgb_pipe, X_and_y, boston_reference):
    X, _ = X_and_y
    applicant = dict(boston_reference, income=float(X["income"].quantile(0.9)))

    explanation = explain.explain_prediction(hgb_pipe, applicant, boston_reference)

    by_player = explanation.contributions.set_index("player")["contribution"]
    assert (by_player.drop(index="income") == 0).all()
    gap = explanation.p_denied - explanation.p_reference
    assert by_player["income"] == pytest.approx(gap, abs=1e-12)


def test_explanation_of_the_reference_itself_is_all_zero(hgb_pipe, boston_reference):
    explanation = explain.explain_prediction(hgb_pipe, boston_reference, boston_reference)

    assert explanation.p_denied == explanation.p_reference
    assert (explanation.contributions["contribution"] == 0).all()


@pytest.mark.parametrize(
    "column, value, shown",
    [
        ("loan_purpose", 32, "Cash-out refinance"),
        ("loan_type", "2", "FHA"),
        ("total_units", "1", "1 unit"),
        ("derived_msa_md", 14454, "Boston, MA"),
        ("debt_to_income_ratio", "50%-60%", "50% to 60%"),
        ("loan_amount", 475_000, "$475,000"),
        ("income", 225.0, "$225k a year"),
        ("loan_to_value_ratio", 79.02, "79.0%"),
        ("loan_term", 360, "360 months"),
        ("income", None, "missing"),
    ],
)
def test_display_value_writes_codes_in_words_and_numbers_in_units(column, value, shown):
    assert explain.display_value(column, value) == shown


def test_explanation_shows_values_in_words_and_units(hgb_pipe, boston_reference):
    applicant = dict(boston_reference, loan_purpose=32, loan_type=2)

    explanation = explain.explain_prediction(hgb_pipe, applicant, boston_reference)

    shown = explanation.contributions.set_index("player")
    assert shown.loc["loan_purpose", "applicant_value"] == "Cash-out refinance"
    assert shown.loc["loan_type", "applicant_value"] == "FHA"
    assert shown.loc["derived_msa_md", "reference_value"] == "Boston, MA"
    loan_size = [
        explain.display_value(column, boston_reference[column])
        for column in explain.LOAN_SIZE_COLUMNS
    ]
    assert shown.loc["loan_size", "reference_value"] == "; ".join(loan_size)


def test_explanation_refuses_an_unseen_category(hgb_pipe, boston_reference):
    applicant = dict(boston_reference, debt_to_income_ratio="99%")

    with pytest.raises(ValueError, match="debt_to_income_ratio"):
        explain.explain_prediction(hgb_pipe, applicant, boston_reference)


def test_explanation_refuses_a_negative_income(hgb_pipe, boston_reference):
    applicant = dict(boston_reference, income=-20)

    with pytest.raises(ValueError, match="income must be a positive number"):
        explain.explain_prediction(hgb_pipe, applicant, boston_reference)


def test_players_cover_every_input_once():
    columns = [column for player in explain.PLAYERS.values() for column in player]

    assert sorted(columns) == sorted(features.FEATURE_COLUMNS)
    assert set(explain.PLAYER_LABELS) == set(explain.PLAYERS)


def test_explain_imports_without_charting_or_tuning_libraries():
    blocked = (
        "import sys\nfor name in ['matplotlib', 'optuna', 'imblearn']: sys.modules[name] = None\n"
    )
    code = blocked + "import mortgagelens.explain\n"

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr
