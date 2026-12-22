"""Tests for mortgagelens.fairness: group labels, intervals, raw and adjusted gaps, the model's
scores by group, and the full run.

The tables come from the real-row fixture (see tests/conftest.py): 151 cleaned 2025
applications, so most groups fall under the suppression floor, and the adjusted regression,
with about 40 columns, is far too small to give meaningful odds ratios. The tests check the
structure and the arithmetic, not the size of any gap. Interval formulas are checked against
values worked out by hand or published with the method.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import recall_score
from sklearn.utils import resample

from mortgagelens import config, fairness, features, train

# On 151 rows some control columns are nearly constant, so the solver warns about an
# ill-conditioned fit; the full table has thousands of rows per column
pytestmark = pytest.mark.filterwarnings("ignore::scipy.linalg.LinAlgWarning")


def test_no_protected_column_is_a_model_feature():
    group_columns = set(config.FAIRNESS_GROUP_COLUMNS.values())

    assert not set(features.PROTECTED_COLUMNS) & set(features.FEATURE_COLUMNS)
    assert group_columns <= set(features.PROTECTED_COLUMNS)
    assert not set(features.PROTECTED_COLUMNS) & set(fairness.CONTROL_COLUMNS)


def test_every_reference_group_is_named_for_every_group_column():
    assert config.FAIRNESS_REFERENCE_GROUPS.keys() == config.FAIRNESS_GROUP_COLUMNS.keys()
    assert config.FAIRNESS_NOT_AVAILABLE_LABELS.keys() == config.FAIRNESS_GROUP_COLUMNS.keys()


def test_group_labels_name_every_row(lar_clean):
    ages = fairness.group_labels(lar_clean, "age")

    assert ages.notna().all()
    missing_age = lar_clean["applicant_age"].isna()
    assert missing_age.any()
    assert (ages[missing_age] == config.FAIRNESS_NOT_AVAILABLE_LABELS["age"]).all()
    assert (ages[~missing_age] == lar_clean.loc[~missing_age, "applicant_age"].astype(str)).all()


def test_age_bands_sort_youngest_first_with_the_missing_age_last():
    shuffled = list(reversed(fairness.AGE_GROUP_ORDER))
    table = pd.DataFrame({"activity_year": 2025, "group": shuffled})

    ordered = fairness.sort_groups(table, ["activity_year"], "age")

    assert ordered["group"].tolist() == fairness.AGE_GROUP_ORDER
    assert ordered["group"].iloc[0] == "<25"
    assert ordered["group"].iloc[-1] == config.FAIRNESS_NOT_AVAILABLE_LABELS["age"]


def test_raw_gaps_list_age_bands_in_age_order(lar_clean):
    raw = fairness.raw_gaps(lar_clean)

    statewide_ages = raw[(raw["dimension"] == "age") & (raw["metro"] == config.ALL_METROS_LABEL)]
    ranks = statewide_ages["group"].map(fairness.AGE_GROUP_ORDER.index)
    assert ranks.is_monotonic_increasing


def test_applicants_phrase_reads_age_bands_in_words():
    assert fairness.applicants_phrase("race", "Asian") == "Asian applicants"
    assert fairness.applicants_phrase("age", "25-34") == "applicants aged 25 to 34"
    assert fairness.applicants_phrase("age", "<25") == "applicants under 25"
    assert fairness.applicants_phrase("age", ">74") == "applicants over 74"


def test_wilson_interval_matches_hand_worked_values():
    lower, upper = fairness.wilson_interval(np.array([0, 5]), np.array([10, 10]))

    # 0 of 10: the interval starts at 0 and reaches 27.75%, where the plain +/- 2 standard
    # errors interval would be the single point 0
    assert lower[0] == pytest.approx(0.0, abs=1e-12)
    assert upper[0] == pytest.approx(0.2775, abs=1e-4)
    assert lower[1] == pytest.approx(0.2366, abs=1e-4)
    assert upper[1] == pytest.approx(0.7634, abs=1e-4)


def test_wilson_interval_is_missing_with_no_trials():
    lower, upper = fairness.wilson_interval(np.array([0]), np.array([0]))

    assert np.isnan(lower[0]) and np.isnan(upper[0])


def test_difference_interval_matches_newcombes_example():
    # Newcombe (1998), example (a): 56/70 against 48/80, interval 0.0524 to 0.3339
    successes, trials = np.array([56, 48]), np.array([70, 80])
    lower, upper = fairness.wilson_interval(successes, trials)
    rates = successes / trials

    gap_lower, gap_upper = fairness.difference_interval(
        rates[0], (lower[0], upper[0]), rates[1], (lower[1], upper[1])
    )

    assert gap_lower == pytest.approx(0.0524, abs=1e-4)
    assert gap_upper == pytest.approx(0.3339, abs=1e-4)


def test_raw_gaps_count_every_application_once_per_cell(lar_clean):
    raw = fairness.raw_gaps(lar_clean)

    statewide = raw[raw["metro"] == config.ALL_METROS_LABEL]
    by_metro = raw[raw["metro"] != config.ALL_METROS_LABEL]
    for table in [statewide, by_metro]:
        totals = table.groupby("dimension")["applications"].sum()
        assert (totals == len(lar_clean)).all()
        assert set(totals.index) == set(config.FAIRNESS_GROUP_COLUMNS)


def test_small_groups_are_suppressed_not_dropped(lar_clean):
    raw = fairness.raw_gaps(lar_clean)

    small = raw["applications"] < config.MIN_CELL_APPLICATIONS
    assert small.any()
    assert raw.loc[small, "suppressed"].all()
    hidden = ["denials", "denial_rate", "ci_lower", "ci_upper", "gap_pp"]
    assert raw.loc[small, hidden].isna().all().all()
    assert raw.loc[~small, "denial_rate"].notna().all()


def test_raw_gap_is_the_rate_difference_in_points(lar_clean):
    raw = fairness.raw_gaps(lar_clean)

    reference = raw[(raw["group"] == raw["reference_group"]) & ~raw["suppressed"]]
    assert len(reference) > 0
    assert (reference["gap_pp"] == 0).all()
    assert reference["gap_ci_lower_pp"].isna().all()
    compared = raw[raw["gap_pp"].notna() & (raw["group"] != raw["reference_group"])]
    assert len(compared) > 0
    expected = (compared["denial_rate"] - compared["reference_denial_rate"]) * 100
    np.testing.assert_allclose(compared["gap_pp"], expected)
    assert (compared["gap_ci_lower_pp"] < compared["gap_pp"]).all()
    assert (compared["gap_pp"] < compared["gap_ci_upper_pp"]).all()


def _sex_indicators(lar: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """The fixture's sex groups as 0/1 columns against Male, with no controls."""
    groups = fairness.group_labels(lar, "sex")
    estimated = sorted(set(groups) - {config.FAIRNESS_REFERENCE_GROUPS["sex"]})
    X = fairness.group_indicators(groups, estimated)
    return X, lar[config.TARGET].to_numpy(), estimated


def test_regression_without_controls_gives_the_raw_odds_ratio(lar_clean):
    X, y, estimated = _sex_indicators(lar_clean)
    groups = fairness.group_labels(lar_clean, "sex")
    odds = fairness.odds_from_counts(
        lar_clean.groupby(groups)[config.TARGET].sum(), groups.value_counts()
    )

    odds_ratios = np.exp(fairness.fit_adjusted_logit(X, y).coef_[0, : len(estimated)])

    expected = (odds[estimated] / odds[config.FAIRNESS_REFERENCE_GROUPS["sex"]]).to_numpy()
    # The solver stops once its steps are tiny, so the match is close, not exact
    np.testing.assert_allclose(odds_ratios, expected, rtol=1e-4)


def test_bootstrap_weights_give_the_same_fit_as_resampled_rows(lar_clean):
    X, y, estimated = _sex_indicators(lar_clean)
    drawn = resample(np.arange(len(y)), random_state=config.RANDOM_STATE)

    full_fit = fairness.fit_adjusted_logit(X, y)

    by_weights = fairness.bootstrap_log_odds(X, y, len(estimated), 1, full_fit)[0]
    by_rows = fairness.fit_adjusted_logit(X[drawn], y[drawn]).coef_[0, : len(estimated)]

    # The weighted refit starts from full_fit and the row refit from zero; both stop at the
    # solver's tolerance, so the log odds agree closely, not exactly
    np.testing.assert_allclose(by_weights, by_rows, atol=1e-3)


@pytest.fixture
def low_category_floor(monkeypatch):
    """Lower the floors to the fixture's size: control categories need one denial and one
    approval, and groups 10 rows in the model. At the real floors no DTI band in the 151-row
    fixture qualifies, and about 60 rows reach the regression."""
    monkeypatch.setattr(config, "MIN_CONTROL_CATEGORY_OUTCOMES", 1)
    monkeypatch.setattr(config, "MIN_CELL_APPLICATIONS", 10)


def _complete_rows(lar: pd.DataFrame) -> pd.DataFrame:
    """The fixture's rows with every control, with their sex group."""
    complete = lar[fairness.CONTROL_COLUMNS].notna().all(axis=1)
    groups = fairness.group_labels(lar, "sex")
    return lar.loc[complete, [*fairness.CONTROL_COLUMNS, config.TARGET]].assign(group=groups)


def test_rare_control_values_and_groups_are_left_out(lar_clean, low_category_floor):
    rows = _complete_rows(lar_clean)

    kept = fairness.drop_rare_values(rows)

    assert 0 < len(kept) < len(rows)
    for column in [*fairness.CAT_CONTROLS, "group"]:
        outcomes = kept.groupby(column, observed=True)[config.TARGET]
        assert (outcomes.sum() >= 1).all()
        assert ((outcomes.size() - outcomes.sum()) >= 1).all()
    assert (kept.groupby("group").size() >= config.MIN_CELL_APPLICATIONS).all()


def test_group_without_denials_keeps_its_row_but_gets_no_estimate(lar_clean, low_category_floor):
    # 12 approved applications with every control, relabeled as a group with no denials: it
    # passes the 10-application floor but not the floor of 1 denial
    complete = lar_clean[fairness.CONTROL_COLUMNS].notna().all(axis=1)
    approved = lar_clean.index[complete & (lar_clean[config.TARGET] == 0)][:12]
    lar = lar_clean.copy()
    lar["derived_sex"] = lar["derived_sex"].astype(object)
    lar.loc[approved, "derived_sex"] = "No denials"

    adjusted = fairness.adjusted_odds_ratios(lar, "sex", resamples=2).set_index("group")

    assert adjusted.loc["No denials", "applications"] == 12
    assert adjusted.loc["No denials", "applications_with_controls"] == 12
    assert adjusted.loc["No denials", "applications_in_model"] == 0
    assert adjusted.loc["No denials", "suppressed"]
    assert np.isnan(adjusted.loc["No denials", "adjusted_odds_ratio"])
    in_model = adjusted[~adjusted["suppressed"]]
    approvals = in_model["applications_in_model"] - in_model["denials_in_model"]
    assert (in_model["denials_in_model"] >= config.MIN_CONTROL_CATEGORY_OUTCOMES).all()
    assert (approvals >= config.MIN_CONTROL_CATEGORY_OUTCOMES).all()


def test_design_matrix_has_full_column_rank(lar_clean):
    rows = _complete_rows(lar_clean)
    estimated = ["Female", "Joint"]
    rows = rows[rows["group"].isin(["Male", *estimated])]

    X = fairness.design_matrix(rows, estimated)

    with_intercept = np.hstack([np.ones((len(X), 1)), X])
    assert np.linalg.matrix_rank(with_intercept) == with_intercept.shape[1]
    assert (X.std(axis=0) > 0).all()


def test_design_matrix_fails_on_a_repeated_column(lar_clean):
    rows = _complete_rows(lar_clean)
    # Two names for the same rows make two identical indicator columns
    rows = rows.assign(group=rows["group"].replace({"Joint": "Female"}))

    with pytest.raises(ValueError, match="rank"):
        fairness.design_matrix(rows, ["Female", "Female"])


def test_adjusted_odds_ratios_estimate_only_groups_above_the_floor(lar_clean, low_category_floor):
    adjusted = fairness.adjusted_odds_ratios(lar_clean, "sex", resamples=3).set_index("group")

    assert adjusted["applications"].sum() == len(lar_clean)
    assert (adjusted["applications_in_model"] <= adjusted["applications"]).all()
    assert adjusted.loc[config.FAIRNESS_REFERENCE_GROUPS["sex"], "adjusted_odds_ratio"] == 1.0
    estimated = adjusted[~adjusted["suppressed"]].drop(config.FAIRNESS_REFERENCE_GROUPS["sex"])
    assert len(estimated) > 0
    assert estimated[["raw_odds_ratio", "adjusted_odds_ratio", "ci_lower"]].notna().all().all()
    suppressed = adjusted[adjusted["suppressed"]]
    assert suppressed[["raw_odds_ratio", "adjusted_odds_ratio"]].isna().all().all()


def test_suppressed_reference_group_blanks_every_odds_ratio(lar_clean, low_category_floor):
    is_male = lar_clean["derived_sex"] == config.FAIRNESS_REFERENCE_GROUPS["sex"]
    few_men = pd.concat([lar_clean[~is_male], lar_clean[is_male].head(5)])

    adjusted = fairness.adjusted_odds_ratios(few_men, "sex", resamples=2)

    assert adjusted[["raw_odds_ratio", "adjusted_odds_ratio"]].isna().all().all()


def _hand_group(name: str, denied: tuple[int, int], approved: tuple[int, int]) -> tuple:
    """One group's labels, outcomes and predictions: denied and approved are (flagged at a 0.5
    threshold, not flagged) counts."""
    p_denied = [0.8] * denied[0] + [0.2] * denied[1] + [0.6] * approved[0] + [0.1] * approved[1]
    y_true = [1] * sum(denied) + [0] * sum(approved)
    return [name] * len(y_true), y_true, p_denied


# Groups whose scores at a 0.5 threshold can be counted by hand. A, the reference: 30 denied
# (24 flagged), 90 approved (18 flagged). B: 60 denied (30 flagged), 60 approved (6 flagged).
# C has 5 applications, under the floor. D has 10 denials, too few for recall; E has 5
# approvals, too few for a false positive rate.
HAND_GROUPS = [
    _hand_group("A", (24, 6), (18, 72)),
    _hand_group("B", (30, 30), (6, 54)),
    _hand_group("C", (1, 0), (0, 4)),
    _hand_group("D", (5, 5), (3, 27)),
    _hand_group("E", (20, 15), (1, 4)),
]
GROUPS, Y_TRUE, P_DENIED = (
    np.concatenate([group[part] for group in HAND_GROUPS]) for part in range(3)
)


def test_model_metrics_by_group_match_hand_counts():
    scores = fairness.model_metrics_by_group(
        Y_TRUE, P_DENIED, 0.5, pd.Series(GROUPS), "A"
    ).set_index("group")

    assert scores.loc["A", "selection_rate"] == pytest.approx(42 / 120)
    assert scores.loc["A", "recall"] == pytest.approx(0.8)
    assert scores.loc["A", "false_positive_rate"] == pytest.approx(18 / 90)
    assert scores.loc["A", "precision"] == pytest.approx(24 / 42)
    assert scores.loc["B", "selection_rate"] == pytest.approx(36 / 120)
    assert scores.loc["B", "recall"] == pytest.approx(0.5)
    in_b = GROUPS == "B"
    assert scores.loc["B", "recall"] == pytest.approx(
        recall_score(Y_TRUE[in_b], P_DENIED[in_b] >= 0.5)
    )
    assert scores.loc["B", "demographic_parity_difference"] == pytest.approx(36 / 120 - 42 / 120)
    assert scores.loc["B", "equal_opportunity_difference"] == pytest.approx(0.5 - 0.8)
    assert scores.loc["B", "calibration_in_the_large"] == pytest.approx(P_DENIED[in_b].mean() - 0.5)


def test_model_metrics_suppress_small_groups_and_keep_their_count():
    scores = fairness.model_metrics_by_group(
        Y_TRUE, P_DENIED, 0.5, pd.Series(GROUPS), "A"
    ).set_index("group")

    assert scores.loc["C", "suppressed"]
    assert scores.loc["C", "applications"] == 5
    assert (
        scores.loc[["C"], ["recall", "denials", "equal_opportunity_difference"]].isna().all().all()
    )
    assert scores.loc["A", "equal_opportunity_difference"] == 0
    assert np.isnan(scores.loc["A", "equal_opportunity_difference_ci_lower"])
    assert scores.loc["B", "equal_opportunity_difference_ci_lower"] < -0.3


def test_model_metrics_blank_rates_with_too_few_denials_or_approvals():
    scores = fairness.model_metrics_by_group(
        Y_TRUE, P_DENIED, 0.5, pd.Series(GROUPS), "A"
    ).set_index("group")

    few_denials = scores.loc["D"]
    assert not few_denials["suppressed"]
    assert few_denials[fairness.DENIAL_BASED_COLUMNS].isna().all()
    assert few_denials["false_positive_rate"] == pytest.approx(3 / 30)
    assert few_denials["selection_rate"] == pytest.approx(8 / 40)
    assert few_denials["denials"] == 10
    few_approvals = scores.loc["E"]
    assert np.isnan(few_approvals["false_positive_rate"])
    assert few_approvals["recall"] == pytest.approx(20 / 35)
    assert few_approvals["equal_opportunity_difference_ci_lower"] < 0


def test_missing_control_shares_count_rows_missing_any_control(lar_clean):
    shares = fairness.missing_control_shares(lar_clean)

    incomplete = lar_clean[fairness.CONTROL_COLUMNS].isna().any(axis=1)
    denied = lar_clean[config.TARGET] == 1
    assert shares["denied"] == pytest.approx(incomplete[denied].mean())
    assert shares["approved"] == pytest.approx(incomplete[~denied].mean())


def test_group_profiles_describe_each_group(lar_clean):
    profiles = fairness.group_profiles(lar_clean, "sex", ["Male", "Female"])

    assert profiles.index.tolist() == ["Male", "Female"]
    is_male = lar_clean["derived_sex"] == "Male"
    men = lar_clean[is_male]
    assert profiles.loc["Male", "applications"] == is_male.sum()
    assert profiles.loc["Male", "median_income_thousands"] == men["income"].median()
    home_purchase = men["loan_purpose"] == config.HOME_PURCHASE_CODE
    assert profiles.loc["Male", "home_purchase_share"] == pytest.approx(home_purchase.mean())
    assert profiles.loc["Male", "home_purchase_denial_rate"] == pytest.approx(
        men.loc[home_purchase, config.TARGET].mean()
    )


def _chart_table() -> pd.DataFrame:
    """A small table shaped like the adjusted and model tables, for the chart titles."""
    return pd.DataFrame(
        {
            "dimension": ["race", "race", "age"],
            "group": ["White", "Asian", "<25"],
            "reference_group": ["White", "White", "35-44"],
            "raw_odds_ratio": [np.nan, 0.9, 1.2],
            "adjusted_odds_ratio": [1.0, 1.4, 1.1],
            "ci_lower": [np.nan, 1.3, 0.9],
            "ci_upper": [np.nan, 1.5, 1.3],
        }
    )


def test_odds_ratio_chart_names_the_reference_and_the_focus_group():
    plt.switch_backend("Agg")

    ax = fairness.plot_adjusted_odds_ratios(_chart_table(), focus=("race", "Asian"))

    labels = [label.get_text() for label in ax.get_yticklabels()]
    assert labels == ["Race (vs White): Asian", "Age (vs 35-44): <25"]
    assert ax.figure.get_suptitle().startswith("Asian applicants had 1.40 times")
    plt.close(ax.figure)


@pytest.fixture
def report_paths(tmp_path: Path, monkeypatch) -> Path:
    """Send every fairness output, and metrics.json, to a temporary folder."""
    for name in [
        "FAIRNESS_RAW_PATH",
        "FAIRNESS_ADJUSTED_PATH",
        "FAIRNESS_MODEL_PATH",
        "FAIRNESS_RAW_FIGURE_PATH",
        "FAIRNESS_ADJUSTED_FIGURE_PATH",
        "FAIRNESS_CALIBRATION_FIGURE_PATH",
        "FAIRNESS_RECALL_FIGURE_PATH",
        "METRICS_PATH",
    ]:
        monkeypatch.setattr(config, name, tmp_path / getattr(config, name).name)
    return tmp_path


def test_run_fairness_writes_tables_charts_and_keeps_other_metrics(
    lar_clean, report_paths, low_category_floor
):
    plt.switch_backend("Agg")
    config.METRICS_PATH.write_text(json.dumps({"model": "logistic regression"}), encoding="utf-8")
    X, y = features.split_features_target(lar_clean)
    model = train.build_logit_pipeline(None).fit(X, y)

    section = fairness.run_fairness(lar_clean, model, 0.25, resamples=2)

    metrics = json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
    assert metrics["model"] == "logistic regression"
    assert metrics["fairness"] == section
    assert section["note"] == fairness.ASSOCIATION_NOTE
    assert set(section["missing_control_share"]) == {"denied", "approved"}
    for path in [
        config.FAIRNESS_RAW_PATH,
        config.FAIRNESS_ADJUSTED_PATH,
        config.FAIRNESS_MODEL_PATH,
    ]:
        assert len(pd.read_csv(path)) > 0
    assert len(list(report_paths.glob("fairness_*.png"))) == 4
    model_table = pd.read_csv(config.FAIRNESS_MODEL_PATH)
    assert (model_table["activity_year"] == config.TEST_YEAR).all()
