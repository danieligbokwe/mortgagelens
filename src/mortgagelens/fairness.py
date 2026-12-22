"""Compare denial rates and the model's errors across groups of applicants.

Each group column (race, ethnicity, sex and age, config.FAIRNESS_GROUP_COLUMNS) is compared
with a reference group (config.FAIRNESS_REFERENCE_GROUPS) in three ways:
1. Raw gaps: each group's denial rate with a Wilson 95% interval, per year statewide and per
   year and metro, and its gap from the reference group in percentage points, with Newcombe's
   interval for a difference between two rates.
2. Adjusted gaps: a logistic regression of denied on the group plus application and
   neighborhood controls (CONTROL_COLUMNS), read as an adjusted odds ratio against the
   reference group, with a bootstrap 95% interval. It uses the rows with every control,
   leaving out control categories and groups with fewer than
   config.MIN_CONTROL_CATEGORY_OUTCOMES denials or approvals.
3. The final model on the test year, group by group: the share it flags as likely denied, the
   share of denials it flags (recall), the share of approvals it flags (false positive rate),
   precision, PR-AUC, and its mean prediction against the actual denial rate
   (calibration-in-the-large), with each group's difference from the reference group.

What the numbers can and cannot say: every gap is an association. Public HMDA has no credit
score, assets or employment history, so the controls leave out much of what a lender weighs.
An adjusted gap that remains is not proof of discrimination, and a gap that closes is not
proof that there is no discrimination.

How groups are labeled. The cleaned table keeps HMDA's derived labels as reported (see
docs/data_dictionary.md), and every application is counted in one group per column:
- "Joint" (applicant and co-applicant in different groups) is its own group, never merged
  with the reference group or split between two groups.
- "Race Not Available", "Ethnicity Not Available", "Sex Not Available" and "Free Form Text
  Only" (an answer written in with no box ticked) stay as their own groups.
- Age is the applicant's age band; its 8888 code (not applicable) is a missing value in the
  cleaned table and becomes "Age Not Available". Age bands are listed youngest first.
- A rate with fewer than config.MIN_CELL_APPLICATIONS cases in its denominator (applications
  for a denial rate, denials for recall, approvals for a false positive rate) is left blank,
  with its gaps; the row stays, with its counts.

Sources: Wilson (1927), "Probable inference, the law of succession, and statistical
inference", JASA 22(158); Newcombe (1998), "Interval estimation for the difference between
independent proportions", Statistics in Medicine 17(8), method 10; Efron and Tibshirani (1993)
for the bootstrap; scikit-learn's LogisticRegression, where alpha=0 fits without a penalty
(https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html).
The group metrics follow the definitions of demographic parity and equal opportunity in
Hardt, Price and Srebro (2016), "Equality of opportunity in supervised learning".

Reads:  the cleaned LAR table (data/processed/lar.parquet), the fitted final model and its
        cost threshold, passed in by the caller.
Writes: reports/fairness_raw.csv, reports/fairness_adjusted.csv, reports/fairness_model.csv,
        the fairness section of reports/metrics.json and reports/figures/fairness_*.png
        (run_fairness).
"""

import json
import logging
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils import resample
from threadpoolctl import threadpool_limits

from mortgagelens import config, features, plots, predict

logger = logging.getLogger(__name__)

# Controls for the adjusted gaps. Income and loan amount are logged, as in the model. The
# loan-to-value ratio and the tract's income (as a percent of its metro's) and minority share
# stay as percents. DTI band, loan type, purpose, metro and year are categories; the year is
# a control because the regression pools every year and denial rates move between years.
LOG_CONTROLS = ["income", "loan_amount"]
NUM_CONTROLS = [
    "loan_to_value_ratio",
    "tract_to_msa_income_percentage",
    "tract_minority_population_percent",
]
CAT_CONTROLS = [
    "debt_to_income_ratio",
    "loan_type",
    "loan_purpose",
    "derived_msa_md",
    "activity_year",
]
CONTROL_COLUMNS = LOG_CONTROLS + NUM_CONTROLS + CAT_CONTROLS
# Every column run_fairness reads, so the caller can load only these
FAIRNESS_TABLE_COLUMNS = list(
    dict.fromkeys(
        [
            *config.FAIRNESS_GROUP_COLUMNS.values(),
            *CONTROL_COLUMNS,
            *features.FEATURE_COLUMNS,
            config.TARGET,
        ]
    )
)
# Labels that name no group, left off the calibration chart and never named in a title
UNNAMED_GROUPS = {*config.FAIRNESS_NOT_AVAILABLE_LABELS.values(), config.FREE_FORM_TEXT_LABEL}
# Age bands youngest first, then the missing age
AGE_GROUP_ORDER = [*config.AGE_CATEGORIES, config.FAIRNESS_NOT_AVAILABLE_LABELS["age"]]
# The open-ended age bands in words; the others read "aged 25 to 34"
AGE_GROUP_WORDS = {"<25": "under 25", ">74": "over 74"}
# A rate and its interval, blanked together when a group is suppressed
RATE_COLUMNS = ["denial_rate", "ci_lower", "ci_upper"]
# Each difference from the reference group, keyed by its column: (the rate it compares, and
# that rate's numerator and denominator for the Wilson interval)
MODEL_DIFFERENCES = {
    "demographic_parity_difference": ("selection_rate", "flagged", "applications"),
    "equal_opportunity_difference": ("recall", "true_positives", "denials"),
}
MODEL_SCORE_COLUMNS = [
    "denial_rate",
    "mean_predicted",
    "calibration_in_the_large",
    "selection_rate",
    "recall",
    "false_positive_rate",
    "precision",
    "pr_auc",
]
# Scores whose denominator is the group's denials, blanked when it has too few
DENIAL_BASED_COLUMNS = [
    "recall",
    "pr_auc",
    "equal_opportunity_difference",
    "equal_opportunity_difference_ci_lower",
    "equal_opportunity_difference_ci_upper",
]
MODEL_COUNT_COLUMNS = ["denials", "flagged", "true_positives"]
ASSOCIATION_NOTE = (
    "Gaps are associations. The controls lack credit score, assets and employment, so an "
    "adjusted gap is not proof of discrimination, and a closed gap is not proof that there is "
    "no discrimination."
)


def group_labels(lar: pd.DataFrame, dimension: str) -> pd.Series:
    """Label each application's group in one group column, with no missing labels.

    Args:
        lar: Cleaned rows with the column config.FAIRNESS_GROUP_COLUMNS[dimension].
        dimension: "race", "ethnicity", "sex" or "age".

    Returns:
        The group of each row as text, named group and indexed like lar. A missing value
        (an 8888 age) becomes config.FAIRNESS_NOT_AVAILABLE_LABELS[dimension].
    """
    column = lar[config.FAIRNESS_GROUP_COLUMNS[dimension]].astype(object)
    labels = column.where(column.notna(), config.FAIRNESS_NOT_AVAILABLE_LABELS[dimension])
    return labels.astype(str).rename("group")


def sort_groups(table: pd.DataFrame, cell_columns: list[str], dimension: str) -> pd.DataFrame:
    """Sort one group column's table by cell, then group: age bands youngest first, other
    groups alphabetically.

    Args:
        table: Rows with group and the cell_columns.
        cell_columns: Columns to sort by before the group, such as activity_year.
        dimension: The group column the table covers.

    Returns:
        The table in that order, with rows numbered from 0.
    """
    group_key = table["group"]
    if dimension == "age":
        group_key = group_key.map({band: rank for rank, band in enumerate(AGE_GROUP_ORDER)})
    keys = table[cell_columns].assign(group_key=group_key)
    order = keys.sort_values([*cell_columns, "group_key"], kind="stable").index
    return table.loc[order].reset_index(drop=True)


def applicants_phrase(dimension: str, group: str) -> str:
    """Name a group's applicants in a sentence.

    Args:
        dimension: The group column.
        group: The group's label.

    Returns:
        "Asian applicants", "applicants aged 25 to 34", "applicants under 25", ...
    """
    if dimension != "age":
        return f"{group} applicants"
    if group in AGE_GROUP_WORDS:
        return f"applicants {AGE_GROUP_WORDS[group]}"
    return f"applicants aged {group.replace('-', ' to ')}"


def wilson_interval(successes: np.ndarray, trials: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Wilson score interval for a rate, at config.CONFIDENCE_LEVEL.

    Unlike the plain rate plus or minus two standard errors, it stays between 0 and 1 and
    keeps its coverage when the rate is near 0 or 1 or the count is small.

    Args:
        successes: Counts of the outcome, such as denials.
        trials: Counts of tries, such as applications; 0 gives a missing interval.

    Returns:
        The lower and upper ends.
    """
    successes = np.asarray(successes, dtype=float)
    trials = np.where(np.asarray(trials, dtype=float) > 0, trials, np.nan)
    z = NormalDist().inv_cdf(1 - (1 - config.CONFIDENCE_LEVEL) / 2)
    rate = successes / trials
    denominator = 1 + z**2 / trials
    center = (rate + z**2 / (2 * trials)) / denominator
    half_width = z / denominator * np.sqrt(rate * (1 - rate) / trials + z**2 / (4 * trials**2))
    return center - half_width, center + half_width


def difference_interval(
    rate: np.ndarray,
    interval: tuple[np.ndarray, np.ndarray],
    reference_rate: np.ndarray,
    reference_interval: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Newcombe's interval for rate minus reference_rate, built from their Wilson intervals.

    Args:
        rate: A group's rate.
        interval: Its Wilson interval, (lower, upper).
        reference_rate: The reference group's rate.
        reference_interval: Its Wilson interval, (lower, upper).

    Returns:
        The lower and upper ends of the interval for the difference.
    """
    lower, upper = interval
    reference_lower, reference_upper = reference_interval
    difference = rate - reference_rate
    below = np.sqrt((rate - lower) ** 2 + (reference_upper - reference_rate) ** 2)
    above = np.sqrt((upper - rate) ** 2 + (reference_rate - reference_lower) ** 2)
    return difference - below, difference + above


def _suppress_rates(counts: pd.DataFrame) -> pd.DataFrame:
    """Add denial_rate, its Wilson interval and suppressed; blank them for small groups.

    Args:
        counts: One row per group and cell, with applications and denials.

    Returns:
        A new table; a suppressed row keeps its applications but not its denials or rate.
    """
    counts = counts.copy()
    counts["suppressed"] = counts["applications"] < config.MIN_CELL_APPLICATIONS
    counts["denial_rate"] = counts["denials"] / counts["applications"]
    counts["ci_lower"], counts["ci_upper"] = wilson_interval(
        counts["denials"], counts["applications"]
    )
    counts[RATE_COLUMNS] = counts[RATE_COLUMNS].mask(counts["suppressed"])
    counts["denials"] = counts["denials"].astype("Int64").mask(counts["suppressed"])
    return counts


def denial_rates_by_group(lar: pd.DataFrame, dimension: str, by_metro: bool) -> pd.DataFrame:
    """Count applications and denials per year and group, statewide or per metro.

    Args:
        lar: Cleaned rows with activity_year, derived_msa_md, denied and the group column.
        dimension: "race", "ethnicity", "sex" or "age".
        by_metro: One cell per metro if True; otherwise one statewide cell per year, with
            metro set to config.ALL_METROS_LABEL.

    Returns:
        One row per cell and group, sorted by sort_groups: dimension, activity_year, metro,
        group, applications, denials, suppressed, denial_rate, ci_lower and ci_upper.
    """
    if by_metro:
        metro = lar["derived_msa_md"].rename("metro")
    else:
        metro = pd.Series(config.ALL_METROS_LABEL, index=lar.index, name="metro")
    keys = [lar["activity_year"], metro, group_labels(lar, dimension)]
    counts = (
        lar.groupby(keys, observed=True)[config.TARGET]
        .agg(applications="size", denials="sum")
        .reset_index()
    )
    counts.insert(0, "dimension", dimension)
    counts = sort_groups(counts, ["activity_year", "metro"], dimension)
    return _suppress_rates(counts)


def add_reference_gap(rates: pd.DataFrame, dimension: str) -> pd.DataFrame:
    """Add each group's gap from the reference group in the same year and metro.

    Args:
        rates: A table from denial_rates_by_group.
        dimension: The group column the table covers.

    Returns:
        A new table with reference_group, reference_denial_rate, and gap_pp with its interval
        (gap_ci_lower_pp, gap_ci_upper_pp), in percentage points. Gaps are blank where either
        group is suppressed or the cell has no reference group.
    """
    reference_group = config.FAIRNESS_REFERENCE_GROUPS[dimension]
    cell = ["activity_year", "metro"]
    reference = rates.loc[rates["group"] == reference_group, [*cell, *RATE_COLUMNS]]
    reference = reference.rename(columns={name: f"reference_{name}" for name in RATE_COLUMNS})
    gaps = rates.merge(reference, on=cell, how="left")
    lower, upper = difference_interval(
        gaps["denial_rate"],
        (gaps["ci_lower"], gaps["ci_upper"]),
        gaps["reference_denial_rate"],
        (gaps["reference_ci_lower"], gaps["reference_ci_upper"]),
    )
    gaps.insert(gaps.columns.get_loc("group") + 1, "reference_group", reference_group)
    gaps["gap_pp"] = (gaps["denial_rate"] - gaps["reference_denial_rate"]) * 100
    gaps["gap_ci_lower_pp"] = lower * 100
    gaps["gap_ci_upper_pp"] = upper * 100
    # The reference group's gap from itself is 0 by definition, with no interval
    is_reference = gaps["group"] == reference_group
    gaps.loc[is_reference, ["gap_ci_lower_pp", "gap_ci_upper_pp"]] = np.nan
    return gaps.drop(columns=["reference_ci_lower", "reference_ci_upper"])


def raw_gaps(lar: pd.DataFrame) -> pd.DataFrame:
    """Denial rates and gaps from the reference group, for every group column, statewide and per
    metro, per year.

    Args:
        lar: Cleaned rows with activity_year, derived_msa_md, denied and the group columns.

    Returns:
        The tables from add_reference_gap, stacked.
    """
    tables = [
        add_reference_gap(denial_rates_by_group(lar, dimension, by_metro), dimension)
        for dimension in config.FAIRNESS_GROUP_COLUMNS
        for by_metro in (False, True)
    ]
    return pd.concat(tables, ignore_index=True)


def build_control_transformer(lar: pd.DataFrame) -> ColumnTransformer:
    """Build the preprocessing for the controls: log and standardize, standardize, one-hot.

    Categories are one-hot encoded against features.CAT_REFERENCES (Boston, conventional, home
    purchase, DTI 20%-<30%) and the earliest year in lar, so no column repeats another, which
    a regression without a penalty needs. There is no imputer: the regression uses only rows
    with every control.

    Args:
        lar: The rows the transformer will be fit on, for the earliest year.

    Returns:
        An unfitted ColumnTransformer that takes CONTROL_COLUMNS.
    """
    references = {**features.CAT_REFERENCES, "activity_year": str(lar["activity_year"].min())}
    log_pipeline = Pipeline(
        [
            ("log", FunctionTransformer(np.log, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipeline = Pipeline(
        [
            ("to_text", FunctionTransformer(features.to_text_categories)),
            (
                "cat_encoder",
                OneHotEncoder(
                    drop=[references[column] for column in CAT_CONTROLS], sparse_output=False
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("log", log_pipeline, LOG_CONTROLS),
            ("num", StandardScaler(), NUM_CONTROLS),
            ("cat", cat_pipeline, CAT_CONTROLS),
        ]
    )


def group_indicators(groups: pd.Series, estimated: list[str]) -> np.ndarray:
    """One 0/1 column per estimated group; the reference group reads 0 in every column.

    Args:
        groups: Each row's group, from group_labels.
        estimated: The groups to compare with the reference group, in column order.

    Returns:
        An array with one row per application and one column per estimated group.
    """
    return (groups.to_numpy()[:, None] == np.array(estimated)[None, :]).astype(float)


def fit_adjusted_logit(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    start: LogisticRegression | None = None,
) -> LogisticRegression:
    """Fit an unpenalized logistic regression of denied on the design matrix.

    A penalty would shrink the coefficients toward 0 and so understate the gaps. The
    newton-cholesky solver reaches the exact fit in about 5 steps on many rows and few
    columns; starting from an earlier fit's coefficients cuts a bootstrap refit to about 2.

    Args:
        X: The design matrix from design_matrix.
        y: Outcomes, 1 denied and 0 approved.
        sample_weight: How many times each row counts, for the bootstrap.
        start: A fitted model whose coefficients the solver starts from.

    Returns:
        The fitted model; its first coefficients are the groups' log odds ratios.
    """
    logit = LogisticRegression(alpha=0.0, solver="newton-cholesky", max_iter=config.LOGIT_MAX_ITER)
    if start is not None:
        logit.set_params(warm_start=True)
        logit.coef_ = start.coef_.copy()
        logit.intercept_ = start.intercept_.copy()
    # One math-library thread: on about 200,000 rows and 50 columns, a fit took 3.7 s on one
    # thread and 8.8 s on twelve, which spend their time waiting on each other
    with threadpool_limits(limits=1):
        return logit.fit(X, y, sample_weight=sample_weight)


def bootstrap_log_odds(
    X: np.ndarray, y: np.ndarray, n_groups: int, resamples: int, full_fit: LogisticRegression
) -> np.ndarray:
    """Refit the adjusted regression on bootstrap resamples of the rows.

    Resample b draws as many rows as there are, with replacement, using
    random_state=config.RANDOM_STATE + b. Each draw becomes a weight (how many times a row was
    drawn), which gives the same fit as the resampled rows without copying X. Every refit
    starts from the fit on all rows.

    Args:
        X: The design matrix from design_matrix.
        y: Outcomes.
        n_groups: How many of X's first columns are group indicators.
        resamples: The number of resamples.
        full_fit: The fit on all rows, from fit_adjusted_logit.

    Returns:
        One row per resample, one column per group.
    """
    rows = np.arange(len(y))
    estimates = []
    for b in range(resamples):
        drawn = resample(rows, random_state=config.RANDOM_STATE + b)
        weights = np.bincount(drawn, minlength=len(y))
        refit = fit_adjusted_logit(X, y, sample_weight=weights, start=full_fit)
        estimates.append(refit.coef_[0, :n_groups])
    return np.array(estimates)


def percentile_interval(estimates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The middle config.CONFIDENCE_LEVEL of bootstrap estimates, column by column."""
    tail_percent = (1 - config.CONFIDENCE_LEVEL) / 2 * 100
    return (
        np.percentile(estimates, tail_percent, axis=0),
        np.percentile(estimates, 100 - tail_percent, axis=0),
    )


def _rare_values(rows: pd.DataFrame, column: str) -> pd.Series:
    """True for rows whose value in column has fewer denials or approvals than the floor."""
    by_value = rows.groupby(column, observed=True)[config.TARGET]
    denials = by_value.transform("sum")
    approvals = by_value.transform("size") - denials
    floor = config.MIN_CONTROL_CATEGORY_OUTCOMES
    return (denials < floor) | (approvals < floor)


def drop_rare_values(rows: pd.DataFrame) -> pd.DataFrame:
    """Leave out rows in a control category or group with few denials, approvals or rows.

    Each control category and each group needs at least config.MIN_CONTROL_CATEGORY_OUTCOMES
    denials and as many approvals; with fewer, a bootstrap resample can draw none of its
    denials (or approvals), its coefficient runs off to infinity and the fit turns singular.
    Each group also needs config.MIN_CELL_APPLICATIONS rows. Leaving out one category's or
    group's rows can push another under its floor, so the checks repeat until no row is left
    out.

    Args:
        rows: Rows with CAT_CONTROLS, group and denied, every control present.

    Returns:
        The rows whose every category and group passes the floors, counted on the rows kept.
    """
    while True:
        rare = pd.Series(False, index=rows.index)
        for column in [*CAT_CONTROLS, "group"]:
            rare |= _rare_values(rows, column)
        group_size = rows.groupby("group")["group"].transform("size")
        rare |= group_size < config.MIN_CELL_APPLICATIONS
        if not rare.any():
            return rows
        rows = rows[~rare]


def _outcome_counts(rows: pd.DataFrame, suffix: str) -> pd.DataFrame:
    """Applications and denials per group, as applications_{suffix} and denials_{suffix}."""
    return rows.groupby("group")[config.TARGET].agg(
        **{f"applications_{suffix}": "size", f"denials_{suffix}": "sum"}
    )


def adjusted_counts(lar: pd.DataFrame, dimension: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the rows the adjusted regression can use, and count each group along the way.

    Args:
        lar: Cleaned rows with CONTROL_COLUMNS, denied and the group column.
        dimension: "race", "ethnicity", "sex" or "age".

    Returns:
        The rows for the regression, with a group column (from drop_rare_values); and per
        group: applications (all rows), applications_with_controls and
        denials_with_controls (rows with every control), applications_in_model and
        denials_in_model (rows in the regression, 0 for a group left out), and suppressed
        (no rows in the regression).
    """
    groups = group_labels(lar, dimension)
    complete = lar[CONTROL_COLUMNS].notna().all(axis=1)
    with_controls = lar.loc[complete, [*CONTROL_COLUMNS, config.TARGET]].assign(
        group=groups[complete]
    )
    rows = drop_rare_values(with_controls)
    counts = pd.DataFrame({"applications": groups.value_counts()})
    counts = counts.join(_outcome_counts(with_controls, "with_controls"))
    counts = counts.join(_outcome_counts(rows, "in_model")).fillna(0).astype(int)
    counts["suppressed"] = counts["applications_in_model"] == 0
    return rows, counts.rename_axis("group")


def odds_from_counts(denials: pd.Series, applications: pd.Series) -> pd.Series:
    """The odds of denial, denials / approvals."""
    return denials / (applications - denials)


def raw_odds_ratios(counts: pd.DataFrame, reference: str) -> pd.Series:
    """Each group's odds of denial over the reference group's, with no controls.

    Args:
        counts: The per-group table from adjusted_counts; the reference group must be in it.
        reference: The reference group's name.

    Returns:
        The odds ratio per group, on the rows the adjusted regression uses; blank for
        suppressed groups.
    """
    odds = odds_from_counts(counts["denials_in_model"], counts["applications_in_model"])
    return (odds / odds[reference]).where(~counts["suppressed"])


def design_matrix(rows: pd.DataFrame, estimated: list[str]) -> np.ndarray:
    """The group indicators, then the preprocessed controls, checked to have full rank.

    Each category is encoded against a dropped reference, and the model adds its own
    intercept, so no column can be built from the others unless the data make it so. The
    check catches that case before the solver does.

    Args:
        rows: Rows of the reference group and the estimated groups, from adjusted_counts.
        estimated: The groups to compare with the reference group, in column order.

    Returns:
        One row per application: the group columns first, then the controls.

    Raises:
        ValueError: If the columns plus an intercept are not linearly independent.
    """
    controls = build_control_transformer(rows).fit_transform(rows[CONTROL_COLUMNS])
    X = np.hstack([group_indicators(rows["group"], estimated), controls])
    # The rank of the small cross-product matrix equals the rank of the design with an
    # intercept, without copying the design or decomposing all of its rows
    column_sums = X.sum(axis=0)
    cross_products = np.block([[len(X), column_sums], [column_sums[:, None], X.T @ X]])
    rank = np.linalg.matrix_rank(cross_products)
    if rank < cross_products.shape[0]:
        raise ValueError(f"design matrix has rank {rank} for {cross_products.shape[0]} columns")
    return X


def estimate_odds_ratios(rows: pd.DataFrame, estimated: list[str], resamples: int) -> pd.DataFrame:
    """Fit the adjusted regression once and on bootstrap resamples.

    The controls' scaling and encoding are fit once on all rows, not per resample: they only
    put the controls on a common scale and do not change the group coefficients.

    Args:
        rows: Rows of the reference group and the estimated groups, from adjusted_counts.
        estimated: The groups to compare with the reference group.
        resamples: The number of bootstrap resamples.

    Returns:
        adjusted_odds_ratio, ci_lower and ci_upper, indexed by group.
    """
    X = design_matrix(rows, estimated)
    y = rows[config.TARGET].to_numpy()
    full_fit = fit_adjusted_logit(X, y)
    log_odds = full_fit.coef_[0, : len(estimated)]
    bootstrap = bootstrap_log_odds(X, y, len(estimated), resamples, full_fit)
    lower, upper = percentile_interval(bootstrap)
    return pd.DataFrame(
        {
            "adjusted_odds_ratio": np.exp(log_odds),
            "ci_lower": np.exp(lower),
            "ci_upper": np.exp(upper),
        },
        index=pd.Index(estimated, name="group"),
    )


def adjusted_odds_ratios(
    lar: pd.DataFrame, dimension: str, resamples: int = config.BOOTSTRAP_RESAMPLES
) -> pd.DataFrame:
    """Each group's odds of denial against the reference group's, before and after controls.

    An odds ratio of 1.5 means 50% higher odds of denial than the reference group; after
    controls, for applications alike in CONTROL_COLUMNS. raw_odds_ratio uses the same rows
    with no controls, so the two differ only by the controls. Rows missing any control, and
    categories and groups below the floors of drop_rare_values, are left out of both.

    Args:
        lar: Cleaned rows with CONTROL_COLUMNS, denied and the group column.
        dimension: "race", "ethnicity", "sex" or "age".
        resamples: The number of bootstrap resamples.

    Returns:
        One row per group, sorted by sort_groups: dimension, group, reference_group, the
        counts from adjusted_counts, raw_odds_ratio, adjusted_odds_ratio, ci_lower and
        ci_upper. The reference group reads 1; suppressed groups, and every group if the
        reference group is suppressed, are blank.
    """
    rows, table = adjusted_counts(lar, dimension)
    reference = config.FAIRNESS_REFERENCE_GROUPS[dimension]
    estimated = []
    if reference in table.index and not table.loc[reference, "suppressed"]:
        estimated = table.index[~table["suppressed"] & (table.index != reference)].tolist()
    if estimated:
        table["raw_odds_ratio"] = raw_odds_ratios(table, reference)
        table = table.join(estimate_odds_ratios(rows, estimated, resamples))
        table.loc[reference, "adjusted_odds_ratio"] = 1.0
    else:
        table[["raw_odds_ratio", "adjusted_odds_ratio", "ci_lower", "ci_upper"]] = np.nan
    table = table.reset_index()
    table.insert(0, "dimension", dimension)
    table.insert(2, "reference_group", reference)
    return sort_groups(table, [], dimension)


def adjusted_gaps(lar: pd.DataFrame, resamples: int = config.BOOTSTRAP_RESAMPLES) -> pd.DataFrame:
    """The tables from adjusted_odds_ratios for every group column, stacked.

    Args:
        lar: Cleaned rows with CONTROL_COLUMNS, denied and the group columns.
        resamples: The number of bootstrap resamples per group column.

    Returns:
        One row per group column and group.
    """
    tables = []
    for dimension in config.FAIRNESS_GROUP_COLUMNS:
        logger.info("adjusted odds ratios for %s, %d bootstrap resamples", dimension, resamples)
        tables.append(adjusted_odds_ratios(lar, dimension, resamples))
    return pd.concat(tables, ignore_index=True)


def missing_control_shares(lar: pd.DataFrame) -> dict[str, float]:
    """The share of denied and of approved applications missing at least one control.

    Args:
        lar: Cleaned rows with CONTROL_COLUMNS and denied.

    Returns:
        {"denied": share, "approved": share}.
    """
    incomplete = lar[CONTROL_COLUMNS].isna().any(axis=1)
    shares = incomplete.groupby(lar[config.TARGET]).mean()
    return {"denied": float(shares.loc[1]), "approved": float(shares.loc[0])}


def group_profiles(lar: pd.DataFrame, dimension: str, groups: list[str]) -> pd.DataFrame:
    """What kind of loans each group applies for, and how often its home purchases are denied.

    Args:
        lar: Cleaned rows with the group column, loan_purpose, loan_type, income and denied.
        dimension: The group column, such as "race".
        groups: The groups to describe, in row order.

    Returns:
        One row per group: applications, denial_rate, home_purchase_share,
        conventional_share, median_income_thousands and home_purchase_denial_rate.
    """
    labels = group_labels(lar, dimension)
    home_purchase = lar["loan_purpose"] == config.HOME_PURCHASE_CODE
    conventional = lar["loan_type"].map(config.LOAN_TYPE_LABELS) == "Conventional"
    profiles = pd.DataFrame(
        {
            "group": labels,
            "denied": lar[config.TARGET],
            "home_purchase": home_purchase,
            "conventional": conventional,
            "income": lar["income"],
        }
    )
    by_group = profiles.groupby("group").agg(
        applications=("denied", "size"),
        denial_rate=("denied", "mean"),
        home_purchase_share=("home_purchase", "mean"),
        conventional_share=("conventional", "mean"),
        median_income_thousands=("income", "median"),
    )
    by_group["home_purchase_denial_rate"] = (
        profiles[home_purchase].groupby("group")["denied"].mean()
    )
    return by_group.loc[groups]


def _share(count: int, total: int) -> float:
    """count / total, or NaN when total is 0."""
    return count / total if total else np.nan


def group_model_scores(y_true: np.ndarray, p_denied: np.ndarray, flagged: np.ndarray) -> dict:
    """The model's scores for one group's applications.

    Args:
        y_true: Outcomes, 1 denied and 0 approved.
        p_denied: Predicted probabilities of denial.
        flagged: True where the call is "likely denied".

    Returns:
        applications, denials, flagged and true_positives (denials flagged) as counts;
        denial_rate, mean_predicted, calibration_in_the_large (mean_predicted minus
        denial_rate), selection_rate (share flagged), recall, false_positive_rate, precision
        and pr_auc. A score with nothing to divide by, or PR-AUC for a group with one
        outcome only, is NaN.
    """
    denials = int(y_true.sum())
    true_positives = int((flagged & (y_true == 1)).sum())
    false_positives = int((flagged & (y_true == 0)).sum())
    both_outcomes = 0 < denials < len(y_true)
    return {
        "applications": len(y_true),
        "denials": denials,
        "flagged": int(flagged.sum()),
        "true_positives": true_positives,
        "denial_rate": y_true.mean(),
        "mean_predicted": p_denied.mean(),
        "calibration_in_the_large": p_denied.mean() - y_true.mean(),
        "selection_rate": flagged.mean(),
        "recall": _share(true_positives, denials),
        "false_positive_rate": _share(false_positives, len(y_true) - denials),
        "precision": _share(true_positives, int(flagged.sum())),
        "pr_auc": average_precision_score(y_true, p_denied) if both_outcomes else np.nan,
    }


def add_model_differences(scores: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Add each group's difference from the reference group, with Newcombe's interval.

    demographic_parity_difference compares the share flagged as likely denied;
    equal_opportunity_difference compares recall, the share of actual denials flagged. A
    blank rate, in the group or the reference group, gives a blank difference.

    Args:
        scores: One row per group, indexed by group, from group_model_scores.
        reference: The reference group's name.

    Returns:
        A new table with each difference and its _ci_lower and _ci_upper; blank if the
        reference group is missing or suppressed. The reference group's own differences are
        0, with no interval.
    """
    scores = scores.copy()
    is_reference = scores.index == reference
    for difference, (rate, numerator, denominator) in MODEL_DIFFERENCES.items():
        interval = wilson_interval(scores[numerator], scores[denominator])
        if reference in scores.index:
            position = scores.index.get_loc(reference)
            reference_rate = scores[rate].iloc[position]
            reference_interval = (interval[0][position], interval[1][position])
        else:
            reference_rate, reference_interval = np.nan, (np.nan, np.nan)
        lower, upper = difference_interval(
            scores[rate], interval, reference_rate, reference_interval
        )
        scores[difference] = scores[rate] - reference_rate
        scores[f"{difference}_ci_lower"] = np.where(is_reference, np.nan, lower)
        scores[f"{difference}_ci_upper"] = np.where(is_reference, np.nan, upper)
    return scores


def blank_small_denominators(scores: pd.DataFrame) -> pd.DataFrame:
    """Blank each rate whose denominator has fewer than config.MIN_CELL_APPLICATIONS cases.

    Every score is blank for a group with too few applications (suppressed); recall and
    PR-AUC for too few denials; the false positive rate for too few approvals.

    Args:
        scores: One row per group, from group_model_scores.

    Returns:
        A new table with suppressed added and those scores blank.
    """
    scores = scores.copy()
    floor = config.MIN_CELL_APPLICATIONS
    scores["suppressed"] = scores["applications"] < floor
    scores[MODEL_SCORE_COLUMNS] = scores[MODEL_SCORE_COLUMNS].mask(scores["suppressed"])
    few_denials = scores["denials"] < floor
    scores[["recall", "pr_auc"]] = scores[["recall", "pr_auc"]].mask(few_denials)
    few_approvals = (scores["applications"] - scores["denials"]) < floor
    scores["false_positive_rate"] = scores["false_positive_rate"].mask(few_approvals)
    return scores


def model_metrics_by_group(
    y_true: np.ndarray,
    p_denied: np.ndarray,
    threshold: float,
    groups: pd.Series,
    reference: str,
) -> pd.DataFrame:
    """Score the model group by group, and compare each group with the reference group.

    Args:
        y_true: Outcomes, 1 denied and 0 approved.
        p_denied: Predicted probabilities of denial.
        threshold: Probability at or above which the call is "likely denied".
        groups: Each application's group, in the same order.
        reference: The reference group's name.

    Returns:
        One row per group, with the counts and scores from group_model_scores, suppressed,
        and the differences from add_model_differences, blanked by blank_small_denominators.
        A suppressed group keeps its applications; its other counts are blank too.
    """
    y_true = np.asarray(y_true)
    p_denied = np.asarray(p_denied)
    flagged = p_denied >= threshold
    labels = np.asarray(groups)
    rows = {}
    for group in sorted(set(labels)):
        in_group = labels == group
        rows[group] = group_model_scores(y_true[in_group], p_denied[in_group], flagged[in_group])
    scores = pd.DataFrame.from_dict(rows, orient="index").rename_axis("group")
    scores = blank_small_denominators(scores)
    shown = scores[~scores["suppressed"]]
    scores = scores.join(add_model_differences(shown, reference).drop(columns=shown.columns))
    for column in MODEL_COUNT_COLUMNS:
        scores[column] = scores[column].astype("Int64").mask(scores["suppressed"])
    return scores.reset_index()


def model_fairness(lar: pd.DataFrame, model: Pipeline, threshold: float) -> pd.DataFrame:
    """Score the final model on the test year, group by group, for every group column.

    Args:
        lar: Cleaned rows with features.FEATURE_COLUMNS, denied and the group columns.
        model: The fitted final pipeline, trained on the years before config.TEST_YEAR.
        threshold: The model's cost threshold.

    Returns:
        The tables from model_metrics_by_group, stacked and sorted by sort_groups, with
        dimension, activity_year and reference_group.
    """
    lar_test = lar[lar["activity_year"] == config.TEST_YEAR]
    X_test, y_test = features.split_features_target(lar_test)
    p_test = predict.predict_for_evaluation(model, X_test)
    tables = []
    for dimension, reference in config.FAIRNESS_REFERENCE_GROUPS.items():
        groups = group_labels(lar_test, dimension)
        table = model_metrics_by_group(y_test, p_test, threshold, groups, reference)
        table.insert(0, "dimension", dimension)
        table.insert(1, "activity_year", config.TEST_YEAR)
        table.insert(3, "reference_group", reference)
        tables.append(sort_groups(table, [], dimension))
    return pd.concat(tables, ignore_index=True)


def _interval_table(
    table: pd.DataFrame,
    estimate: str,
    lower: np.ndarray,
    upper: np.ndarray,
    name_reference: bool = False,
) -> pd.DataFrame:
    """An estimate and its interval per row, indexed by a label for a chart.

    Args:
        table: Rows with dimension, group and reference_group.
        estimate: The column to draw.
        lower: The lower interval ends, one per row.
        upper: The upper interval ends, one per row.
        name_reference: Label rows "Race (vs White): Asian" instead of "Race: Asian", with
            the reference group's own row marked "(reference)" either way.

    Returns:
        estimate, lower and upper, indexed by the labels.
    """
    labels = []
    for dimension, group, reference in zip(
        table["dimension"], table["group"], table["reference_group"], strict=True
    ):
        prefix = dimension.capitalize()
        if name_reference:
            prefix = f"{prefix} (vs {reference})"
        suffix = " (reference)" if group == reference else ""
        labels.append(f"{prefix}: {group}{suffix}")
    return pd.DataFrame(
        {"estimate": table[estimate].to_numpy(), "lower": lower, "upper": upper},
        index=labels,
    )


def _reference_labels(estimates: pd.DataFrame) -> tuple[str, ...]:
    """The chart labels of the reference groups, drawn in dark gray."""
    return tuple(label for label in estimates.index if label.endswith(" (reference)"))


def _focus_row(table: pd.DataFrame, focus: tuple[str, str]) -> pd.Series | None:
    """The row of the focus group, (group column, group), in a chart's table, or None if the
    group is not in it (too few applications to show)."""
    dimension, group = focus
    rows = table[(table["dimension"] == dimension) & (table["group"] == group)]
    return rows.iloc[0] if len(rows) else None


def plot_raw_denial_rates(
    raw: pd.DataFrame, focus: tuple[str, str] = config.FAIRNESS_CHART_FOCUS
) -> plt.Axes:
    """Draw each group's statewide denial rate in the latest year, titled with one group's gap.

    Args:
        raw: The table from raw_gaps.
        focus: The (group column, group) the title compares with its reference group; a
            plain title if the group is not shown.

    Returns:
        The chart's axes.
    """
    year = raw["activity_year"].max()
    in_year = (raw["activity_year"] == year) & (raw["metro"] == config.ALL_METROS_LABEL)
    shown = raw[in_year & ~raw["suppressed"]]
    estimates = _interval_table(
        shown, "denial_rate", shown["ci_lower"].to_numpy(), shown["ci_upper"].to_numpy()
    )
    top = _focus_row(shown, focus)
    title = f"Denial rates by group in {year}"
    if top is not None:
        title = (
            f"In {year}, {top['denial_rate']:.1%} of "
            f"{applicants_phrase(top['dimension'], top['group'])} were denied,\nagainst "
            f"{top['reference_denial_rate']:.1%} of "
            f"{applicants_phrase(top['dimension'], top['reference_group'])}"
        )
    ax = plots.plot_interval_dots(
        estimates,
        title,
        f"Denial rate in {year}",
        "Denial rate, 95% Wilson interval",
        comparison=_reference_labels(estimates),
    )
    ax.xaxis.set_major_formatter("{x:.0%}")
    return ax


def plot_adjusted_odds_ratios(
    adjusted: pd.DataFrame, focus: tuple[str, str] = config.FAIRNESS_CHART_FOCUS
) -> plt.Axes:
    """Draw each group's odds ratio before and after controls, titled with one group's.

    Args:
        adjusted: The table from adjusted_gaps.
        focus: The (group column, group) the title names; a plain title if it has no
            estimate.

    Returns:
        The chart's axes.
    """
    shown = adjusted[
        adjusted["adjusted_odds_ratio"].notna() & (adjusted["group"] != adjusted["reference_group"])
    ]
    estimates = _interval_table(
        shown,
        "adjusted_odds_ratio",
        shown["ci_lower"].to_numpy(),
        shown["ci_upper"].to_numpy(),
        name_reference=True,
    )
    context = pd.Series(shown["raw_odds_ratio"].to_numpy(), index=estimates.index)
    top = _focus_row(shown, focus)
    title = "Odds of denial against the reference group, before and after controls"
    if top is not None:
        applicants = applicants_phrase(top["dimension"], top["group"])
        reference_applicants = applicants_phrase(top["dimension"], top["reference_group"])
        title = (
            f"{applicants[0].upper()}{applicants[1:]} had {top['adjusted_odds_ratio']:.2f} "
            f"times the odds of denial of\n{reference_applicants} after controls, and "
            f"{top['raw_odds_ratio']:.2f} times before"
        )
    return plots.plot_interval_dots(
        estimates,
        title,
        "Odds ratio of denial (log scale)",
        "After controls, 95% bootstrap interval",
        context=context,
        context_label="Before controls",
        reference=1.0,
        log_scale=True,
    )


def plot_model_calibration(model_table: pd.DataFrame) -> plt.Axes:
    """Draw each group's actual denial rate against the model's mean prediction.

    Groups with no stated race, ethnicity, sex or age (UNNAMED_GROUPS) are left off.

    Args:
        model_table: The table from model_fairness.

    Returns:
        The chart's axes.
    """
    shown = model_table[~model_table["suppressed"] & ~model_table["group"].isin(UNNAMED_GROUPS)]
    lower, upper = wilson_interval(shown["denials"], shown["applications"])
    estimates = _interval_table(shown, "denial_rate", lower, upper)
    context = pd.Series(shown["mean_predicted"].to_numpy(), index=estimates.index)
    largest_points = shown["calibration_in_the_large"].abs().max() * 100
    ax = plots.plot_interval_dots(
        estimates,
        f"In {config.TEST_YEAR}, the model's mean prediction is within {largest_points:.1f} "
        "points of the actual\ndenial rate for each group with a stated race, ethnicity, sex "
        "or age",
        f"Denial rate in {config.TEST_YEAR}",
        "Actual, 95% Wilson interval",
        context=context,
        context_label="Model's mean prediction",
        comparison=_reference_labels(estimates),
    )
    ax.xaxis.set_major_formatter("{x:.0%}")
    return ax


def plot_model_recall(
    model_table: pd.DataFrame,
    threshold: float,
    focus: tuple[str, str] = config.FAIRNESS_CHART_FOCUS,
) -> plt.Axes:
    """Draw the share of each group's denials the model flags at its threshold.

    Args:
        model_table: The table from model_fairness.
        threshold: The model's cost threshold.
        focus: The (group column, group) the title compares with its reference group; a
            plain title if the group is not shown.

    Returns:
        The chart's axes.
    """
    shown = model_table[model_table["recall"].notna()]
    lower, upper = wilson_interval(shown["true_positives"], shown["denials"])
    estimates = _interval_table(shown, "recall", lower, upper)
    top = _focus_row(shown, focus)
    title = f"Share of each group's {config.TEST_YEAR} denials flagged at {threshold:.2f}"
    if top is not None:
        reference_recall = top["recall"] - top["equal_opportunity_difference"]
        title = (
            f"At the {threshold:.2f} threshold, the model flags {top['recall']:.1%} of "
            f"{config.TEST_YEAR} denials\nfor "
            f"{applicants_phrase(top['dimension'], top['group'])}, against "
            f"{reference_recall:.1%} for "
            f"{applicants_phrase(top['dimension'], top['reference_group'])}"
        )
    ax = plots.plot_interval_dots(
        estimates,
        title,
        f"Recall: share of {config.TEST_YEAR} denials flagged as likely denied",
        "Recall, 95% Wilson interval",
        comparison=_reference_labels(estimates),
    )
    ax.xaxis.set_major_formatter("{x:.0%}")
    return ax


def save_figures(
    raw: pd.DataFrame, adjusted: pd.DataFrame, model_table: pd.DataFrame, threshold: float
) -> None:
    """Save the four fairness charts to reports/figures/.

    Args:
        raw: The table from raw_gaps.
        adjusted: The table from adjusted_gaps.
        model_table: The table from model_fairness.
        threshold: The model's cost threshold.
    """
    config.FAIRNESS_RAW_FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    plots.set_chart_style()
    charts = {
        config.FAIRNESS_RAW_FIGURE_PATH: plot_raw_denial_rates(raw),
        config.FAIRNESS_ADJUSTED_FIGURE_PATH: plot_adjusted_odds_ratios(adjusted),
        config.FAIRNESS_CALIBRATION_FIGURE_PATH: plot_model_calibration(model_table),
        config.FAIRNESS_RECALL_FIGURE_PATH: plot_model_recall(model_table, threshold),
    }
    for figure_path, ax in charts.items():
        ax.figure.savefig(figure_path, dpi=plots.FIGURE_DPI)
        plt.close(ax.figure)


def _records(table: pd.DataFrame) -> list[dict]:
    """A table as a list of dicts ready for JSON, with blank cells as null."""
    return json.loads(table.to_json(orient="records"))


def fairness_metrics(
    adjusted: pd.DataFrame,
    model_table: pd.DataFrame,
    threshold: float,
    resamples: int,
    missing_shares: dict[str, float],
) -> dict:
    """The fairness section of reports/metrics.json.

    Args:
        adjusted: The table from adjusted_gaps.
        model_table: The table from model_fairness.
        threshold: The model's cost threshold.
        resamples: The bootstrap resamples per group column.
        missing_shares: From missing_control_shares.

    Returns:
        The settings, the share of denied and approved applications missing a control, the
        adjusted odds ratios of the estimated groups, and the model's scores and differences
        for the groups that are not suppressed.
    """
    estimated = adjusted[adjusted["ci_lower"].notna()]
    return {
        "note": ASSOCIATION_NOTE,
        "group_columns": config.FAIRNESS_GROUP_COLUMNS,
        "reference_groups": config.FAIRNESS_REFERENCE_GROUPS,
        "min_cell_applications": config.MIN_CELL_APPLICATIONS,
        "controls": CONTROL_COLUMNS,
        "min_control_category_outcomes": config.MIN_CONTROL_CATEGORY_OUTCOMES,
        "missing_control_share": missing_shares,
        "bootstrap_resamples": resamples,
        "test_year": config.TEST_YEAR,
        "threshold": threshold,
        "adjusted_odds_ratios": _records(estimated),
        "model_by_group": _records(model_table[~model_table["suppressed"]]),
    }


def save_outputs(
    raw: pd.DataFrame, adjusted: pd.DataFrame, model_table: pd.DataFrame, section: dict
) -> None:
    """Write the three fairness tables and add the fairness section to reports/metrics.json.

    Args:
        raw: The table from raw_gaps.
        adjusted: The table from adjusted_gaps.
        model_table: The table from model_fairness.
        section: The section from fairness_metrics; the rest of metrics.json is kept.
    """
    config.FAIRNESS_RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(config.FAIRNESS_RAW_PATH, index=False)
    adjusted.to_csv(config.FAIRNESS_ADJUSTED_PATH, index=False)
    model_table.to_csv(config.FAIRNESS_MODEL_PATH, index=False)
    metrics = {}
    if config.METRICS_PATH.exists():
        metrics = json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
    metrics["fairness"] = section
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def run_fairness(
    lar: pd.DataFrame,
    model: Pipeline,
    threshold: float,
    resamples: int = config.BOOTSTRAP_RESAMPLES,
) -> dict:
    """Run the whole fairness analysis and save its tables, metrics section and charts.

    Args:
        lar: The cleaned LAR table, at least FAIRNESS_TABLE_COLUMNS.
        model: The fitted final pipeline, from predict.load_model.
        threshold: The model's cost threshold, from the model's metadata.
        resamples: The bootstrap resamples per group column.

    Returns:
        The fairness section written to reports/metrics.json.
    """
    raw = raw_gaps(lar)
    adjusted = adjusted_gaps(lar, resamples)
    model_table = model_fairness(lar, model, threshold)
    section = fairness_metrics(
        adjusted, model_table, threshold, resamples, missing_control_shares(lar)
    )
    save_outputs(raw, adjusted, model_table, section)
    save_figures(raw, adjusted, model_table, threshold)
    return section
