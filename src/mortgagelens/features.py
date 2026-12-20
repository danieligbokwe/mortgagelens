"""Choose the model's input columns and build the preprocessing that turns them into numbers.

The model uses only what a borrower can type into the app, plus their metro area. Everything
else in the cleaned table stays out, for one of three reasons:
- POST_DECISION_COLUMNS are set during the lender's review or after its decision, so they
  would hand the model the answer (action_taken is the outcome itself).
- OUTCOME_GIVEAWAY_COLUMNS look like application details, but notebook 01 shows their values
  track the outcome: no preapproval request in the cleaned table was denied, and 90.6% of
  applications coded 3 (not applicable) in initially_payable_to_institution were denied.
- PROTECTED_COLUMNS (race, ethnicity, sex and age) are for the fairness analysis only.
The lender (lei) and the census tract fields are also left out: the app ranks lenders on its
own, and a borrower doesn't know their tract's Census figures.

The preprocessing is a ColumnTransformer with a median imputer, a log
pipeline for long-tailed dollar amounts and a one-hot pipeline for categories. Missing values
are filled inside the pipeline, so each fit learns its medians from its own training rows. No
0/1 "was missing" columns are added: notebook 01 shows values go missing far more often for
denials, and the app always asks for every value, so such a column would only teach the model
a pattern the app never sees.

Reads:  the cleaned LAR table (data/processed/lar.parquet), passed in by the caller.
Writes: nothing.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from mortgagelens import config

# Dollar amounts with a long right tail: a log brings a $3M loan closer to the rest.
# loan_amount and property_value are in dollars, income in thousands.
LOG_ATTRIBS = ["loan_amount", "property_value", "income"]
# Other numbers: loan_to_value_ratio is a percent, loan_term is in months
NUM_ATTRIBS = ["loan_to_value_ratio", "loan_term"]
# Codes and bands. debt_to_income_ratio is a category because HMDA reports it in bands
# below 36% and above 49%, and notebook 02 shows denial does not rise in a straight line with it.
CAT_ATTRIBS = [
    "loan_type",
    "loan_purpose",
    "occupancy_type",
    "total_units",
    "derived_msa_md",
    "debt_to_income_ratio",
]
FEATURE_COLUMNS = LOG_ATTRIBS + NUM_ATTRIBS + CAT_ATTRIBS
# The reference group for each category, the one-hot column left out so each odds ratio reads
# against it. Each is the most common
# value, or for DTI the lowest common band.
CAT_REFERENCES = {
    "loan_type": "1",
    "loan_purpose": "1",
    "occupancy_type": "1",
    "total_units": "1",
    "derived_msa_md": "14454",
    "debt_to_income_ratio": "20%-<30%",
}
# The loan-to-income ratio is off by default: in a logistic regression its log is exactly the
# log loan amount minus the log income, which the model already has. Tree models, which can't
# subtract one input from another, may use it.
LOAN_TO_INCOME_ATTRIBS = ["loan_amount", "income"]
INCOME_UNIT_DOLLARS = 1000

# Words for each model input, for tables, charts and the app
NUMERIC_INPUT_LABELS = {
    "loan_amount": "Loan amount",
    "property_value": "Property value",
    "income": "Income",
    "loan_to_value_ratio": "Loan-to-value ratio",
    "loan_term": "Loan term",
}
# Each category column's name in words, and each of its codes in words
CATEGORY_FEATURE_LABELS = {
    "loan_type": ("Loan type", {str(code): name for code, name in config.LOAN_TYPE_LABELS.items()}),
    "loan_purpose": (
        "Loan purpose",
        {str(code): name for code, name in config.LOAN_PURPOSE_LABELS.items()},
    ),
    "occupancy_type": (
        "Occupancy",
        {str(code): name for code, name in config.OCCUPANCY_TYPE_LABELS.items()},
    ),
    "total_units": (
        "Units",
        {
            units: f"{units} unit" if units == "1" else f"{units} units"
            for units in config.TOTAL_UNITS_KEPT
        },
    ),
    "derived_msa_md": ("Metro", config.MSA_MD_NAMES),
    "debt_to_income_ratio": ("DTI", config.DEBT_TO_INCOME_DISPLAY_LABELS),
}
FEATURE_LABELS = {
    **NUMERIC_INPUT_LABELS,
    **{column: label for column, (label, _) in CATEGORY_FEATURE_LABELS.items()},
}
LOAN_TO_INCOME_LABEL = "Loan-to-income ratio"
# Words for the preprocessed numeric columns, as named by get_feature_names_out
NUMERIC_FEATURE_LABELS = {
    "log__loan_amount": "Loan amount (log)",
    "log__property_value": "Property value (log)",
    "log__income": "Income (log)",
    "loan_to_income__loan_to_income_ratio": f"{LOAN_TO_INCOME_LABEL} (log)",
    "num__loan_to_value_ratio": "Loan-to-value ratio",
    "num__loan_term": "Loan term",
}

POST_DECISION_COLUMNS = [
    "action_taken",
    config.TARGET,
    "denial_reason_1",
    "denial_reason_2",
    "denial_reason_3",
    "denial_reason_4",
    "interest_rate",
    "rate_spread",
    "hoepa_status",
    "total_loan_costs",
    "total_points_and_fees",
    "origination_charges",
    "discount_points",
    "lender_credits",
    "purchaser_type",
    "intro_rate_period",
    "prepayment_penalty_term",
    "aus_1",
    "aus_2",
    "aus_3",
    "aus_4",
    "aus_5",
]
OUTCOME_GIVEAWAY_COLUMNS = [
    "preapproval",
    "initially_payable_to_institution",
    "applicant_credit_score_type",
    "co_applicant_credit_score_type",
]
PROTECTED_COLUMNS = [
    "derived_race",
    "derived_ethnicity",
    "derived_sex",
    "applicant_age",
    "co_applicant_age",
    "applicant_age_above_62",
    "co_applicant_age_above_62",
    *[f"applicant_race_{number}" for number in range(1, 6)],
    *[f"co_applicant_race_{number}" for number in range(1, 6)],
    *[f"applicant_ethnicity_{number}" for number in range(1, 6)],
    *[f"co_applicant_ethnicity_{number}" for number in range(1, 6)],
    "applicant_race_observed",
    "co_applicant_race_observed",
    "applicant_ethnicity_observed",
    "co_applicant_ethnicity_observed",
    "applicant_sex",
    "co_applicant_sex",
    "applicant_sex_observed",
    "co_applicant_sex_observed",
]
EXCLUDED_COLUMNS = POST_DECISION_COLUMNS + OUTCOME_GIVEAWAY_COLUMNS + PROTECTED_COLUMNS


def split_features_target(lar: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Take the model's input columns and the outcome from the cleaned table.

    Args:
        lar: The cleaned LAR table, with every column in FEATURE_COLUMNS and denied.

    Returns:
        X, the FEATURE_COLUMNS in that order, and y, the denied column (1 denied, 0 approved).

    Raises:
        ValueError: If a feature column is also an excluded column, which would let the
            outcome or a protected characteristic into the model.
    """
    leaked = sorted(set(FEATURE_COLUMNS) & set(EXCLUDED_COLUMNS))
    if leaked:
        raise ValueError(f"excluded columns in FEATURE_COLUMNS: {leaked}")
    return lar[FEATURE_COLUMNS].copy(), lar[config.TARGET].copy()


def complete_rows(X: pd.DataFrame) -> pd.Series:
    """Flag the rows with a value in every feature column.

    Args:
        X: Feature columns from split_features_target.

    Returns:
        True for each row with no missing feature, indexed like X.
    """
    return X.notna().all(axis=1)


def _column_as_text(column: pd.Series) -> pd.Series:
    """Write one code or band column as text, with missing cells as NaN.

    Numeric codes go through whole numbers first, so a code sent as 2.0 becomes "2", the same
    text as the 2 stored in the cleaned table.

    Args:
        column: A numeric code column, a text column or a category column.

    Returns:
        The column as text.

    Raises:
        TypeError: If a numeric code is not a whole number, such as 2.5.
    """
    if pd.api.types.is_numeric_dtype(column):
        column = column.astype("Int64")
    return column.astype("object").astype(str).where(column.notna(), np.nan)


def to_text_categories(X: pd.DataFrame) -> pd.DataFrame:
    """Turn code and band columns into plain text, with missing cells as NaN.

    The cleaned table stores codes as nullable integers and the DTI bands as an ordered
    category; scikit-learn's imputer and encoder expect plain values, and text keeps codes
    such as loan_purpose 31 readable in the one-hot column names.

    Args:
        X: Code or band columns.

    Returns:
        A new table of the same shape holding text or NaN.
    """
    return X.apply(_column_as_text)


def check_categories(preprocess_pipeline: ColumnTransformer, X: pd.DataFrame) -> None:
    """Fail if X holds a category the fitted encoder never saw.

    The encoder maps an unseen category to the reference group without failing, which suits
    scoring a later year (a new code gets the reference's effect) but would silently mislead
    an app user, so anything that scores one applicant checks first.

    Args:
        preprocess_pipeline: A fitted ColumnTransformer from build_preprocess_pipeline.
        X: Feature columns to check.

    Raises:
        ValueError: If a code or band column holds a value outside the fitted categories.
    """
    encoder = preprocess_pipeline.named_transformers_["cat"].named_steps["cat_encoder"]
    as_text = to_text_categories(X[CAT_ATTRIBS])
    for column, known in zip(CAT_ATTRIBS, encoder.categories_, strict=True):
        unknown = sorted(set(as_text[column].dropna()) - set(known))
        if unknown:
            raise ValueError(f"column {column} holds categories the model never saw: {unknown}")


def loan_to_income_ratio(X: np.ndarray) -> np.ndarray:
    """Divide the loan amount (dollars) by the yearly income (thousands of dollars).

    Args:
        X: Two columns, loan_amount then income, with no missing values.

    Returns:
        One column: the loan as a multiple of yearly income.
    """
    X = np.asarray(X, dtype=float)
    return X[:, [0]] / (X[:, [1]] * INCOME_UNIT_DOLLARS)


def _loan_to_income_name(function_transformer: FunctionTransformer, feature_names_in) -> list[str]:
    """Name the column loan_to_income_ratio makes, for get_feature_names_out."""
    return ["loan_to_income_ratio"]


def _log_pipeline() -> Pipeline:
    """Median fill, log, then standardize: for the long-tailed dollar amounts."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )


def _loan_to_income_pipeline() -> Pipeline:
    """Median fill, the loan-to-income ratio, its log, then standardize."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "ratio",
                FunctionTransformer(loan_to_income_ratio, feature_names_out=_loan_to_income_name),
            ),
            ("log", FunctionTransformer(np.log, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )


def _num_pipeline() -> Pipeline:
    """Median fill, then standardize."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def _cat_pipeline() -> Pipeline:
    """Text, most frequent fill, then one-hot without each column's reference group.

    handle_unknown="ignore" maps a category the training years never saw to the reference
    group instead of failing; check_categories catches it where that would mislead.
    """
    references = [CAT_REFERENCES[column] for column in CAT_ATTRIBS]
    return Pipeline(
        [
            ("to_text", FunctionTransformer(to_text_categories, feature_names_out="one-to-one")),
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "cat_encoder",
                OneHotEncoder(drop=references, handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )


def build_preprocess_pipeline(include_loan_to_income: bool = False) -> ColumnTransformer:
    """Build the preprocessing for the model's input columns.

    Numbers are filled with the training median, dollar amounts are logged, and every number is
    standardized, so logistic regression coefficients compare features on one scale. Categories
    are filled with the most frequent value, then one-hot encoded against CAT_REFERENCES.

    Args:
        include_loan_to_income: Add the log loan-to-income ratio, for models that can't build
            it from the log amounts themselves.

    Returns:
        An unfitted ColumnTransformer that takes FEATURE_COLUMNS and returns a DataFrame.
    """
    transformers = [("log", _log_pipeline(), LOG_ATTRIBS)]
    if include_loan_to_income:
        transformers.append(("loan_to_income", _loan_to_income_pipeline(), LOAN_TO_INCOME_ATTRIBS))
    transformers += [
        ("num", _num_pipeline(), NUM_ATTRIBS),
        ("cat", _cat_pipeline(), CAT_ATTRIBS),
    ]
    return ColumnTransformer(transformers).set_output(transform="pandas")
