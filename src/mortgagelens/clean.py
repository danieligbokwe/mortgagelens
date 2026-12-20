"""Stage the raw LAR table, then clean it into the table used for analysis and modeling.

The LAR (Loan/Application Register) is HMDA's file with one row per mortgage application.
action_taken is what happened to the application: 1 loan originated, 2 approved but not
accepted, 3 denied, 4 withdrawn by the applicant, 5 closed as incomplete, 6 loan purchased
from another lender, 7-8 preapproval requests (denied / approved but not accepted).

Staging (build_staging) is the first layer above the raw data: it makes the columns convenient
to work with without changing what they say. It keeps every row and makes only two changes:
1. Hyphens in column names become underscores ("derived_msa-md" -> derived_msa_md,
   "co-applicant_age" -> co_applicant_age, "aus-1" -> aus_1, ...). The MSA/MD is the
   Metropolitan Statistical Area / Division, the metro area; AUS is the automated
   underwriting system, the software a lender uses to screen an application.
2. Columns holding no placeholder codes in the MA 2023-2025 data are stored as numbers
   (config.STAGED_INTEGER_COLUMNS and config.STAGED_DECIMAL_COLUMNS). A placeholder code
   stands in for a missing value:
   - 'NA': not applicable
   - 'Exempt': a small lender legally skipped the field
   - 1111: Exempt, in code columns
   - 8888 / 9999: not applicable / no co-applicant, in age columns
Every other column stays exactly as reported, as text, codes included. config.py explains why
identifiers and a few code columns stay text. The number conversion is strict on purpose: if
a new state or year brings a code such as 'NA' into one of the numeric columns, staging fails
with an error naming the column, instead of the code silently becoming a missing value.

Cleaning (build_clean_lar) turns the staged table into the cleaned one through small named
steps, so each can be tested on its own. cleaning_funnel and values_made_missing count what the
steps change, for the data cleaning notebook. The steps, in order:
1. keep_decided_applications: keep action_taken 1-3, the applications with a lender decision.
2. Six population filters (drop_reverse_mortgages, drop_business_loans,
   drop_open_end_lines_of_credit, keep_first_liens, keep_one_to_four_unit_homes,
   keep_site_built_homes) narrow the data to standard home mortgages, because lenders judge
   other products by different rules. They keep closed-end loans (paid out once, not a
   credit line), first liens (the main mortgage on the home, not a second loan behind it)
   and consumer loans (not for a business), on site-built homes with 1 to 4 units.
3. drop_unused_columns: drop columns that are constant or repeated after the filters, set
   during the lender's review or after its decision, or detail behind the derived race,
   ethnicity and sex columns.
4. replace_placeholder_codes, then set_column_types: placeholder codes become missing values,
   then columns that hold numbers become numbers, and the debt-to-income and age bands become
   ordered categories.
5. blank_census_gaps: census tract and county values that mark a gap in the data become
   missing.
6. recode_metros_to_current_boundaries: years before the 2024 metro boundary change get the
   metro codes their county has today.
7. blank_impossible_values: incomes and loan-to-value ratios that can't be true become missing.
8. add_denied_target and add_lender_names: add the outcome to model and each lender's name.
Every step returns a new table and leaves its input unchanged. Type conversions are strict,
like staging: a value outside its expected codes or categories raises an error.

This uses basic pandas: to_numeric, the nullable Int32 type, the category type for codes,
ordered categories and merge follow the pandas docs. Each step is tested in tests/test_clean.py
against real rows.

Reads:  the raw LAR table (every column text), e.g. from mortgagelens.load.read_interim_lar;
        the lender list, from mortgagelens.load.read_interim_filers.
Writes: data/interim/lar_staged.parquet and data/processed/lar.parquet (see write_lar).
"""

import logging
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from mortgagelens import config, load

logger = logging.getLogger(__name__)


def _to_number(column: pd.Series, number_type: str) -> pd.Series:
    """Convert one text column to numbers, failing loudly on anything that is not a number.

    Args:
        column: A column of text; blank cells are missing values.
        number_type: "Int32" for whole numbers (empty cells allowed) or "float64" for decimals.

    Returns:
        The column as numbers; missing cells stay missing.

    Raises:
        ValueError: If a cell is not a number, or is not a whole number in an "Int32" column.
    """
    # pd.to_numeric turns empty text into a missing value without complaint, so it is
    # rejected here; blank cells in the raw table are already missing, never empty text
    if (column == "").any():
        raise ValueError(f"column {column.name} holds empty text, which is not a number")
    try:
        # pd.to_numeric raises on text such as 'NA'; its default, errors="raise", is what makes
        # the conversion strict
        numbers = pd.to_numeric(column, errors="raise")
        return numbers.astype(number_type)
    except (ValueError, TypeError) as error:
        raise ValueError(
            f"column {column.name} holds a value that is not a {number_type} number: {error}"
        ) from error


def build_staging(lar_raw: pd.DataFrame) -> pd.DataFrame:
    """Rename the columns to snake_case and store the numeric columns as numbers.

    Args:
        lar_raw: The raw LAR table, every column as text, with the original hyphenated names.

    Returns:
        A new table with the same rows and columns in the same order; the raw table is
        not changed.

    Raises:
        ValueError: If a column that should be numeric holds a value that is not a number.
    """
    lar = lar_raw.rename(columns=lambda name: name.replace("-", "_"))
    for column in config.STAGED_INTEGER_COLUMNS:
        lar[column] = _to_number(lar[column], "Int32")
    for column in config.STAGED_DECIMAL_COLUMNS:
        lar[column] = _to_number(lar[column], "float64")
    return lar


def _keep_rows(lar: pd.DataFrame, column: str, kept_values: tuple) -> pd.DataFrame:
    """Keep the rows whose column holds one of the kept values.

    Args:
        lar: A LAR table.
        column: The column to filter on.
        kept_values: The values to keep; rows with any other value, or none, are dropped.

    Returns:
        A new table with only the kept rows; their row labels are unchanged.
    """
    return lar[lar[column].isin(kept_values)]


def keep_decided_applications(lar: pd.DataFrame) -> pd.DataFrame:
    """Keep applications with a lender decision: action_taken 1, 2 or 3.

    Codes 4 and 5 (withdrawn, closed as incomplete) end before a decision; 6 is a loan bought
    from another lender, which this lender never decided on; 7 and 8 are decisions on a
    preapproval request, not on a full application. None of them says anything about the odds
    of approval.

    Args:
        lar: The staged LAR table.

    Returns:
        A new table with only originated (1), approved but not accepted (2) and denied (3)
        applications.
    """
    return _keep_rows(lar, "action_taken", config.DECIDED_ACTION_CODES)


def drop_reverse_mortgages(lar: pd.DataFrame) -> pd.DataFrame:
    """Drop reverse mortgages, and rows where the lender reported the field as Exempt.

    A reverse mortgage lets an older owner borrow against the home's value and repay only when
    the home is sold, so it is a different product with its own rules.

    Args:
        lar: A LAR table with reverse_mortgage (1 yes, 2 no, 1111 Exempt) as text.

    Returns:
        A new table with only rows that are not reverse mortgages.
    """
    return _keep_rows(lar, "reverse_mortgage", config.REVERSE_MORTGAGE_KEPT)


def drop_business_loans(lar: pd.DataFrame) -> pd.DataFrame:
    """Drop loans made mainly for a business or commercial purpose, and Exempt rows.

    Such loans are judged on the business, not on a household's finances.

    Args:
        lar: A LAR table with business_or_commercial_purpose (1 yes, 2 no, 1111 Exempt) as text.

    Returns:
        A new table with only consumer loans.
    """
    return _keep_rows(
        lar, "business_or_commercial_purpose", config.BUSINESS_OR_COMMERCIAL_PURPOSE_KEPT
    )


def drop_open_end_lines_of_credit(lar: pd.DataFrame) -> pd.DataFrame:
    """Drop open-end lines of credit, and Exempt rows.

    An open-end line of credit, usually a HELOC (home equity line of credit), is a credit line
    the owner draws on over time. Lenders judge it differently from a closed-end mortgage,
    which pays out once.

    Args:
        lar: A LAR table with open_end_line_of_credit (1 yes, 2 no, 1111 Exempt) as text.

    Returns:
        A new table with only closed-end loans.
    """
    return _keep_rows(lar, "open_end_line_of_credit", config.OPEN_END_LINE_OF_CREDIT_KEPT)


def keep_first_liens(lar: pd.DataFrame) -> pd.DataFrame:
    """Keep first-lien loans, the main mortgage on a home.

    A subordinate lien is a second loan behind an existing mortgage; it is repaid only after
    the first, so lenders judge it differently.

    Args:
        lar: A LAR table with lien_status (1 first lien, 2 subordinate lien) as a number.

    Returns:
        A new table with only first liens.
    """
    return _keep_rows(lar, "lien_status", config.LIEN_STATUS_KEPT)


def keep_one_to_four_unit_homes(lar: pd.DataFrame) -> pd.DataFrame:
    """Keep loans on buildings of 1 to 4 homes.

    Buildings of 5 or more homes are apartment buildings, financed as commercial property.

    Args:
        lar: A LAR table with total_units as text ("1" to "4", then bands such as "5-24").

    Returns:
        A new table with only 1-4 unit properties.
    """
    return _keep_rows(lar, "total_units", config.TOTAL_UNITS_KEPT)


def keep_site_built_homes(lar: pd.DataFrame) -> pd.DataFrame:
    """Keep loans on site-built homes.

    Manufactured homes are built in a factory and are often financed under different rules,
    sometimes as personal property rather than real estate.

    Args:
        lar: A LAR table with construction_method (1 site-built, 2 manufactured) as a number.

    Returns:
        A new table with only site-built homes.
    """
    return _keep_rows(lar, "construction_method", config.CONSTRUCTION_METHOD_KEPT)


def drop_unused_columns(lar: pd.DataFrame) -> pd.DataFrame:
    """Drop the columns the analysis and model won't use, including those that the lender
    sets during its review or after its decision, so they would leak the outcome.

    The others are constant or repeated after the filters, or are detail behind the derived
    race, ethnicity and sex columns. config.CLEANED_DROPPED_COLUMNS lists them with the reason
    for each group. Run this after the population filters, which need some of the dropped
    columns.

    Args:
        lar: The staged LAR table after the population filters.

    Returns:
        A new table with exactly config.CLEANED_KEPT_COLUMNS, in that order.

    Raises:
        ValueError: If the columns left are not exactly config.CLEANED_KEPT_COLUMNS, for example
            because a new year of data adds a column.
    """
    lar = lar.drop(columns=list(config.CLEANED_DROPPED_COLUMNS))
    if list(lar.columns) != list(config.CLEANED_KEPT_COLUMNS):
        unexpected = sorted(set(lar.columns) - set(config.CLEANED_KEPT_COLUMNS))
        absent = sorted(set(config.CLEANED_KEPT_COLUMNS) - set(lar.columns))
        raise ValueError(
            "columns left after the drop differ from config.CLEANED_KEPT_COLUMNS in name or "
            "order: "
            f"unexpected {unexpected}, absent {absent}"
        )
    return lar


def replace_placeholder_codes(lar: pd.DataFrame) -> pd.DataFrame:
    """Turn placeholder codes into missing values in the text columns that can hold them.

    'NA' (not applicable) and 'Exempt' become missing in config.PLACEHOLDER_COLUMNS. 1111
    (Exempt, in code columns) becomes missing only in config.EXEMPT_CODE_COLUMNS, because in
    amount columns such as income 1111 is a real value. 8888 (not applicable) and 9999 (no
    co-applicant) become missing in the age columns. Using pandas' own missing value instead of
    several codes keeps later steps simple, since pandas and scikit-learn imputers both
    recognize it. The census tract and
    county codes are handled by blank_census_gaps.

    Args:
        lar: A LAR table after drop_unused_columns.

    Returns:
        A new table where those codes are missing values; the columns are still text.
    """
    lar = lar.copy()
    for column in config.PLACEHOLDER_COLUMNS:
        lar[column] = lar[column].mask(lar[column].isin(config.PLACEHOLDER_CODES))
    for column in config.EXEMPT_CODE_COLUMNS:
        lar[column] = lar[column].mask(lar[column] == config.EXEMPT_CODE)
    for column in config.AGE_COLUMNS:
        lar[column] = lar[column].mask(lar[column].isin(config.AGE_PLACEHOLDER_CODES))
    return lar


def _to_ordered_category(column: pd.Series, categories: tuple[str, ...]) -> pd.Series:
    """Convert a text column to an ordered category, failing loudly on any unknown value.

    Args:
        column: A column of text; missing cells stay missing.
        categories: Every allowed value, from lowest to highest.

    Returns:
        The column as an ordered category.

    Raises:
        ValueError: If a cell holds a value that is not in categories.
    """
    # pandas would turn an unknown value into a missing one without complaint, so unknown
    # values are rejected first
    unknown = sorted(set(column.dropna()) - set(categories))
    if unknown:
        raise ValueError(f"column {column.name} holds values outside its categories: {unknown}")
    return column.astype(pd.CategoricalDtype(categories=list(categories), ordered=True))


def set_column_types(lar: pd.DataFrame) -> pd.DataFrame:
    """Store the columns that are still text as numbers or ordered categories.

    - Decimals: loan_to_value_ratio, property_value and income
      (config.CLEANED_DECIMAL_COLUMNS).
    - Whole numbers: loan_term, total_units, tract_owner_occupied_units and the code columns
      negative_amortization, interest_only_payment, balloon_payment,
      other_nonamortizing_features, applicant_credit_score_type,
      co_applicant_credit_score_type, submission_of_application,
      initially_payable_to_institution and denial_reason_1 (config.CLEANED_INTEGER_COLUMNS).
    - Ordered categories, lowest first: debt_to_income_ratio, applicant_age and
      co_applicant_age.
    - Text, unchanged: the identifiers lei (the lender's 20-character ID), state_code,
      derived_msa_md, county_code and census_tract; the derived_race, derived_ethnicity and
      derived_sex labels; conforming_loan_limit; and the two age_above_62 Yes/No flags.

    Args:
        lar: A LAR table after replace_placeholder_codes.

    Returns:
        A new table with the cleaned types.

    Raises:
        ValueError: If a cell is not a number in a numeric column, or not one of the allowed
            categories in a banded column, for example a placeholder code a new year brings.
    """
    lar = lar.copy()
    for column in config.CLEANED_DECIMAL_COLUMNS:
        lar[column] = _to_number(lar[column], "float64")
    for column in config.CLEANED_INTEGER_COLUMNS:
        lar[column] = _to_number(lar[column], "Int32")
    lar["debt_to_income_ratio"] = _to_ordered_category(
        lar["debt_to_income_ratio"], config.DEBT_TO_INCOME_CATEGORIES
    )
    for column in config.AGE_COLUMNS:
        lar[column] = _to_ordered_category(lar[column], config.AGE_CATEGORIES)
    return lar


def blank_census_gaps(lar: pd.DataFrame) -> pd.DataFrame:
    """Turn census values that mark a gap in the data (no tract, no county, impossible zeros)
    into missing values.

    A census tract is a neighborhood of about 4,000 people, as drawn by the Census. When a row
    has no tract ('NA'), every tract field reads 0, which describes no real neighborhood, so
    the tract and its fields become missing. A county code of 'NA' becomes missing. Zeros in
    config.ZERO_IS_MISSING_COLUMNS become missing, because 0 can't be a real value there.
    derived_msa_md 99999 (outside any metro area) is a real group and stays.

    Args:
        lar: A LAR table after set_column_types.

    Returns:
        A new table with those values missing.
    """
    lar = lar.copy()
    no_tract = lar["census_tract"] == config.NOT_APPLICABLE_CODE
    for column in ["census_tract", *config.TRACT_COLUMNS]:
        lar[column] = lar[column].mask(no_tract)
    no_county = lar["county_code"] == config.NOT_APPLICABLE_CODE
    lar["county_code"] = lar["county_code"].mask(no_county)
    for column in config.ZERO_IS_MISSING_COLUMNS:
        lar[column] = lar[column].mask(lar[column] == 0)
    return lar


def recode_metros_to_current_boundaries(lar: pd.DataFrame) -> pd.DataFrame:
    """Give rows from before the 2024 metro boundary change the metro code their county has now.

    The federal metro boundaries changed for 2024, and HMDA codes each year's rows to the
    boundaries in force that year. In MA 2023, Hampshire County is coded 44140 (Springfield),
    but from 2024 it is 11200 (Amherst Town-Northampton); Franklin County is coded 44140 in
    2023 but 99999 (outside any metro area) from 2024. Recoding the earlier years by county
    (config.CURRENT_MSA_MD_BY_COUNTY) makes a metro code mean the same place in every year.

    Args:
        lar: A LAR table after blank_census_gaps, with activity_year, county_code and
            derived_msa_md.

    Returns:
        A new table where rows before config.METRO_BOUNDARIES_CURRENT_FROM_YEAR in the listed
        counties carry the current metro code; every other row is unchanged.
    """
    lar = lar.copy()
    current_codes = lar["county_code"].map(config.CURRENT_MSA_MD_BY_COUNTY)
    earlier_year = lar["activity_year"] < config.METRO_BOUNDARIES_CURRENT_FROM_YEAR
    recode = earlier_year & current_codes.notna()
    lar.loc[recode, "derived_msa_md"] = current_codes[recode]
    return lar


def blank_impossible_values(lar: pd.DataFrame) -> pd.DataFrame:
    """Turn incomes and loan-to-value ratios that can't be true into missing values; extreme
    but possible values are kept as reported, not capped.

    Incomes at or below config.INCOME_IMPOSSIBLE_AT_OR_BELOW_THOUSANDS and loan-to-value ratios
    above config.LOAN_TO_VALUE_IMPOSSIBLE_ABOVE_PERCENT become missing. Whether to cap extreme
    values is a modeling choice.

    Args:
        lar: A LAR table after set_column_types, with income and loan_to_value_ratio as numbers.

    Returns:
        A new table with those values missing.
    """
    lar = lar.copy()
    impossible_income = lar["income"] <= config.INCOME_IMPOSSIBLE_AT_OR_BELOW_THOUSANDS
    lar["income"] = lar["income"].mask(impossible_income)
    impossible_ratio = lar["loan_to_value_ratio"] > config.LOAN_TO_VALUE_IMPOSSIBLE_ABOVE_PERCENT
    lar["loan_to_value_ratio"] = lar["loan_to_value_ratio"].mask(impossible_ratio)
    return lar


def add_denied_target(lar: pd.DataFrame) -> pd.DataFrame:
    """Add the outcome to model: denied is 1 for a denied application, 0 for an approved one.

    Denial is the rarer outcome, so it is the positive class (the outcome the model is built
    to flag); the chance of approval is 1 minus the chance of denial.

    Args:
        lar: A LAR table after keep_decided_applications.

    Returns:
        A new table with a denied column of 0s and 1s.

    Raises:
        ValueError: If the table still holds undecided applications (action_taken 4-8), which
            would wrongly count as approved.
    """
    if not lar["action_taken"].isin(config.DECIDED_ACTION_CODES).all():
        raise ValueError(
            "run keep_decided_applications first: action_taken codes 4-8 have no decision"
        )
    lar = lar.copy()
    # Code 3 is a denial; codes 1 and 2 are approvals
    lar["denied"] = (lar["action_taken"] == config.DENIED_ACTION_CODE).astype(int)
    return lar


def add_lender_names(lar: pd.DataFrame, filers: pd.DataFrame) -> pd.DataFrame:
    """Add each lender's name, matched on its LEI and the activity year.

    The LEI (Legal Entity Identifier) is a lender's 20-character ID; the filers list maps it
    to the lender's name for each year. A lender missing from the list gets a missing name
    and a warning in the log (every MA 2023-2025 lender is in the list).

    Args:
        lar: A LAR table with lei and activity_year.
        filers: The lender list from load.read_interim_filers: lei, activity_year,
            institution_name and lar_count, all text.

    Returns:
        A new table with a lender_name column, holding the same rows in the same order.

    Raises:
        ValueError: If the join changes the number of rows, which happens when the filers
            list holds the same lender twice in one year.
    """
    lender_names = filers[["lei", "activity_year", "institution_name"]].rename(
        columns={"institution_name": "lender_name"}
    )
    # The filers list stores the year as text, the LAR as a number; the keys must match
    lender_names["activity_year"] = _to_number(lender_names["activity_year"], "Int32")
    lar_named = lar.merge(lender_names, on=["lei", "activity_year"], how="left")
    if len(lar_named) != len(lar):
        raise ValueError(
            f"adding lender names changed the row count from {len(lar):,} to "
            f"{len(lar_named):,}: the filers list repeats a lender within a year"
        )
    # merge numbers the rows afresh; keeping the original labels means this step, like the
    # others, changes only columns
    lar_named.index = lar.index
    unmatched_rows = int(lar_named["lender_name"].isna().sum())
    if unmatched_rows:
        logger.warning("%d rows have a lender missing from the filers list", unmatched_rows)
    return lar_named


def _run_step(
    step: Callable[..., pd.DataFrame], lar: pd.DataFrame, *args: pd.DataFrame
) -> pd.DataFrame:
    """Run one cleaning step and log the row count before and after it.

    Args:
        step: A cleaning function that takes the table first.
        lar: The table to clean.
        *args: Any further tables the step takes, such as the lender list.

    Returns:
        The step's result.
    """
    rows_before = len(lar)
    lar = step(lar, *args)
    logger.info("%s: %d rows -> %d rows", step.__name__, rows_before, len(lar))
    return lar


def build_clean_lar(lar_staged: pd.DataFrame, filers: pd.DataFrame) -> pd.DataFrame:
    """Run every cleaning step in order, logging the row count after each.

    Args:
        lar_staged: The staged LAR table from build_staging.
        filers: The lender list from load.read_interim_filers.

    Returns:
        The cleaned table: config.CLEANED_KEPT_COLUMNS plus denied and lender_name, with rows
        numbered from 0. The staged table is not changed.

    Raises:
        ValueError: If a step finds a value or column it does not expect (see each step).
    """
    # The row filters come first: drop_unused_columns removes the columns they filter on
    lar = _run_step(keep_decided_applications, lar_staged)
    lar = _run_step(drop_reverse_mortgages, lar)
    lar = _run_step(drop_business_loans, lar)
    lar = _run_step(drop_open_end_lines_of_credit, lar)
    lar = _run_step(keep_first_liens, lar)
    lar = _run_step(keep_one_to_four_unit_homes, lar)
    lar = _run_step(keep_site_built_homes, lar)
    lar = _run_step(drop_unused_columns, lar)
    # Codes become missing before the types are set, because 'NA' is not a number
    lar = _run_step(replace_placeholder_codes, lar)
    lar = _run_step(set_column_types, lar)
    # The gap and impossible-value checks compare numbers, so they follow set_column_types
    lar = _run_step(blank_census_gaps, lar)
    lar = _run_step(recode_metros_to_current_boundaries, lar)
    lar = _run_step(blank_impossible_values, lar)
    lar = _run_step(add_denied_target, lar)
    lar = _run_step(add_lender_names, lar, filers)
    # The filters left gaps in the row labels; numbering the rows 0, 1, 2, ... again gives
    # the saved table a plain index
    return lar.reset_index(drop=True)


# The row filters in the order build_clean_lar runs them, each with a label for the funnel
ROW_FILTER_STEPS = (
    ("Keep decided applications", keep_decided_applications),
    ("Drop reverse mortgages and Exempt flags", drop_reverse_mortgages),
    ("Drop business loans", drop_business_loans),
    ("Drop lines of credit", drop_open_end_lines_of_credit),
    ("Keep first liens", keep_first_liens),
    ("Keep 1 to 4 unit homes", keep_one_to_four_unit_homes),
    ("Keep site-built homes", keep_site_built_homes),
)


def _funnel_row(step_label: str, lar: pd.DataFrame, rows_before: int) -> dict:
    """Describe the table left after one row filter.

    Args:
        step_label: The filter's label in the funnel.
        lar: The table after the filter.
        rows_before: The number of rows before the filter.

    Returns:
        The step label, rows left and dropped, lenders left, and the denial rate among the
        rows with a lender decision (action_taken 1 to 3).
    """
    # Codes 4 to 8 have no decision on a full application, so they would dilute the rate
    decided = lar[lar["action_taken"].isin(config.DECIDED_ACTION_CODES)]
    return {
        "step": step_label,
        "rows_left": len(lar),
        "rows_dropped": rows_before - len(lar),
        "lenders_left": lar["lei"].nunique(),
        "denial_rate": (decided["action_taken"] == config.DENIED_ACTION_CODE).mean(),
    }


def cleaning_funnel(lar_staged: pd.DataFrame) -> pd.DataFrame:
    """Run the row filters in order and count what each one keeps.

    Args:
        lar_staged: The staged LAR table from build_staging.

    Returns:
        One row per step, starting with the staged table itself: rows_left, rows_dropped,
        lenders_left and denial_rate, indexed by the step label.
    """
    funnel_rows = [_funnel_row("Staged table", lar_staged, len(lar_staged))]
    lar = lar_staged
    for step_label, row_filter in ROW_FILTER_STEPS:
        rows_before = len(lar)
        lar = row_filter(lar)
        funnel_rows.append(_funnel_row(step_label, lar, rows_before))
    return pd.DataFrame(funnel_rows).set_index("step")


def _count_new_missing(lar_before: pd.DataFrame, lar_after: pd.DataFrame) -> pd.Series:
    """Count, per column, the values a step turned into missing values.

    Args:
        lar_before: The table before the step.
        lar_after: The table after the step, with the same columns.

    Returns:
        The number of new missing values in each column.
    """
    return lar_after.isna().sum() - lar_before.isna().sum()


def values_made_missing(lar_staged: pd.DataFrame) -> pd.DataFrame:
    """Count the values each blanking step turns into missing values.

    Runs the same steps as build_clean_lar, up to blank_impossible_values.

    Args:
        lar_staged: The staged LAR table from build_staging.

    Returns:
        One row per column that gains any missing value, in the cleaned column order, and one
        column per step: placeholder codes, census gaps and impossible values.
    """
    lar = lar_staged
    for _, row_filter in ROW_FILTER_STEPS:
        lar = row_filter(lar)
    lar = drop_unused_columns(lar)
    replaced = replace_placeholder_codes(lar)
    typed = set_column_types(replaced)
    without_gaps = blank_census_gaps(typed)
    possible = blank_impossible_values(without_gaps)
    counts = pd.DataFrame(
        {
            "placeholder_codes": _count_new_missing(lar, replaced),
            "census_gaps": _count_new_missing(typed, without_gaps),
            "impossible_values": _count_new_missing(without_gaps, possible),
        }
    )
    return counts[counts.sum(axis=1) > 0]


def write_lar(lar: pd.DataFrame, parquet_path: Path) -> Path:
    """Save a LAR table, staged or cleaned, as one Parquet file.

    Args:
        lar: The table from build_staging or build_clean_lar.
        parquet_path: Where to write it, normally config.LAR_STAGED_PATH or
            config.LAR_PROCESSED_PATH.

    Returns:
        parquet_path.
    """
    load.write_parquet(lar, parquet_path)
    size_mb = parquet_path.stat().st_size / 1_000_000
    logger.info("%s: written (%.1f MB)", parquet_path.name, size_mb)
    return parquet_path
