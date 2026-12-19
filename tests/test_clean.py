"""Tests for mortgagelens.clean: staging, each cleaning step and the whole cleaning run.

Staging makes only two changes: hyphenated column names become snake_case, and columns holding
no HMDA placeholder codes become numbers. The staging tests check exactly that, and that nothing
else changes: codes such as 'Exempt', 'NA', 1111, 8888 and 9999 survive as text, no row is lost
and no column is added.

The cleaning tests check each step on the rows it acts on: the row filters keep exactly the
rows a plain-Python filter keeps, placeholder codes become missing values, types are set
strictly, census gaps and impossible values become missing, and the outcome and lender names
are added without changing the row count. Placeholder codes and action_taken (the
application's outcome) are explained in mortgagelens.clean.

Every test uses tests/fixtures/sample_lar.csv, which holds 509 real MA 2025 rows. 500 were
sampled at random. The other 9 were picked because they hit rare cleaning cases (see
scripts/make_sample_fixture.py). The tests read the file as all text, like the raw Parquet
files, with blank cells missing. 151 of the rows pass every row filter. Expected values come
from the same rows read with Python's csv module, a different method from the pandas code
under test.
"""

import csv
import logging
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from mortgagelens import clean, config, load


@pytest.fixture(scope="module")
def raw_header() -> list[str]:
    """The fixture's original column names, in file order."""
    with config.FIXTURE_PATH.open(newline="", encoding="utf-8") as csv_file:
        return next(csv.reader(csv_file))


@pytest.fixture(scope="module")
def raw_rows() -> list[dict[str, str]]:
    """The fixture's rows as dicts of text, read with the csv module."""
    with config.FIXTURE_PATH.open(newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


@pytest.fixture(scope="module")
def raw_name_of(raw_header: list[str]) -> dict[str, str]:
    """Map each staged column name back to its raw name, e.g. denial_reason_1 -> denial_reason-1."""
    return {snake_case(name): name for name in raw_header}


@pytest.fixture(scope="module")
def population_rows(raw_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """The fixture rows every row filter keeps, picked with plain Python from the text."""
    return [row for row in raw_rows if passes_row_filters(row)]


@pytest.fixture(scope="module")
def lar_population(lar_staged: pd.DataFrame) -> pd.DataFrame:
    """The staged fixture after every row filter."""
    return run_steps(lar_staged, row_filters())


@pytest.fixture(scope="module")
def lar_replaced(lar_population: pd.DataFrame) -> pd.DataFrame:
    """The population with unused columns dropped and placeholder codes made missing."""
    return run_steps(lar_population, [clean.drop_unused_columns, clean.replace_placeholder_codes])


@pytest.fixture(scope="module")
def lar_typed(lar_replaced: pd.DataFrame) -> pd.DataFrame:
    """The population with the cleaned column types set."""
    return clean.set_column_types(lar_replaced)


def staged_values(lar: pd.DataFrame, column: str) -> list:
    """List one staged column's values, with missing cells as None."""
    return [None if pd.isna(value) else value for value in lar[column]]


def snake_case(raw_name: str) -> str:
    """The staging name for a raw column: hyphens become underscores."""
    return raw_name.replace("-", "_")


def is_text(lar: pd.DataFrame, column: str) -> bool:
    """True if a staged column is still text."""
    # pandas 3 names its text type "str" (pandas 2 showed "object")
    return str(lar[column].dtype) == "str"


def passes_row_filters(row: dict[str, str]) -> bool:
    """True if a text row is a decided application for a closed-end, first-lien, consumer loan
    on a 1-4 unit site-built home, the rows cleaning keeps."""
    return (
        # action_taken 1 originated, 2 approved but not accepted, 3 denied
        row["action_taken"] in {"1", "2", "3"}
        # In the yes/no flags 2 is no (1 is yes, 1111 Exempt)
        and row["reverse_mortgage"] == "2"
        and row["business_or_commercial_purpose"] == "2"
        and row["open-end_line_of_credit"] == "2"
        # lien_status 1 is a first lien
        and row["lien_status"] == "1"
        # total_units counts the homes in the building
        and row["total_units"] in {"1", "2", "3", "4"}
        # construction_method 1 is site-built
        and row["construction_method"] == "1"
    )


def row_filters() -> list:
    """The cleaning steps that drop rows, in the order build_clean_lar runs them."""
    return [
        clean.keep_decided_applications,
        clean.drop_reverse_mortgages,
        clean.drop_business_loans,
        clean.drop_open_end_lines_of_credit,
        clean.keep_first_liens,
        clean.keep_one_to_four_unit_homes,
        clean.keep_site_built_homes,
    ]


def run_steps(lar: pd.DataFrame, steps: list) -> pd.DataFrame:
    """Run cleaning steps one after another."""
    for step in steps:
        lar = step(lar)
    return lar


# Staging


def test_staging_renames_hyphens_to_underscores(lar_staged):
    # One example of each kind of hyphenated raw name
    expected_names = [
        "derived_msa_md",
        "open_end_line_of_credit",
        "co_applicant_age",
        "applicant_race_1",
        "aus_1",
        "denial_reason_1",
    ]

    assert [name for name in lar_staged.columns if "-" in name] == []
    assert [name for name in expected_names if name not in lar_staged.columns] == []


def test_staging_adds_or_drops_no_column(lar_staged, raw_header):
    # The public LAR schema has 99 columns (the same count test_ingest.py checks)
    assert len(raw_header) == 99
    assert list(lar_staged.columns) == [snake_case(name) for name in raw_header]


def test_staging_keeps_every_row(lar_staged, raw_rows):
    assert len(lar_staged) == len(raw_rows) == config.FIXTURE_ROWS


def test_staging_stores_code_free_columns_as_numbers(lar_staged):
    assert lar_staged["loan_amount"].dtype == "float64"
    assert lar_staged["action_taken"].dtype == "Int32"
    assert lar_staged["loan_type"].dtype == "Int32"
    assert lar_staged["tract_population"].dtype == "Int32"
    for identifier in ["lei", "derived_msa_md", "county_code", "census_tract"]:
        assert is_text(lar_staged, identifier)


def test_staging_numbers_equal_the_raw_values(lar_staged, raw_header, raw_rows):
    numeric_raw_names = [name for name in raw_header if not is_text(lar_staged, snake_case(name))]

    # config.STAGED_INTEGER_COLUMNS holds 49 whole-number columns and
    # config.STAGED_DECIMAL_COLUMNS 3 decimal ones (counted 2026-12-12)
    assert len(numeric_raw_names) == len(config.STAGED_INTEGER_COLUMNS) + len(
        config.STAGED_DECIMAL_COLUMNS
    )
    assert (len(config.STAGED_INTEGER_COLUMNS), len(config.STAGED_DECIMAL_COLUMNS)) == (49, 3)
    for raw_name in numeric_raw_names:
        # A blank cell is missing (None); every other cell is compared as a number
        expected = Counter(float(row[raw_name]) if row[raw_name] else None for row in raw_rows)
        staged = Counter(staged_values(lar_staged, snake_case(raw_name)))
        assert staged == expected, raw_name


def test_staging_leaves_text_columns_unchanged(lar_staged, raw_header, raw_rows):
    text_raw_names = [name for name in raw_header if is_text(lar_staged, snake_case(name))]

    for raw_name in text_raw_names:
        expected = Counter(row[raw_name] if row[raw_name] else None for row in raw_rows)
        assert Counter(staged_values(lar_staged, snake_case(raw_name))) == expected, raw_name


@pytest.mark.parametrize(
    ("column", "raw_name", "code", "expected_rows"),
    [
        # Counted from the fixture with the csv module on 2026-12-14.
        # 'Exempt' means a small lender legally skipped the field; 'NA' means not applicable;
        # aus-1 is the automated underwriting system, the software that screens an application.
        # 35 fixture rows come from lenders that reported 'Exempt'
        ("loan_to_value_ratio", "loan_to_value_ratio", "Exempt", 35),
        # 145 fixture rows have no loan-to-value ratio to report ('NA')
        ("loan_to_value_ratio", "loan_to_value_ratio", "NA", 145),
        # 57 fixture rows have income 'NA'
        ("income", "income", "NA", 57),
        # 36 fixture rows carry 1111 (Exempt) in the code column aus-1
        ("aus_1", "aus-1", "1111", 36),
        # 53 fixture rows have co-applicant age 8888 (not applicable)
        ("co_applicant_age", "co-applicant_age", "8888", 53),
        # 250 fixture rows have co-applicant age 9999 (no co-applicant)
        ("co_applicant_age", "co-applicant_age", "9999", 250),
    ],
)
def test_staging_keeps_placeholder_codes_as_text(
    lar_staged, raw_rows, column, raw_name, code, expected_rows
):
    raw_count = sum(1 for row in raw_rows if row[raw_name] == code)

    staged_count = (lar_staged[column] == code).sum()

    assert raw_count == expected_rows
    assert staged_count == raw_count


def test_staging_fails_on_text_in_a_numeric_column(lar_raw):
    broken = lar_raw.copy()
    # 'NA' is a placeholder code; it must stop staging instead of silently becoming missing
    broken.loc[0, "loan_type"] = "NA"

    with pytest.raises(ValueError, match="column loan_type"):
        clean.build_staging(broken)


def test_staging_fails_on_empty_text_in_a_numeric_column(lar_raw):
    broken = lar_raw.copy()
    # Empty text (not a missing cell) must stop staging, as 'NA' does
    broken.loc[0, "loan_type"] = ""

    with pytest.raises(ValueError, match="column loan_type"):
        clean.build_staging(broken)


def test_staging_does_not_change_the_raw_table(lar_raw):
    columns_before = list(lar_raw.columns)

    clean.build_staging(lar_raw)

    assert list(lar_raw.columns) == columns_before
    assert is_text(lar_raw, "loan_type")


def test_staged_parquet_keeps_the_column_types(lar_staged, tmp_path: Path):
    parquet_path = clean.write_lar(lar_staged, tmp_path / config.LAR_STAGED_PATH.name)

    reread = pd.read_parquet(parquet_path)

    assert reread.dtypes.astype(str).tolist() == lar_staged.dtypes.astype(str).tolist()
    assert len(reread) == config.FIXTURE_ROWS


# Cleaning: rows kept


def test_keep_decided_applications_keeps_codes_1_to_3(lar_staged, raw_rows):
    decided = clean.keep_decided_applications(lar_staged)

    # 1 originated, 2 approved but not accepted, 3 denied
    expected_rows = sum(1 for row in raw_rows if row["action_taken"] in {"1", "2", "3"})
    # 340 of the fixture's rows have a decision (counted with the csv module on 2026-12-14)
    assert len(decided) == expected_rows == 340
    assert set(decided["action_taken"]) == {1, 2, 3}


@pytest.mark.parametrize(
    ("row_filter", "raw_name", "kept_raw_values"),
    [
        # In the yes/no flags 2 is no; 1 (yes) and 1111 (Exempt) are dropped
        (clean.drop_reverse_mortgages, "reverse_mortgage", {"2"}),
        (clean.drop_business_loans, "business_or_commercial_purpose", {"2"}),
        (clean.drop_open_end_lines_of_credit, "open-end_line_of_credit", {"2"}),
        # lien_status 1 is a first lien; 2, a subordinate lien, is dropped
        (clean.keep_first_liens, "lien_status", {"1"}),
        # total_units 1 to 4; bands such as 5-24 are dropped
        (clean.keep_one_to_four_unit_homes, "total_units", {"1", "2", "3", "4"}),
        # construction_method 1 is site-built; 2, manufactured, is dropped
        (clean.keep_site_built_homes, "construction_method", {"1"}),
    ],
)
def test_each_population_filter_keeps_only_its_values(
    lar_staged, raw_rows, row_filter, raw_name, kept_raw_values
):
    kept = row_filter(lar_staged)

    expected_rows = sum(1 for row in raw_rows if row[raw_name] in kept_raw_values)
    assert len(kept) == expected_rows
    # Each filter drops some fixture rows, so the test exercises it
    assert len(kept) < len(lar_staged)
    assert set(kept[snake_case(raw_name)].astype(str)) == kept_raw_values


def test_row_filters_keep_exactly_the_population(lar_population, raw_rows, population_rows):
    expected_positions = [index for index, row in enumerate(raw_rows) if passes_row_filters(row)]

    # 151 fixture rows pass every filter (counted with the csv module on 2026-12-14)
    assert len(population_rows) == 151
    assert lar_population.index.tolist() == expected_positions


# Cleaning: columns kept


def test_drop_unused_columns_keeps_exactly_the_kept_columns(lar_population):
    lar_kept = clean.drop_unused_columns(lar_population)

    assert lar_kept.columns.tolist() == list(config.CLEANED_KEPT_COLUMNS)
    # The kept and dropped lists split the 99 staged columns between them: 45 kept, 54 dropped
    assert (len(config.CLEANED_KEPT_COLUMNS), len(config.CLEANED_DROPPED_COLUMNS)) == (45, 54)
    assert sorted(config.CLEANED_KEPT_COLUMNS + config.CLEANED_DROPPED_COLUMNS) == sorted(
        lar_population.columns
    )


def test_drop_unused_columns_fails_on_an_unexpected_column(lar_population):
    # A copy of lei under a new name stands in for a column a future year might add
    widened = lar_population.assign(new_column=lar_population["lei"])

    with pytest.raises(ValueError, match=r"unexpected \['new_column'\]"):
        clean.drop_unused_columns(widened)


def test_cleaned_table_has_no_post_decision_columns(lar_clean):
    # Fields set during the lender's review or after its decision. denial_reason_1..4 and
    # action_taken stay for exploring outcomes; they are never model features.
    post_decision_columns = [
        "purchaser_type",
        "interest_rate",
        "rate_spread",
        "hoepa_status",
        "total_loan_costs",
        "total_points_and_fees",
        "origination_charges",
        "discount_points",
        "lender_credits",
        "prepayment_penalty_term",
        "intro_rate_period",
    ]

    assert [column for column in post_decision_columns if column in lar_clean.columns] == []
    assert [column for column in lar_clean.columns if column.startswith("aus_")] == []


# Cleaning: placeholder codes and types


@pytest.mark.parametrize(
    ("column", "expected_missing"),
    [
        # Counted in the fixture's 151 population rows with the csv module on 2026-12-14.
        # 4 rows report the loan-to-value ratio as 'NA' or 'Exempt'
        ("loan_to_value_ratio", 4),
        # 5 rows report the property value as 'NA' or 'Exempt' (the Exempt property value
        # edge case)
        ("property_value", 5),
        # 4 rows report income as 'NA'
        ("income", 4),
        # 2 rows report the loan term as 'NA'
        ("loan_term", 2),
        # 4 rows report the debt-to-income ratio as 'NA'
        ("debt_to_income_ratio", 4),
        # 1 row (the Exempt property value edge case) has 1111 in the code columns below
        ("applicant_credit_score_type", 1),
        ("denial_reason_1", 1),
        # 1 row has applicant age 8888 (not applicable)
        ("applicant_age", 1),
        # 74 rows have co-applicant age 8888 (1 row) or 9999 (73 rows, no co-applicant)
        ("co_applicant_age", 74),
        # The same 74 rows have 'NA' in co-applicant age above 62
        ("co_applicant_age_above_62", 74),
    ],
)
def test_placeholder_codes_become_missing(lar_replaced, column, expected_missing):
    assert lar_replaced[column].isna().sum() == expected_missing


def test_no_code_column_holds_1111_after_the_replacement(lar_population, lar_replaced):
    cells_before = sum(
        (lar_population[column] == "1111").sum() for column in config.EXEMPT_CODE_COLUMNS
    )

    # Before the replacement, the Exempt property value edge case holds 1111 in 3 code cells:
    # both credit score types and the first denial reason
    assert cells_before == 3
    for column in config.EXEMPT_CODE_COLUMNS:
        assert not (lar_replaced[column] == "1111").any(), column


def test_1111_stays_in_amount_and_count_columns(lar_replaced):
    # 1 edge-case row reports an income of 1111, that is $1,111,000, and 1 sampled row lies in
    # a tract with 1,111 owner-occupied homes; neither 1111 is the Exempt code
    assert (lar_replaced["income"] == "1111").sum() == 1
    assert (lar_replaced["tract_owner_occupied_units"] == "1111").sum() == 1


def test_set_column_types_gives_numbers_and_ordered_bands(lar_typed):
    # HMDA reports DTI in bands below 36% and above 49%, and 36 to 49 as single percentages
    dti_bands = ["<20%", "20%-<30%", "30%-<36%", *[str(percent) for percent in range(36, 50)]]
    dti_bands += ["50%-60%", ">60%"]
    age_bands = ["<25", "25-34", "35-44", "45-54", "55-64", "65-74", ">74"]

    for column in config.CLEANED_DECIMAL_COLUMNS:
        assert lar_typed[column].dtype == "float64", column
    for column in config.CLEANED_INTEGER_COLUMNS:
        assert lar_typed[column].dtype == "Int32", column
    assert lar_typed["debt_to_income_ratio"].cat.categories.tolist() == dti_bands
    assert lar_typed["debt_to_income_ratio"].cat.ordered
    for column in ["applicant_age", "co_applicant_age"]:
        assert lar_typed[column].cat.categories.tolist() == age_bands
        assert lar_typed[column].cat.ordered
    for identifier in ["lei", "derived_msa_md", "county_code", "census_tract"]:
        assert is_text(lar_typed, identifier)


def test_set_column_types_keeps_every_reported_number(lar_typed, population_rows, raw_name_of):
    numeric_columns = [*config.CLEANED_DECIMAL_COLUMNS, *config.CLEANED_INTEGER_COLUMNS]

    for column in numeric_columns:
        raw_texts = [row[raw_name_of[column]] for row in population_rows]
        for value, raw_text in zip(lar_typed[column], raw_texts, strict=True):
            # Missing values come from placeholder codes, checked in the tests above
            if not pd.isna(value):
                assert value == float(raw_text), column


def test_set_column_types_fails_on_a_value_outside_the_bands(lar_replaced):
    broken = lar_replaced.copy()
    # HMDA reports 30-35% as the band "30%-<36%", so a lone "35" is not an allowed value
    broken.iloc[0, broken.columns.get_loc("debt_to_income_ratio")] = "35"

    with pytest.raises(ValueError, match="column debt_to_income_ratio"):
        clean.set_column_types(broken)


# Cleaning: census gaps and impossible values


def test_rows_without_a_tract_lose_every_tract_field(lar_typed, population_rows):
    lar_blanked = clean.blank_census_gaps(lar_typed)
    no_tract = [row["census_tract"] == "NA" for row in population_rows]
    with_tract = [not missing for missing in no_tract]
    tract_fields = [column for column in lar_blanked.columns if column.startswith("tract_")]
    tract_columns = ["census_tract", *tract_fields]

    # 2 edge-case rows have no census tract: one in a known county, one with no county either
    assert sum(no_tract) == 2
    assert lar_blanked.loc[no_tract, tract_columns].isna().all().all()
    assert lar_blanked.loc[with_tract, "census_tract"].notna().all()


def test_county_code_na_becomes_missing(lar_typed, population_rows):
    lar_blanked = clean.blank_census_gaps(lar_typed)
    no_county = [row["county_code"] == "NA" for row in population_rows]

    # 1 edge-case row has no county
    assert sum(no_county) == 1
    assert lar_blanked["county_code"].isna().tolist() == no_county


@pytest.mark.parametrize(
    ("column", "expected_zeros"),
    [
        # Counted in the fixture's 151 population rows with the csv module on 2026-12-14.
        # 30 rows read 0 for the tract's median home age, the 2 rows with no tract included
        ("tract_median_age_of_housing_units", 30),
        # 3 rows read 0 for the tract's income as a percent of its metro's
        ("tract_to_msa_income_percentage", 3),
        # 1 row reads 0 for the metro's median family income: one of the 2 rows outside any
        # metro area, the one with no tract
        ("ffiec_msa_md_median_family_income", 1),
    ],
)
def test_zeros_that_mark_gaps_become_missing(lar_typed, column, expected_zeros):
    lar_blanked = clean.blank_census_gaps(lar_typed)

    assert (lar_typed[column] == 0).sum() == expected_zeros
    assert lar_blanked[column].isna().sum() == expected_zeros
    assert (lar_blanked[column] == 0).sum() == 0


def test_rows_outside_any_metro_keep_their_metro_code(lar_typed):
    lar_blanked = clean.blank_census_gaps(lar_typed)

    # 99999 marks a row outside any metro area; 2 population rows carry it
    assert (lar_blanked["derived_msa_md"] == "99999").sum() == 2


def test_metros_before_2024_take_their_county_code_today(lar_staged):
    # The fixture rows are from 2025, so copies are relabeled as 2023 with the 2023 code,
    # Springfield (44140), in the two counties whose metro changed for 2024. The staged table is
    # used because the fixture's one Franklin County row is a withdrawn application, which the
    # row filters drop; the step needs only the year, county and metro columns
    as_2023 = lar_staged.assign(activity_year=2023)
    changed_counties = as_2023["county_code"].isin(config.CURRENT_MSA_MD_BY_COUNTY)
    as_2023.loc[changed_counties, "derived_msa_md"] = "44140"

    recoded = clean.recode_metros_to_current_boundaries(as_2023)

    hampshire = as_2023["county_code"] == "25015"
    franklin = as_2023["county_code"] == "25011"
    # 8 fixture rows are in Hampshire County and 1 in Franklin County
    assert (hampshire.sum(), franklin.sum()) == (8, 1)
    assert (recoded.loc[hampshire, "derived_msa_md"] == "11200").all()
    assert (recoded.loc[franklin, "derived_msa_md"] == "99999").all()
    pd.testing.assert_series_equal(
        recoded.loc[~changed_counties, "derived_msa_md"],
        as_2023.loc[~changed_counties, "derived_msa_md"],
    )


def test_metros_from_2024_on_are_left_as_reported(lar_typed):
    recoded = clean.recode_metros_to_current_boundaries(lar_typed)

    pd.testing.assert_series_equal(recoded["derived_msa_md"], lar_typed["derived_msa_md"])


def test_impossible_incomes_and_ratios_become_missing(lar_typed):
    lar_blanked = clean.blank_impossible_values(lar_typed)
    # income is in thousands of dollars; $0 or less can't be true
    impossible_income = lar_typed["income"] <= 0
    # A loan-to-value ratio above 1,000% can't be true
    impossible_ratio = lar_typed["loan_to_value_ratio"] > 1000

    # 2 population rows have income at or below $0 (one 0, one -245 edge-case row) and 1 has a
    # loan-to-value ratio of 1,944% (counted with the csv module on 2026-12-14)
    assert (impossible_income.sum(), impossible_ratio.sum()) == (2, 1)
    assert lar_blanked.loc[impossible_income, "income"].isna().all()
    assert lar_blanked.loc[impossible_ratio, "loan_to_value_ratio"].isna().all()
    pd.testing.assert_series_equal(
        lar_blanked.loc[~impossible_income, "income"], lar_typed.loc[~impossible_income, "income"]
    )
    pd.testing.assert_series_equal(
        lar_blanked.loc[~impossible_ratio, "loan_to_value_ratio"],
        lar_typed.loc[~impossible_ratio, "loan_to_value_ratio"],
    )


# Cleaning: outcome and lender names


def test_denied_is_1_for_denials_and_0_for_approvals(lar_clean, population_rows):
    # action_taken 3 is a denial
    expected = [1 if row["action_taken"] == "3" else 0 for row in population_rows]

    assert lar_clean["denied"].tolist() == expected
    # 23 of the 151 population rows are denials (counted with the csv module on 2026-12-14)
    assert sum(expected) == 23


def test_add_denied_target_refuses_undecided_applications(lar_staged):
    # The staged fixture still holds codes 4-8, which have no decision
    with pytest.raises(ValueError, match="keep_decided_applications"):
        clean.add_denied_target(lar_staged)


def test_lender_names_come_from_the_filers_list(lar_clean):
    rocket = lar_clean["lei"] == "549300FGXN1K3HLB1R50"
    united_wholesale = lar_clean["lei"] == "549300HW662MN1WU8550"

    # 15 population rows come from Rocket Mortgage and 9 from United Wholesale Mortgage
    # (counted with the csv module on 2026-12-14)
    assert (rocket.sum(), united_wholesale.sum()) == (15, 9)
    assert set(lar_clean.loc[rocket, "lender_name"]) == {"Rocket Mortgage, LLC"}
    assert set(lar_clean.loc[united_wholesale, "lender_name"]) == {"United Wholesale Mortgage"}
    # Lenders missing from the two-lender excerpt get a missing name
    assert lar_clean.loc[~(rocket | united_wholesale), "lender_name"].isna().all()


def test_add_lender_names_warns_about_lenders_missing_from_the_list(
    lar_typed, filers_2025_excerpt, caplog
):
    with caplog.at_level(logging.WARNING, logger=clean.logger.name):
        clean.add_lender_names(lar_typed, filers_2025_excerpt)

    # The 151 population rows less the 15 Rocket Mortgage and 9 United Wholesale Mortgage
    # rows: 127 rows whose lender is not in the two-lender excerpt
    assert "127 rows have a lender missing from the filers list" in caplog.text


def test_add_lender_names_fails_when_a_lender_is_listed_twice(lar_typed, filers_2025_excerpt):
    # Rocket Mortgage's record repeated, as a broken filers list would repeat it
    doubled = pd.concat([filers_2025_excerpt, filers_2025_excerpt.iloc[[0]]])

    with pytest.raises(ValueError, match="changed the row count"):
        clean.add_lender_names(lar_typed, doubled)


# The whole cleaning run


def test_build_clean_lar_gives_the_population_with_every_column(lar_clean, population_rows):
    expected_columns = [*config.CLEANED_KEPT_COLUMNS, "denied", "lender_name"]

    assert lar_clean.columns.tolist() == expected_columns
    assert len(lar_clean) == len(population_rows)
    assert lar_clean.index.tolist() == list(range(len(population_rows)))


def test_no_cleaning_step_changes_its_input(lar_staged, filers_2025_excerpt):
    one_table_steps = [
        *row_filters(),
        clean.drop_unused_columns,
        clean.replace_placeholder_codes,
        clean.set_column_types,
        clean.blank_census_gaps,
        clean.recode_metros_to_current_boundaries,
        clean.blank_impossible_values,
        clean.add_denied_target,
    ]
    table = lar_staged

    for step in one_table_steps:
        before = table.copy()
        result = step(table)
        pd.testing.assert_frame_equal(table, before)
        table = result
    before = table.copy()
    clean.add_lender_names(table, filers_2025_excerpt)
    pd.testing.assert_frame_equal(table, before)


def test_cleaned_parquet_keeps_the_column_types(lar_clean, tmp_path: Path):
    parquet_path = clean.write_lar(lar_clean, tmp_path / config.LAR_PROCESSED_PATH.name)

    reread = pd.read_parquet(parquet_path)

    assert reread.dtypes.astype(str).tolist() == lar_clean.dtypes.astype(str).tolist()
    assert reread["debt_to_income_ratio"].cat.ordered
    assert len(reread) == len(lar_clean)


# Reporting what cleaning changes


def test_row_filter_steps_run_in_the_build_order():
    assert [row_filter for _, row_filter in clean.ROW_FILTER_STEPS] == row_filters()


def test_cleaning_funnel_counts_the_rows_each_filter_drops(lar_staged, raw_rows):
    funnel = clean.cleaning_funnel(lar_staged)
    decided_rows = [row for row in raw_rows if row["action_taken"] in {"1", "2", "3"}]

    assert funnel.index.tolist() == [
        "Staged table",
        *[label for label, _ in clean.ROW_FILTER_STEPS],
    ]
    assert funnel.loc["Staged table", "rows_left"] == len(raw_rows)
    assert funnel.loc["Staged table", "rows_dropped"] == 0
    assert funnel.loc["Keep decided applications", "rows_left"] == len(decided_rows)
    rows_lost = -funnel["rows_left"].diff().iloc[1:]
    assert funnel["rows_dropped"].iloc[1:].tolist() == rows_lost.astype(int).tolist()


def test_cleaning_funnel_ends_at_the_cleaned_table(lar_staged, lar_clean, population_rows):
    funnel = clean.cleaning_funnel(lar_staged)
    last_step = funnel.iloc[-1]

    # The column steps keep every row, so the last filter leaves the cleaned row count
    assert last_step["rows_left"] == len(lar_clean) == len(population_rows)
    assert last_step["lenders_left"] == lar_clean["lei"].nunique()
    assert last_step["denial_rate"] == pytest.approx(lar_clean["denied"].mean())


def test_cleaning_funnel_rate_counts_only_decided_applications(lar_staged, raw_rows):
    funnel = clean.cleaning_funnel(lar_staged)
    actions = Counter(row["action_taken"] for row in raw_rows)
    expected_rate = actions["3"] / (actions["1"] + actions["2"] + actions["3"])

    # The staged table still holds codes 4 to 8, which must not count as approvals
    assert funnel.loc["Staged table", "denial_rate"] == pytest.approx(expected_rate)


def test_values_made_missing_adds_up_to_the_cleaned_table(lar_staged, lar_population, lar_clean):
    columns_before = clean.drop_unused_columns(lar_population)
    kept_columns = list(config.CLEANED_KEPT_COLUMNS)
    gained = lar_clean[kept_columns].isna().sum() - columns_before.isna().sum()

    table = clean.values_made_missing(lar_staged)

    assert table.sum(axis=1).to_dict() == gained[gained > 0].to_dict()


def test_values_made_missing_counts_each_step_separately(lar_staged, population_rows):
    table = clean.values_made_missing(lar_staged).reindex(
        ["income", "census_tract", "loan_to_value_ratio"], fill_value=0
    )
    income_codes = sum(row["income"] in {"NA", "Exempt"} for row in population_rows)
    no_tract = sum(row["census_tract"] == "NA" for row in population_rows)

    assert table.loc["income", "placeholder_codes"] == income_codes
    assert table.loc["census_tract", "census_gaps"] == no_tract
    assert table.loc["census_tract", "placeholder_codes"] == 0
    assert table.loc["loan_to_value_ratio", "census_gaps"] == 0


# Step by step against build_clean_lar and the saved table


def test_steps_one_by_one_equal_build_clean_lar(lar_staged, filers_2025_excerpt, lar_clean):
    one_table_steps = [
        *row_filters(),
        clean.drop_unused_columns,
        clean.replace_placeholder_codes,
        clean.set_column_types,
        clean.blank_census_gaps,
        clean.recode_metros_to_current_boundaries,
        clean.blank_impossible_values,
        clean.add_denied_target,
    ]

    step_by_step = run_steps(lar_staged, one_table_steps)
    step_by_step = clean.add_lender_names(step_by_step, filers_2025_excerpt)

    pd.testing.assert_frame_equal(step_by_step.reset_index(drop=True), lar_clean)


def local_tables_exist() -> bool:
    """True if the staged table, the saved cleaned table and a lender list are on this machine."""
    filers_pattern = load.filers_parquet_path(config.INTERIM_DIR, "*").name
    return (
        config.LAR_STAGED_PATH.exists()
        and config.LAR_PROCESSED_PATH.exists()
        and any(config.INTERIM_DIR.glob(filers_pattern))
    )


# The data files are not in git, so this check runs only where `mortgagelens data` has run
@pytest.mark.skipif(not local_tables_exist(), reason="the local data tables are not built")
def test_build_clean_lar_matches_the_saved_table():
    lar_staged = pd.read_parquet(config.LAR_STAGED_PATH)
    filers = load.read_interim_filers(config.INTERIM_DIR)

    lar = clean.build_clean_lar(lar_staged, filers)

    pd.testing.assert_frame_equal(lar, pd.read_parquet(config.LAR_PROCESSED_PATH))
