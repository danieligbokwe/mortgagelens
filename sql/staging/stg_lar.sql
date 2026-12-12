-- stg_lar: the raw HMDA loan-level rows with clean column names and numeric types
--
-- Purpose: a view (a saved query that DuckDB reruns whenever stg_lar is read, so it
--   stores no data of its own) over the raw LAR (Loan/Application Register: HMDA's file
--   with one row per mortgage application). Staging is the first layer above the raw
--   data: it makes the columns convenient to query without changing what they say.
-- Grain: one row per application, exactly the rows of raw_lar, with every action_taken
--   code. action_taken is what happened to the application: 1 loan originated, 2 approved
--   but not accepted, 3 denied, 4 withdrawn by the applicant, 5 closed as incomplete,
--   6 loan purchased from another lender, 7-8 preapproval requests (denied / approved but
--   not accepted). Daniel keeps or removes codes 4-8 during EDA (exploratory data
--   analysis; D-016), not here.
-- Sources: raw_lar (view over data/interim/lar_{state}_{year}.parquet, all text).
--
-- Only two changes are made (Decision D-017):
--   1. Hyphens in column names become underscores ("derived_msa-md" -> derived_msa_md,
--      "co-applicant_age" -> co_applicant_age, "aus-1" -> aus_1, ...).
--   2. Columns holding no placeholder codes (NA, Exempt, 1111, 8888, 9999) in the MA
--      2024-2025 data are stored as numbers. A placeholder code ("sentinel") stands in for
--      a missing value: 'NA' (not applicable), 'Exempt' (a small lender legally skipped
--      the field), 1111 (Exempt, in code columns), 8888 / 9999 (not applicable / no
--      co-applicant, in age columns).
-- Identifiers (lei, derived_msa_md, county_code, census_tract) stay text: they are labels,
-- not quantities, and county and tract codes must keep any leading zeros (e.g. 01001).
-- Every other column stays exactly as reported, as text, codes included: Daniel decides
-- how to treat each code, column by column, during EDA (D-017). See
-- docs/PROJECT_BRIEF.md, section 3, Glossary, for the terms above.
--
-- The casts are strict (cast, not try_cast) on purpose: if a new state or year brings a
-- code such as 'NA' into one of the numeric columns, reading stg_lar fails with a
-- conversion error naming the column, instead of the code silently becoming NULL.
-- DuckDB is not covered by the BA 810 materials; this follows the DuckDB docs on CAST
-- (RULES.md 2.3).

create or replace view stg_lar as
select
    cast(activity_year as integer) as activity_year,
    lei,
    "derived_msa-md" as derived_msa_md,
    state_code,
    county_code,
    census_tract,
    conforming_loan_limit,
    derived_loan_product_type,
    derived_dwelling_category,
    derived_ethnicity,
    derived_race,
    derived_sex,
    cast(action_taken as integer) as action_taken,
    cast(purchaser_type as integer) as purchaser_type,
    cast(preapproval as integer) as preapproval,
    cast(loan_type as integer) as loan_type,
    cast(loan_purpose as integer) as loan_purpose,
    cast(lien_status as integer) as lien_status,
    reverse_mortgage,
    "open-end_line_of_credit" as open_end_line_of_credit,
    business_or_commercial_purpose,
    -- DOUBLE, not INTEGER: the file writes amounts as decimals ("675000.0", and in 330 rows
    -- of MA 2024-2025 raw_lar, counted 2026-12-12, scientific notation like "1.0005E7").
    -- An INTEGER cast would silently round any fractional amount (DuckDB turns '1.5' into
    -- 2) instead of keeping it as written; DOUBLE stores every value exactly as reported
    cast(loan_amount as double) as loan_amount,
    loan_to_value_ratio,
    interest_rate,
    rate_spread,
    cast(hoepa_status as integer) as hoepa_status,
    total_loan_costs,
    total_points_and_fees,
    origination_charges,
    discount_points,
    lender_credits,
    loan_term,
    prepayment_penalty_term,
    intro_rate_period,
    negative_amortization,
    interest_only_payment,
    balloon_payment,
    other_nonamortizing_features,
    property_value,
    cast(construction_method as integer) as construction_method,
    cast(occupancy_type as integer) as occupancy_type,
    manufactured_home_secured_property_type,
    manufactured_home_land_property_interest,
    total_units,
    multifamily_affordable_units,
    income,
    debt_to_income_ratio,
    applicant_credit_score_type,
    "co-applicant_credit_score_type" as co_applicant_credit_score_type,
    cast("applicant_ethnicity-1" as integer) as applicant_ethnicity_1,
    cast("applicant_ethnicity-2" as integer) as applicant_ethnicity_2,
    cast("applicant_ethnicity-3" as integer) as applicant_ethnicity_3,
    cast("applicant_ethnicity-4" as integer) as applicant_ethnicity_4,
    cast("applicant_ethnicity-5" as integer) as applicant_ethnicity_5,
    cast("co-applicant_ethnicity-1" as integer) as co_applicant_ethnicity_1,
    cast("co-applicant_ethnicity-2" as integer) as co_applicant_ethnicity_2,
    cast("co-applicant_ethnicity-3" as integer) as co_applicant_ethnicity_3,
    cast("co-applicant_ethnicity-4" as integer) as co_applicant_ethnicity_4,
    cast("co-applicant_ethnicity-5" as integer) as co_applicant_ethnicity_5,
    cast(applicant_ethnicity_observed as integer) as applicant_ethnicity_observed,
    cast("co-applicant_ethnicity_observed" as integer) as co_applicant_ethnicity_observed,
    cast("applicant_race-1" as integer) as applicant_race_1,
    cast("applicant_race-2" as integer) as applicant_race_2,
    cast("applicant_race-3" as integer) as applicant_race_3,
    cast("applicant_race-4" as integer) as applicant_race_4,
    cast("applicant_race-5" as integer) as applicant_race_5,
    cast("co-applicant_race-1" as integer) as co_applicant_race_1,
    cast("co-applicant_race-2" as integer) as co_applicant_race_2,
    cast("co-applicant_race-3" as integer) as co_applicant_race_3,
    cast("co-applicant_race-4" as integer) as co_applicant_race_4,
    cast("co-applicant_race-5" as integer) as co_applicant_race_5,
    cast(applicant_race_observed as integer) as applicant_race_observed,
    cast("co-applicant_race_observed" as integer) as co_applicant_race_observed,
    cast(applicant_sex as integer) as applicant_sex,
    cast("co-applicant_sex" as integer) as co_applicant_sex,
    cast(applicant_sex_observed as integer) as applicant_sex_observed,
    cast("co-applicant_sex_observed" as integer) as co_applicant_sex_observed,
    applicant_age,
    "co-applicant_age" as co_applicant_age,
    applicant_age_above_62,
    "co-applicant_age_above_62" as co_applicant_age_above_62,
    submission_of_application,
    initially_payable_to_institution,
    -- aus_1 stays text while aus_2..aus_5 are integers: aus-1 holds 1111 (Exempt, for small
    -- lenders) in 22,377 rows of MA 2024-2025 raw_lar (counted 2026-12-12), while aus-2..5
    -- hold only real codes or blanks (D-017)
    "aus-1" as aus_1,
    cast("aus-2" as integer) as aus_2,
    cast("aus-3" as integer) as aus_3,
    cast("aus-4" as integer) as aus_4,
    cast("aus-5" as integer) as aus_5,
    -- denial_reason_1 stays text while denial_reason_2..4 are integers: denial_reason-1
    -- holds 1111 (Exempt, for small lenders) in 20,961 rows of MA 2024-2025 raw_lar
    -- (counted 2026-12-12), while 2..4 hold only real codes or blanks (D-017)
    "denial_reason-1" as denial_reason_1,
    cast("denial_reason-2" as integer) as denial_reason_2,
    cast("denial_reason-3" as integer) as denial_reason_3,
    cast("denial_reason-4" as integer) as denial_reason_4,
    cast(tract_population as integer) as tract_population,
    cast(tract_minority_population_percent as double) as tract_minority_population_percent,
    cast(ffiec_msa_md_median_family_income as integer) as ffiec_msa_md_median_family_income,
    cast(tract_to_msa_income_percentage as double) as tract_to_msa_income_percentage,
    -- tract_owner_occupied_units stays text while the other tract counts are integers: it
    -- holds 1111 in 684 rows of MA 2024-2025 raw_lar (counted 2026-12-12). There 1111 is
    -- probably a real count of homes, but any column holding 1111 stays text (D-017)
    tract_owner_occupied_units,
    cast(tract_one_to_four_family_homes as integer) as tract_one_to_four_family_homes,
    cast(tract_median_age_of_housing_units as integer) as tract_median_age_of_housing_units
from raw_lar;
