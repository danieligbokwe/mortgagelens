# Data dictionary

This file describes the HMDA (Home Mortgage Disclosure Act) loan-level table for Massachusetts, 2023 to 2025. The staged table (`data/interim/lar_staged.parquet`) has 99 columns and the cleaned table (`data/processed/lar.parquet`) has 47. Codes and units follow the [HMDA public LAR data field definitions](https://ffiec.cfpb.gov/documentation/publications/loan-level-datasets/lar-data-fields/).

Each row is one mortgage application, or a loan bought from another lender, reported under HMDA. Column names are the official ones with hyphens turned into underscores (`derived_msa-md` is `derived_msa_md`).

## Placeholder codes

In the staged table, most missing answers are written as a code instead of being left blank:

- `NA`: not applicable, such as an interest rate on a loan that was never made.
- `Exempt`: a small lender is allowed to skip the field.
- `1111`: Exempt, but only in code columns (columns whose numbers stand for categories, such as `reverse_mortgage`, where 1 means yes and 2 no). In amount and count columns 1111 is a real value: an `income` of 1111 is \$1,111,000, and a `tract_owner_occupied_units` of 1111 is a count of homes.
- `8888` and `9999`: not applicable and no co-applicant, but only in the age columns. Elsewhere, such as in `origination_charges`, 9999 is a real amount.

In the cleaned table these codes become missing values (`NaN`). A missing value there means the lender reported a code, the field did not apply, the Census data had a gap, or the value was impossible, such as an income of \$0 or less or a loan-to-value ratio above 1,000%.

## Code labels

The codes the analysis uses most are written out in words in `src/mortgagelens/config.py`: `LOAN_TYPE_LABELS`, `LOAN_PURPOSE_LABELS`, `OCCUPANCY_TYPE_LABELS`, `SUBMISSION_OF_APPLICATION_LABELS`, `PREAPPROVAL_LABELS`, `INITIALLY_PAYABLE_TO_INSTITUTION_LABELS`, `CREDIT_SCORE_TYPE_LABELS`, `DENIAL_REASON_LABELS` and `MSA_MD_NAMES` (metro area names). The tables below give the codes for every column.

## Staged table: 99 columns

The last column says whether the column is kept in the cleaned table.

### Year, lender and location

| Column | Description | Cleaned |
| :--- | :--- | :--- |
| `activity_year` | Year the application was acted on (2023, 2024 or 2025) | Yes |
| `lei` | Legal Entity Identifier: the 20-character ID of the lender | Yes |
| `derived_msa_md` | Metro area code (a metropolitan statistical area, or a division of a large one), e.g. 14454 Boston; `99999` means outside any metro area; 2023 rows in Hampshire and Franklin counties are recoded to their 2024 codes (11200 Amherst Town-Northampton, 99999) | Yes |
| `state_code` | Two-letter state code; always `MA` here | Yes |
| `county_code` | 5-digit county code (2 digits for the state, 3 for the county), e.g. 25025 Suffolk County | Yes |
| `census_tract` | 11-digit census tract code; a tract is a neighborhood of about 4,000 people | Yes |

### Derived columns

The CFPB, the Consumer Financial Protection Bureau, builds these columns from other fields. It publishes HMDA data together with the FFIEC, a council of federal bank regulators.

| Column | Description | Cleaned |
| :--- | :--- | :--- |
| `conforming_loan_limit` | Whether the loan is at or below the size limit for loans that Fannie Mae and Freddie Mac (the two government-sponsored companies that buy a large share of US mortgages) can buy: `C` conforming, `NC` nonconforming, `U` undetermined, `NA` not applicable | Yes |
| `derived_loan_product_type` | Loan type and lien together, e.g. `Conventional:First Lien`, `FHA:First Lien` | No |
| `derived_dwelling_category` | Single family (1 to 4 units) or multifamily (5+), site-built or manufactured | No |
| `derived_ethnicity` | One ethnicity label for the application: `Hispanic or Latino`, `Not Hispanic or Latino`, `Joint` (applicant and co-applicant differ), `Ethnicity Not Available`, `Free Form Text Only` | Yes |
| `derived_race` | One race label for the application, e.g. `White`, `Black or African American`, `Asian`, `Joint`, `2 or more minority races`, `Race Not Available` | Yes |
| `derived_sex` | One sex label for the application: `Male`, `Female`, `Joint`, `Sex Not Available` | Yes |

### Outcome of the application

| Column | Description | Cleaned |
| :--- | :--- | :--- |
| `action_taken` | What happened to the application: 1 loan originated, 2 approved but not accepted, 3 denied, 4 withdrawn by the applicant, 5 closed as incomplete, 6 loan purchased from another lender, 7 preapproval denied, 8 preapproval approved but not accepted | Yes |
| `purchaser_type` | Who bought the loan after it was made: 0 not applicable, 1 Fannie Mae, 2 Ginnie Mae, 3 Freddie Mac, 4 Farmer Mac, 5 private securitizer, 6 bank or savings association, 71 credit union, mortgage or finance company, 72 life insurance company, 8 affiliate, 9 other | No |
| `denial_reason_1` | First reason the lender gave for a denial: 1 debt-to-income ratio, 2 employment history, 3 credit history, 4 collateral, 5 not enough cash for the down payment or closing costs, 6 unverifiable information, 7 application incomplete, 8 mortgage insurance denied, 9 other, 10 not applicable | Yes |
| `denial_reason_2` to `denial_reason_4` | Second to fourth denial reasons, same codes; empty when there are fewer reasons | Yes |

### Loan details

| Column | Description | Cleaned |
| :--- | :--- | :--- |
| `preapproval` | Whether the applicant asked for a preapproval first: 1 yes, 2 no | Yes |
| `loan_type` | Loan program: 1 conventional (no government backing), 2 FHA (insured by the Federal Housing Administration), 3 VA (guaranteed by the Department of Veterans Affairs), 4 USDA (guaranteed by the Department of Agriculture) | Yes |
| `loan_purpose` | Purpose of the loan: 1 home purchase, 2 home improvement, 31 refinance, 32 cash-out refinance, 4 other, 5 not applicable | Yes |
| `lien_status` | Lien position: 1 first lien (the main mortgage on the home), 2 subordinate lien (a second loan behind it) | No |
| `reverse_mortgage` | Reverse mortgage, where an older owner borrows against the home and repays when it is sold: 1 yes, 2 no, 1111 exempt | No |
| `open_end_line_of_credit` | Home equity line of credit or similar: 1 yes, 2 no, 1111 exempt | No |
| `business_or_commercial_purpose` | Loan mainly for a business: 1 yes, 2 no, 1111 exempt | No |
| `loan_amount` | Loan amount in dollars, rounded to the middle of a \$10,000 range (675000 means \$670,000 to \$680,000) | Yes |
| `loan_to_value_ratio` | Combined loan-to-value ratio (CLTV): all loans on the property divided by its value, in percent | Yes |
| `loan_term` | Length of the loan in months (360 = 30 years) | Yes |
| `negative_amortization` | Loan balance can grow over time: 1 yes, 2 no, 1111 exempt | Yes |
| `interest_only_payment` | Some payments cover only interest: 1 yes, 2 no, 1111 exempt | Yes |
| `balloon_payment` | A large lump-sum payment is due at the end: 1 yes, 2 no, 1111 exempt | Yes |
| `other_nonamortizing_features` | Any other feature that keeps the balance from going down: 1 yes, 2 no, 1111 exempt | Yes |

### Loan pricing (set after approval)

| Column | Description | Cleaned |
| :--- | :--- | :--- |
| `interest_rate` | Interest rate on the loan, in percent | No |
| `rate_spread` | Loan's rate minus a benchmark rate for similar loans, in percentage points | No |
| `hoepa_status` | High-cost loan under HOEPA, the Home Ownership and Equity Protection Act: 1 yes, 2 no, 3 not applicable | No |
| `total_loan_costs` | Total closing costs in dollars | No |
| `total_points_and_fees` | Total points and fees in dollars; filled in on only 808 of the 462,221 rows | No |
| `origination_charges` | Fees the lender charged to make the loan, in dollars | No |
| `discount_points` | Money paid upfront to buy a lower interest rate, in dollars | No |
| `lender_credits` | Money the lender gave back to cover closing costs, in dollars | No |
| `prepayment_penalty_term` | Months during which paying off the loan early carries a penalty | No |
| `intro_rate_period` | Months before an adjustable rate first changes | No |

### Property

| Column | Description | Cleaned |
| :--- | :--- | :--- |
| `property_value` | Value of the property in dollars, rounded to the middle of a \$10,000 range | Yes |
| `construction_method` | How the home was built: 1 site-built, 2 manufactured home | No |
| `occupancy_type` | How the applicant will use the property: 1 main home, 2 second home, 3 investment property | Yes |
| `manufactured_home_secured_property_type` | For manufactured homes, what secures the loan: 1 home and land, 2 home only, 3 not applicable, 1111 exempt | No |
| `manufactured_home_land_property_interest` | For manufactured homes, the applicant's right to the land: 1 owns it, 2 owns it indirectly, 3 paid lease, 4 unpaid lease, 5 not applicable, 1111 exempt | No |
| `total_units` | Number of homes in the building: 1 to 4, then ranges `5-24`, `25-49`, `50-99`, `100-149`, `>149` | Yes |
| `multifamily_affordable_units` | For buildings with 5 or more units, percent of units reserved for lower-income tenants | No |

### Income, debt and credit

| Column | Description | Cleaned |
| :--- | :--- | :--- |
| `income` | Gross yearly income in thousands of dollars (147 means \$147,000) | Yes |
| `debt_to_income_ratio` | Debt-to-income ratio (DTI), monthly debt payments as a percent of monthly income, reported in bands `<20%`, `20%-<30%`, `30%-<36%`, single values 36 to 49, `50%-60%`, `>60%` | Yes |
| `applicant_credit_score_type` | Credit scoring model the lender used, e.g. 1 Equifax Beacon 5.0, 2 Experian Fair Isaac, 3 FICO Risk Score Classic 04; 9 not applicable, 1111 exempt. The score itself is not in the data. | Yes |
| `co_applicant_credit_score_type` | Same for the co-applicant; 10 means no co-applicant | Yes |

### Ethnicity, race, sex and age

An applicant can report up to five ethnicities and five races, so each has five columns, `_1` to `_5`. The co-applicant columns (`co_applicant_...`) follow the same pattern. The cleaned table keeps only the derived one-label summaries above and the age columns.

| Column | Description | Cleaned |
| :--- | :--- | :--- |
| `applicant_ethnicity_1` to `_5` | Applicant's ethnicity: 1 Hispanic or Latino (11 Mexican, 12 Puerto Rican, 13 Cuban, 14 other Hispanic or Latino), 2 not Hispanic or Latino, 3 not provided, 4 not applicable | No |
| `co_applicant_ethnicity_1` to `_5` | Same codes for the co-applicant; 5 means no co-applicant | No |
| `applicant_ethnicity_observed` | Whether the lender recorded ethnicity from sight or surname: 1 yes, 2 no, 3 not applicable | No |
| `co_applicant_ethnicity_observed` | Same for the co-applicant; 4 means no co-applicant | No |
| `applicant_race_1` to `_5` | Applicant's race: 1 American Indian or Alaska Native, 2 Asian (21 to 27 for subgroups such as Chinese or Korean), 3 Black or African American, 4 Native Hawaiian or Other Pacific Islander (41 to 44 for subgroups), 5 White, 6 not provided, 7 not applicable | No |
| `co_applicant_race_1` to `_5` | Same codes for the co-applicant; 8 means no co-applicant | No |
| `applicant_race_observed` | Whether the lender recorded race from sight or surname; same codes as `applicant_ethnicity_observed` | No |
| `co_applicant_race_observed` | Same codes as `co_applicant_ethnicity_observed` | No |
| `applicant_sex` | Applicant's sex: 1 male, 2 female, 3 not provided, 4 not applicable, 6 applicant selected both male and female | No |
| `co_applicant_sex` | Same codes; 5 means no co-applicant | No |
| `applicant_sex_observed` | Whether the lender recorded sex from sight or surname; same codes as `applicant_ethnicity_observed` | No |
| `co_applicant_sex_observed` | Same codes as `co_applicant_ethnicity_observed` | No |
| `applicant_age` | Age range: `<25`, `25-34`, `35-44`, `45-54`, `55-64`, `65-74`, `>74`; `8888` not applicable | Yes |
| `co_applicant_age` | Same ranges; `9999` means no co-applicant | Yes |
| `applicant_age_above_62` | Whether the applicant is 62 or older: `Yes`, `No`, `NA` | Yes |
| `co_applicant_age_above_62` | Same for the co-applicant | Yes |

### Application channel and underwriting

| Column | Description | Cleaned |
| :--- | :--- | :--- |
| `submission_of_application` | Whether the application went straight to the lender: 1 yes, 2 no (e.g. through a broker), 3 not applicable, 1111 exempt | Yes |
| `initially_payable_to_institution` | Whether the loan is payable to this lender at closing (rather than to a broker or another lender): 1 yes, 2 no, 3 not applicable, 1111 exempt | Yes |
| `aus_1` to `aus_5` | Automated underwriting system the lender used, software that recommends approve or refer: 1 Fannie Mae Desktop Underwriter, 2 Freddie Mac Loan Product Advisor, 3 FHA TOTAL Scorecard, 4 USDA GUS, 5 other, 6 not applicable, 7 lender's own system, 1111 exempt | No |

### Census tract

| Column | Description | Cleaned |
| :--- | :--- | :--- |
| `tract_population` | Number of people living in the tract | Yes |
| `tract_minority_population_percent` | Percent of the tract's population that belongs to a racial or ethnic minority | Yes |
| `ffiec_msa_md_median_family_income` | Median family income of the metro area, in dollars, as estimated by the FFIEC | Yes |
| `tract_to_msa_income_percentage` | Tract's median family income as a percent of the metro's (above 100 means higher than the metro) | Yes |
| `tract_owner_occupied_units` | Number of owner-occupied homes in the tract | Yes |
| `tract_one_to_four_family_homes` | Number of homes in the tract built for 1 to 4 families | Yes |
| `tract_median_age_of_housing_units` | Median age of the tract's homes, in years | Yes |

## Cleaned table: 47 columns

The cleaned table holds applications with a lender decision (`action_taken` 1, 2 or 3) for standard home mortgages, meaning closed-end, first-lien consumer loans on site-built homes with 1 to 4 units. It keeps the 45 columns marked Yes above, in their staged order, and adds two:

| Column | Description |
| :--- | :--- |
| `denied` | The outcome to model: 1 if the application was denied (`action_taken` 3), 0 if it was approved (1 or 2) |
| `lender_name` | The lender's name in that year, from HMDA's list of filers, matched on `lei` and `activity_year` |

How the kept columns change from the staged table:

| Columns | In the cleaned table |
| :--- | :--- |
| `loan_to_value_ratio`, `property_value`, `income` | Decimals; placeholder codes and impossible values are missing |
| `loan_term`, `total_units`, `tract_owner_occupied_units` and the code columns `negative_amortization`, `interest_only_payment`, `balloon_payment`, `other_nonamortizing_features`, `applicant_credit_score_type`, `co_applicant_credit_score_type`, `submission_of_application`, `initially_payable_to_institution`, `denial_reason_1` | Whole numbers; placeholder codes are missing |
| `debt_to_income_ratio`, `applicant_age`, `co_applicant_age` | Ordered categories, lowest band first; placeholder codes are missing |
| `county_code`, `census_tract` and the tract columns | `NA` tracts and counties are missing, and so are zeros that can't be real (a median home age of 0, a tract income of 0% of its metro's, a metro median family income of \$0) |
| `conforming_loan_limit`, `applicant_age_above_62`, `co_applicant_age_above_62` | Text; `NA` is missing |
| All other kept columns | Unchanged |

`action_taken` and `denial_reason_1` to `denial_reason_4` describe the outcome, and `derived_race`, `derived_ethnicity`, `derived_sex` and the age columns are protected characteristics. None of them is ever a model input; they are kept to study denials and approval gaps.
