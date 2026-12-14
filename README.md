# MortgageLens

MortgageLens estimates mortgage approval odds by lender and neighborhood from millions of real
HMDA (Home Mortgage Disclosure Act) applications, and shows where approval gaps exist.

**Status:** early build. The data pipeline comes first; the live site will follow.

## What it will answer

- **For a borrower:** given my metro, loan size, income and loan type, what are my approval odds,
  and which lenders approve people like me most often?
- **For an analyst:** where are the approval gaps by race, sex and neighborhood, and how do
  lenders compare?

## Honest limits

Public HMDA data has no credit scores, assets or employment history. Estimates show what the
public data can tell you. They are not a prediction of any real application's outcome, and gaps
between groups are not proof of discrimination.

## Run it locally

```bash
uv sync                  # creates a Python 3.14 environment with pinned dependencies
uv run mortgagelens data # downloads Massachusetts 2024 and 2025 HMDA data and checks it
uv run pytest -q         # runs the tests
```

`uv run mortgagelens data` downloads every mortgage application for the chosen states and
years from the official HMDA API, then checks each file against the API's own counts. The
default (Massachusetts, 2024 and 2025) is about 176 MB and took about a minute on the first
run; later runs skip files that are already there. Downloads go to `data/raw/`. They are then
saved as Parquet, a compressed table format that loads much faster than CSV, in `data/interim/`,
and combined into one table with tidy column names, `data/interim/lar_staged.parquet`. A
cleaning step then keeps the applications a lender decided on for standard home mortgages
(first mortgages on site-built homes with 1 to 4 units), turns HMDA's placeholder codes, such
as "NA" (not applicable) and "Exempt" (a small lender was allowed to skip the field), into
missing values, and adds the lender's name and whether each application was denied. The result
is `data/processed/lar.parquet`. None of these files are committed.

Other states and years:

```bash
uv run mortgagelens data --states MA,NY --years 2023,2024,2025
```

To re-run the EDA notebook and save its outputs (`PYTHONUTF8=1` is for Windows, so the notebook's
text is read and written as UTF-8):

```bash
PYTHONUTF8=1 uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
```
