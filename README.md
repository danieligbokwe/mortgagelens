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
uv sync          # creates a Python 3.12 environment with pinned dependencies
uv run pytest -q # runs the tests
```
