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
uv sync                      # creates a Python 3.14 environment with pinned dependencies
uv run mortgagelens data     # downloads Massachusetts 2023 to 2025 HMDA data and checks it
uv run mortgagelens train    # trains the baseline, compares five models and tests the best
uv run mortgagelens fairness # compares denial rates and the model's errors across groups
uv run pytest -q             # runs the tests
```

`uv run mortgagelens data` downloads every mortgage application for the chosen states and
years from the official HMDA API, then checks each file against the API's own counts. The
default (Massachusetts, 2023 to 2025) is about 258 MB and took about a minute on the first
run; later runs skip files that are already there. Downloads go to `data/raw/`. They are then
saved as Parquet, a compressed table format that loads much faster than CSV, in `data/interim/`,
and combined into one table with tidy column names, `data/interim/lar_staged.parquet`. A
cleaning step then keeps the applications a lender decided on for standard home mortgages
(first mortgages on site-built homes with 1 to 4 units), turns HMDA's placeholder codes, such
as "NA" (not applicable) and "Exempt" (a small lender was allowed to skip the field), into
missing values, and adds the lender's name and whether each application was denied. The result
is `data/processed/lar.parquet`. None of these files are committed.

`uv run mortgagelens train` fits the baseline model, a logistic regression on what a borrower
can enter (loan amount, property value, income, loan type and purpose, metro area, debt-to-income
band and a few more). It is trained on 2023 and 2024, scored once on 2025, and takes about two
minutes. It writes its scores to `reports/metrics.json`, a table of how much each input goes
with higher or lower odds of denial to `reports/baseline_odds_ratios.csv`, and two charts to
`reports/figures/`.

The same command then compares five models on the same inputs: the logistic regression, a
pruned decision tree, a random forest, gradient boosting and a linear support vector machine.
Each is tuned by fitting on 2023 and scoring 2024. Gradient boosting has the most settings, so
Optuna searches them: it is a library that picks each next setting to try from how the earlier
ones scored. Only about one application in eight is denied, so the best model is also tried
three ways that give denials more say while it learns: weighting them more heavily, dropping
some approvals (undersampling), or adding synthetic denials (SMOTE). A calibration step, which
adjusts the predicted chances to match the share actually denied, is tried too. A method is
kept only if it ranks 2024 denials clearly better than using none, and calibration only if it
makes the 2024 chances more accurate. None passed in the latest run. Weighting denials helped
too little to count, and calibration made the chances slightly less accurate. The final model
is plain gradient boosting, refit on 2023 and 2024 and scored once on 2025.

The whole command takes from about 30 minutes to just over an hour, depending on how much
memory the computer has free. It writes its tables to `reports/` and three charts to
`reports/figures/`. The final model is saved to `models/final_model.joblib`, with its settings
in `models/final_model_metadata.json`; both are committed, so the app runs without retraining.
`uv run mortgagelens train --quick` tries only a few settings per model and takes about 10
minutes, for checking that everything runs.

**Result so far:** on 2025 Massachusetts applications, which no modeling choice used, gradient
boosting puts denied applications nearer the top of its list than the baseline does. PR-AUC, a
0-to-1 score of that ranking, is 0.624 against 0.527, where a random guess scores 0.118. Its
predicted chances average 12.7% against 11.8% actually denied.

Other states and years:

```bash
uv run mortgagelens data --states MA,NY --years 2024,2025
```

## Approval gaps

`uv run mortgagelens fairness` compares denial rates across race, ethnicity, sex and age
groups, then asks how much of each gap the applications themselves explain. It needs the
trained model and takes about 11 minutes. In 2025, 20.9% of Black applicants in Massachusetts
were denied, against 10.1% of White applicants. Among applications from 2023 to 2025 with
similar income, loan size, loan-to-value ratio, debt-to-income band, loan type and purpose,
metro and neighborhood, Black applicants' odds of denial are 1.76 times White applicants' (95%
confidence interval 1.68 to 1.86), down from 2.46 times before those details are taken into
account. The model never sees race, ethnicity, sex or age. For 2025 applications, its average
predicted chance of denial is 18.8% for Black applicants, who were denied 20.9% of the time,
and 11.9% for White applicants, who were denied 10.1%.

These gaps are associations, not proof of discrimination. Public HMDA has no credit scores,
assets or employment history, so part of a remaining gap may come from what the data leaves
out, and a smaller gap is not proof that there is no discrimination. The tables go to
`reports/fairness_raw.csv`, `fairness_adjusted.csv` and `fairness_model.csv`, and four charts
to `reports/figures/`.

## Notebooks

- `notebooks/01_data_quality.ipynb` checks whether the data is clean enough to model and shows
  what cleaning removed.
- `notebooks/02_eda_denial_rates.ipynb` looks at which application details go with a denial.
- `notebooks/03_baseline_logit.ipynb` shows how well the baseline model predicts 2025 denials.
  It needs `uv run mortgagelens train` first.
- `notebooks/04_model_comparison.ipynb` compares the five models, picks the final one and shows
  which inputs the model relies on most. It also needs `uv run mortgagelens train` first.
- `notebooks/05_fairness.ipynb` shows the approval gaps by race, ethnicity, sex and age, before
  and after accounting for each application's details, and how the model's errors differ by
  group. It needs `uv run mortgagelens fairness` first.

`docs/data_dictionary.md` describes every column and code. To re-run a notebook and save its
outputs, run the commands below. On Windows, `PYTHONUTF8=1` makes Python read and write the
notebooks as UTF-8.

```bash
PYTHONUTF8=1 uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_quality.ipynb
PYTHONUTF8=1 uv run jupyter nbconvert --to notebook --execute --inplace notebooks/02_eda_denial_rates.ipynb
PYTHONUTF8=1 uv run jupyter nbconvert --to notebook --execute --inplace notebooks/03_baseline_logit.ipynb
PYTHONUTF8=1 uv run jupyter nbconvert --to notebook --execute --inplace notebooks/04_model_comparison.ipynb
PYTHONUTF8=1 uv run jupyter nbconvert --to notebook --execute --inplace notebooks/05_fairness.ipynb
```
