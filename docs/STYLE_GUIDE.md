# MortgageLens — Style Guide

Concrete code and notebook patterns for this repo. They were taken from Daniel's BA 810 lab notebooks (Labs 2–12) and his HW2 notebook, so the project reads like a professional extension of his coursework. `RULES.md` makes this guide binding. To add a pattern, add it here first, then use it.

---

## 1. Notebook layout (from Labs 4, 6, 12)

The labs open with stakes, then a task, then work through labeled steps, interpreting every result. Do the same.

```markdown
# 03 — Baseline: logistic regression on approval

## Why this matters in practice
About 2.1 million US mortgage applications were denied in 2025 (HMDA). ...

**Task:** *Estimate the probability that an application is denied, using only what the lender knew at application time.*

## Setup
## Load the modeling table
## Split by year
## Build the pipeline
## Evaluate
## Findings
## Next steps
## References
```

- `#` for the notebook title, `##` for sections, `###` for sub-steps. No bold-as-heading (`###**Exploration**`).
- A markdown cell **before** each code step says what's about to happen and why.
- A markdown cell **after** each important output interprets it, with numbers ("Notice that all rows with NaN were replaced by the same value, the median (435)." — Lab 6 style).
- Optional `**Question**` cells to raise what a reader should notice, as the labs do.
- End with `## References` (course labs, book sections, docs).

## 2. Code cell style

Every code cell starts with a one-line comment naming the step, in the form `# <Step>: <what it does>`:

```python
# Handling missing values: replace each NaN with the median of its column
# Baseline: no handling of imbalance
# Change data: SMOTE
# Split data into features and target
```

Put the **why** on the line above the code it explains (Daniel's HW2 style):

```python
# stratify=y keeps the denial rate the same in both sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y
)
```

Avoid the labs' habit of indented continuation comments under a line (`  # we set_output ...`); put them above instead.

## 3. Names

| Thing | Pattern | Examples |
|---|---|---|
| Features / target | `X`, `y` | `X = lar.drop(columns="denied")` |
| Splits | `X_train, X_test, y_train, y_test` | |
| DataFrames | descriptive noun, `_df` suffix only to distinguish from arrays | `lar`, `lender_stats`, `X_train_imp_df` |
| Exploration copies | `_copy` suffix; never mutate the original | `X_train_copy = X_train.copy()` |
| Column lists | `num_attribs`, `cat_attribs`, `ord_attribs` | |
| Sub-pipelines | `num_pipeline`, `cat_pipeline` | |
| Full preprocessing | `preprocess_pipeline` | |
| Model pipelines | `<model>_pipe` | `lr_pipe`, `lr_balanced_pipe`, `rf_pipe`, `hgb_pipe` |
| Searches | `<strategy>_search` | `grid_search`, `random_search`, `optuna_study` |
| Constants | UPPER_SNAKE in `config.py` | `RANDOM_STATE = 42`, `TEST_YEAR = 2025` |
| Columns after staging | snake_case, no hyphens | `derived_msa_md`, `denial_reason_1` |

## 4. scikit-learn patterns (Labs 6, 12, HW2)

```python
# Preprocessing: impute, scale numeric columns; impute, one-hot categorical columns
num_pipeline = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

cat_pipeline = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("cat_encoder", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocess_pipeline = ColumnTransformer(
    [
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs),
    ]
)

# Model: logistic regression appended to the shared preprocessing
lr_pipe = make_pipeline(preprocess_pipeline, LogisticRegression(max_iter=1000))
```

- **All preprocessing lives inside the pipeline**, so each CV fold learns its own scaling and encoding (HW2: "Keeping preprocessing inside the pipeline also means each CV fold learns its scaling and category encoding from that fold's training data").
- Custom steps: `FunctionTransformer` for simple functions; a `BaseEstimator, TransformerMixin` class for anything with `fit` (Lab 7's `ClusterSimilarity`).
- Use `.set_output(transform="pandas")` while exploring so outputs keep column names.
- Resampling (SMOTE, undersampling) goes inside an `imblearn.pipeline` so it touches training folds only (Lab 12).
- Named steps in grids: `"<step>__<param>"`, e.g. `"hgb__max_depth"`.
- Seeds: `random_state=0` for splits, `random_state=42` for samplers and models.
- Cross-validation: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- Write a small helper for repeated evaluation (Lab 12's `print_scores` / `evaluate`) instead of copy-pasting metric code.

## 5. Evaluation and reporting

- Imbalanced target: report PR-AUC, ROC-AUC, balanced accuracy, precision, recall, F1, Brier, and show a confusion matrix (`ConfusionMatrixDisplay`, `cmap=plt.cm.Blues`) (Labs 4, 12).
- Cost-based threshold: derive it in a markdown cell with LaTeX, then code it (HW2 Question 4):

  ```python
  # At the break-even point, the expected costs of the two errors are equal
  false_approval_cost = 4
  false_denial_cost = 1
  cutoff = false_denial_cost / (false_denial_cost + false_approval_cost)
  ```
- Compare searches or models in a loop that prints winner, mean score and spread, then a markdown paragraph comparing them in words (HW2 Question 3).
- Print numbers with f-strings and fixed decimals: `f"PR-AUC={pr_auc:.4f}"`.
- Bootstrap confidence intervals on key metrics and fairness gaps (Lab 5).

## 6. Charts (Storytelling with Data)

- Title states the takeaway, not the variable: "Denials jump once DTI passes 45%", not "Denial rate by DTI".
- Label axes with units. Remove chart junk (heavy gridlines, 3-D, legends you can label directly).
- One message per chart. Grey for context, one accent color for the point.
- `matplotlib` + `seaborn` in notebooks; the same palette in the web app.

## 7. Python modules (`src/mortgagelens/`)

```python
"""Convert validated HMDA downloads to Parquet and load them into DuckDB.

Reads:  data/raw/lar_{state}_{year}.csv
Writes: data/interim/lar_{state}_{year}.parquet, data/hmda.duckdb
"""


def convert_lar_to_parquet(csv_path: Path, parquet_path: Path) -> Path:
    """Write one LAR CSV as Parquet, keeping every column as text.

    Args:
        csv_path: A downloaded file that passed validation.
        parquet_path: Where to write the Parquet copy.

    Returns:
        The path of the Parquet file.
    """
```

- Module docstring: what / reads / writes. Function docstrings: Google style with Args / Returns. Type hints everywhere.
- Imports at the top, grouped: standard library, third-party, local. (Notebooks may import near first use, as the labs do, but group them in `## Setup` when the notebook is final.)
- Paths and constants in `src/mortgagelens/config.py`, never hard-coded in functions.
- `logging`, not `print`, in modules.
- Lint and format with `ruff`; line length 100.

## 8. SQL (`sql/`)

- One view or table per file, named for what it holds: `stg_lar.sql`, `lender_stats.sql`.
- Header comment: purpose, grain ("one row per lender × metro × year"), sources.
- Lowercase keywords are fine but be consistent; one column per line; CTEs with descriptive names (`with applications as (...)`); no `select *` in marts.

## 9. Tests

- `tests/test_<module>.py`, one test per cleaning rule in `sql/` (D-015) and per rule in `features.py`.
- A test that fails if any banned (post-decision) column reaches the feature matrix.
- Small real-data fixture: `tests/fixtures/sample_lar.csv` (< 1,000 rows).
