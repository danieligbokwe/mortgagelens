"""Run the cleaning SQL files in sql/ (no cleaning logic lives in Python).

Every cleaning rule lives in a SQL file under sql/, and DuckDB applies it to the full data
without loading it into memory. This module only runs those files; it holds no cleaning
logic of its own, so each rule exists in exactly one place.

Today the only file is sql/staging/stg_lar.sql, which keeps the raw LAR rows (HMDA's
Loan/Application Register, one row per mortgage application) as reported, with
snake_case column names, and numbers for columns holding no placeholder codes (NA,
Exempt, 1111, 8888, 9999) in the MA 2024-2025 data. Further cleaning steps are added as
SQL files once they are chosen during exploratory analysis. What the SQL does is tested in
tests/test_clean.py against real rows.

DuckDB is not covered by the BA 810 materials, so this follows the DuckDB Python docs
(https://duckdb.org/docs/api/python/overview).

Reads:  sql/staging/stg_lar.sql; the raw_lar view in the given DuckDB connection.
Writes: the stg_lar view in that connection (e.g. in data/hmda.duckdb).
"""

import logging
from pathlib import Path

import duckdb

from mortgagelens import config

logger = logging.getLogger(__name__)


def run_sql_file(con: duckdb.DuckDBPyConnection, sql_path: Path) -> None:
    """Run every statement in one SQL file.

    Args:
        con: Open DuckDB connection.
        sql_path: Path to a .sql file, e.g. sql/staging/stg_lar.sql.
    """
    sql_text = sql_path.read_text(encoding="utf-8")
    con.execute(sql_text)
    logger.info("ran %s", sql_path.name)


def build_staging(con: duckdb.DuckDBPyConnection) -> None:
    """Create or replace the stg_lar view on top of the raw_lar view.

    Args:
        con: Open DuckDB connection that already has a raw_lar view.
    """
    run_sql_file(con, config.STG_LAR_SQL_PATH)
