"""Run SQL files from sql/ against the project DuckDB database.

Usage (from repo root):
    .venv/bin/python src/run_sql.py sql/00_load.sql sql/01_sanity_checks.sql

From Python (notebooks):
    from src.run_sql import query
    df = query("sql/02_srm_counts.sql")
"""

import sys
import time
from pathlib import Path

import duckdb
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = REPO_ROOT / "data" / "criteo.duckdb"


def connect(read_only: bool = True) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(DB_PATH), read_only=read_only)


def query(path: str | Path, con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    """Run one SQL file and return its result as a DataFrame."""
    sql = (REPO_ROOT / path).read_text()
    own = con is None
    con = con or connect()
    try:
        return con.sql(sql).df()
    finally:
        if own:
            con.close()


def explain_analyze(path: str | Path, out: str | Path | None = None) -> str:
    """Run EXPLAIN ANALYZE on a SQL file; return the plan text (and save it if out is given)."""
    sql = (REPO_ROOT / path).read_text()
    with connect() as con:
        con.sql("PRAGMA enable_profiling = 'no_output'")
        plan = con.sql("EXPLAIN ANALYZE " + sql).fetchall()[0][1]
    if out:
        (REPO_ROOT / out).write_text(plan)
    return plan


def run(path: str, con: duckdb.DuckDBPyConnection) -> None:
    start = time.perf_counter()
    df = con.sql((REPO_ROOT / path).read_text()).df()
    elapsed = time.perf_counter() - start
    print(f"\n== {path}  ({elapsed:.1f}s)")
    print(df.T.to_string(header=False) if len(df) == 1 else df.to_string(index=False))


if __name__ == "__main__":
    writes = any("00_load" in p for p in sys.argv[1:])
    con = connect(read_only=not writes)
    for p in sys.argv[1:]:
        run(p, con)
    con.close()
