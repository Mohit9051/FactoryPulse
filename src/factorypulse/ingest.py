"""Extract + Load step of ELT: raw CSVs -> `raw` schema in the DuckDB warehouse.

Transformations happen later in dbt (that is what makes it ELT, not ETL).
"""
from __future__ import annotations

import duckdb

from .config import DATA_RAW, RAW_FILES, WAREHOUSE


def load_raw(db_path: str | None = None) -> dict[str, int]:
    """Load every raw CSV into raw.<name>. Returns row counts per table."""
    con = duckdb.connect(str(db_path or WAREHOUSE))
    con.execute("CREATE SCHEMA IF NOT EXISTS raw")
    counts: dict[str, int] = {}
    for table, fname in RAW_FILES.items():
        path = DATA_RAW / fname
        if not path.exists():
            raise FileNotFoundError(f"{path} missing - run scripts/download_data.py first")
        con.execute(
            f"CREATE OR REPLACE TABLE raw.{table} AS "
            f"SELECT *, current_timestamp::TIMESTAMP AS _loaded_at "      # load time, used by dbt freshness
            f"FROM read_csv_auto('{path.as_posix()}', header=true)"
        )
        counts[table] = con.execute(f"SELECT count(*) FROM raw.{table}").fetchone()[0]
    con.close()
    return counts


if __name__ == "__main__":
    for t, n in load_raw().items():
        print(f"raw.{t:<10} {n:>9,} rows")
