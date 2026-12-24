"""Parity test: Spark features must equal the dbt/DuckDB features row-for-row."""
import duckdb

con = duckdb.connect()
con.sql("CREATE VIEW s AS SELECT * FROM read_parquet('data/spark_features.parquet/*.parquet')")
con.sql("ATTACH 'data/warehouse.duckdb' AS wh (READ_ONLY)")
cols = ["volt_mean_3h", "volt_std_24h", "rotate_mean_24h", "pressure_std_3h", "vibration_mean_24h",
        "error1_count_24h", "error4_count_24h"]
diffs = ", ".join(f"max(abs(s.{c} - f.{c})) AS {c}" for c in cols)
row = con.sql(f"SELECT count(*) AS matched_rows, {diffs} FROM s JOIN wh.feature_store f "
              "USING (machine_id, ts)").df()
print(row.T)
assert row.matched_rows[0] == con.execute("SELECT count(*) FROM wh.feature_store").fetchall()[0][0]
assert (row[cols].max(axis=1) < 1e-9).all(), "Spark and dbt features differ"
print("PARITY OK")
