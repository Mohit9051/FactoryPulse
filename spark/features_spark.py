"""PySpark version of the feature pipeline, for Databricks (Free Edition) or any Spark cluster.

Same logic as dbt_project/models/marts/feature_store.sql (rolling sensor stats + error counts),
written with Spark window functions so it scales beyond one machine.

Local:      python spark/features_spark.py --raw data/raw --out data/spark_features.parquet
Databricks: upload the 5 CSVs to a Volume, set --raw /Volumes/<catalog>/<schema>/<volume>, run as a notebook/job.
"""
from __future__ import annotations

import argparse

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

SENSORS = ["volt", "rotate", "pressure", "vibration"]
ERRORS = ["error1", "error2", "error3", "error4", "error5"]


def build(spark: SparkSession, raw: str):
    tel = (spark.read.csv(f"{raw}/PdM_telemetry.csv", header=True, inferSchema=True)
           .withColumnRenamed("machineID", "machine_id").withColumn("ts", F.to_timestamp("datetime")).drop("datetime"))
    err = (spark.read.csv(f"{raw}/PdM_errors.csv", header=True, inferSchema=True)
           .withColumnRenamed("machineID", "machine_id").withColumn("ts", F.to_timestamp("datetime")))

    w = Window.partitionBy("machine_id").orderBy("ts")
    w3, w24 = w.rowsBetween(-2, 0), w.rowsBetween(-23, 0)
    cols = [F.row_number().over(w).alias("hour_idx")]
    for s in SENSORS:
        cols += [F.avg(s).over(w3).alias(f"{s}_mean_3h"), F.stddev_samp(s).over(w3).alias(f"{s}_std_3h"),
                 F.avg(s).over(w24).alias(f"{s}_mean_24h"), F.stddev_samp(s).over(w24).alias(f"{s}_std_24h")]
    feats = tel.select("machine_id", "ts", *cols)

    err_hour = err.groupBy("machine_id", "ts").pivot("errorID", ERRORS).count().na.fill(0)
    grid = tel.select("machine_id", "ts").join(err_hour, ["machine_id", "ts"], "left").na.fill(0)
    grid = grid.select("machine_id", "ts", *[F.sum(e).over(w24).alias(f"{e}_count_24h") for e in ERRORS])

    out = (feats.join(grid, ["machine_id", "ts"])
           .where((F.col("hour_idx") >= 24) & (F.hour("ts") % 3 == 0)).drop("hour_idx"))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/spark_features.parquet")
    a = ap.parse_args()
    spark = (SparkSession.builder.appName("factorypulse-features")
             .config("spark.sql.session.timeZone", "UTC").getOrCreate())
    df = build(spark, a.raw)
    df.write.mode("overwrite").parquet(a.out)
    print("rows:", df.count())
    spark.stop()
