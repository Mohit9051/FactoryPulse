"""End-to-end orchestration with Prefect: ingest -> dbt source freshness -> dbt build (models + data tests) -> train
-> experiments -> anomaly monitors -> drift report -> RAG index.

Run once:            python -m factorypulse.pipeline
Prefect UI (opt.):   prefect server start   (then re-run; runs appear at http://127.0.0.1:4200)
"""
from __future__ import annotations

import os
import subprocess

from prefect import flow, task

from . import anomaly, drift, experiments, ingest, rag, train
from .config import DBT_DIR, WAREHOUSE


@task(retries=1)
def load_raw() -> dict:
    return ingest.load_raw()


@task
def dbt_freshness() -> None:
    """Fail the flow if raw data was not loaded within the last 48 h (warn after 24 h)."""
    env = {**os.environ, "FP_WAREHOUSE": str(WAREHOUSE)}
    subprocess.run(["dbt", "source", "freshness", "--profiles-dir", "."], cwd=DBT_DIR, env=env, check=True)


@task
def dbt_build() -> None:
    env = {**os.environ, "FP_WAREHOUSE": str(WAREHOUSE)}
    subprocess.run(["dbt", "build", "--profiles-dir", "."], cwd=DBT_DIR, env=env, check=True)


@task
def train_model() -> dict:
    return train.train()


@task
def robustness() -> dict:
    return experiments.run()


@task
def monitors() -> dict:
    return anomaly.run()


@task
def drift_report() -> dict:
    return drift.run()


@task
def index_docs() -> dict:
    return rag.build_index()


@flow(name="factorypulse-daily")
def factorypulse_flow(run_experiments: bool = True) -> dict:
    counts = load_raw()
    dbt_freshness()
    dbt_build()
    metrics = train_model()
    if run_experiments:
        robustness()
    monitors()
    drift_report()
    idx = index_docs()
    return {"raw_rows": counts, "best_model": metrics["best_model"], "index": idx}


if __name__ == "__main__":
    print(factorypulse_flow())
