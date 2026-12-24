"""Data-drift monitoring: compare the training-period feature distribution with the latest period.

In production this runs on a schedule; a drift alarm triggers retraining review.
Output: reports/drift_report.html (Evidently) + reports/drift.json (summary).
"""
from __future__ import annotations

import json

import pandas as pd

from .config import REPORTS, TRAIN_END, VALID_END
from .train import feature_columns, load_features

MONITORED = ["volt_mean_24h", "rotate_mean_24h", "pressure_mean_24h", "vibration_mean_24h",
             "error1_count_24h", "error2_count_24h", "hours_since_comp1", "hours_since_comp2", "age_years"]


def run() -> dict:
    df = load_features()
    ref = df[df.ts <= pd.Timestamp(TRAIN_END)][MONITORED].sample(20000, random_state=0)
    cur = df[df.ts > pd.Timestamp(VALID_END)][MONITORED].sample(20000, random_state=0)
    summary: dict = {"reference": "Jan-Aug 2015", "current": "Oct-Dec 2015"}
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
        snap = Report([DataDriftPreset()]).run(current_data=cur, reference_data=ref)
        snap.save_html(str(REPORTS / "drift_report.html"))
        res = snap.dict()
        drifted = [m for m in res.get("metrics", []) if "DriftedColumnsCount" in str(m.get("metric_id", ""))]
        if drifted:
            summary["drifted_columns"] = drifted[0].get("value")
        summary["html"] = "reports/drift_report.html"
    except Exception as e:  # noqa: BLE001 - fall back to a dependency-free KS test
        summary["evidently_error"] = str(e)
    from scipy.stats import ks_2samp
    summary["ks_test"] = {c: {"stat": round(float(s), 4), "p_value": float(p), "drift": bool(p < 0.01)}
                          for c in MONITORED for s, p in [ks_2samp(ref[c], cur[c])]}
    _ = feature_columns
    (REPORTS / "drift.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str)[:1500])
    return summary


if __name__ == "__main__":
    run()
