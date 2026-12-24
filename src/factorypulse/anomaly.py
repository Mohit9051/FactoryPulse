"""Unsupervised monitoring: statistical process control (SPC), CUSUM drift alarms and change-point detection.

Why: the supervised model needs past failures to learn from. A new machine type has none,
so plants also run label-free monitors. We measure honestly whether these alarms fire before
failures more often than at random times (lift over a random-time baseline).
"""
from __future__ import annotations

import json

import duckdb
import matplotlib
import numpy as np
import pandas as pd
import ruptures as rpt

from .config import REPORTS, SENSORS, WAREHOUSE

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASELINE_DAYS = 30      # SPC chart: in-control reference period per machine
CUSUM_K = 2.0           # slack, in standard deviations   } chosen on TRAIN months only
CUSUM_H = 10.0          # decision threshold              } (grid: k in {0.5,1,2}, h in {8..20})
SHORT_H = 3             # short window being monitored (3 h mean)
BASE_DAYS = 7           # local baseline: previous 7 days, ending 24 h ago
LOOKBACK_H = 48         # an alarm "precedes" a failure if it fires within 48 h before it


def cusum_alarms(z: np.ndarray, k: float = CUSUM_K, h: float = CUSUM_H) -> np.ndarray:
    """Two-sided tabular CUSUM on standardised values. Returns a 0/1 alarm array; resets after each alarm."""
    hi = lo = 0.0
    alarms = np.zeros(len(z), dtype=np.int8)
    for i, v in enumerate(z):
        if np.isnan(v):
            continue
        hi = max(0.0, hi + v - k)
        lo = max(0.0, lo - v - k)
        if hi > h or lo > h:
            alarms[i] = 1
            hi = lo = 0.0
    return alarms


def spc_limits(x: pd.Series) -> tuple[float, float, float]:
    """Shewhart individuals chart: centre line and +/- 3 sigma control limits."""
    mu, sd = float(x.mean()), float(x.std(ddof=1))
    return mu - 3 * sd, mu, mu + 3 * sd


def load_hourly(db_path: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    con = duckdb.connect(str(db_path or WAREHOUSE), read_only=True)
    tel = con.sql("SELECT machine_id, ts, volt, rotate, pressure, vibration FROM fact_telemetry_hourly "
                  "ORDER BY machine_id, ts").df()
    fails = con.sql("SELECT machine_id, ts, component FROM fact_failures ORDER BY ts").df()
    con.close()
    tel["ts"], fails["ts"] = pd.to_datetime(tel["ts"]), pd.to_datetime(fails["ts"])
    return tel, fails


def compute_alarms(tel: pd.DataFrame, k: float = CUSUM_K, h: float = CUSUM_H) -> pd.DataFrame:
    """CUSUM on each sensor's 3 h mean, standardised against the machine's own trailing 7-day baseline.

    A *local* baseline adapts to slow seasonal drift; a fixed first-month baseline made alarms fire
    in ~65% of random windows (useless). The baseline ends 24 h before 'now' so a developing fault
    does not contaminate its own reference.
    """
    out = []
    for _, g in tel.groupby("machine_id", sort=False):
        g = g.copy()
        for s in SENSORS:
            x = g[s].rolling(SHORT_H, min_periods=SHORT_H).mean()
            base = g[s].shift(24).rolling(24 * BASE_DAYS, min_periods=24 * 3)
            z = ((x - base.mean()) / (base.std() + 1e-9) * np.sqrt(SHORT_H)).to_numpy()
            g[f"alarm_{s}"] = cusum_alarms(z, k, h)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def lift_report(alarms: pd.DataFrame, fails: pd.DataFrame, start: str, end: str,
                n_random: int = 3000) -> dict:
    """Hit rate before real failures vs. before random (machine, time) points, inside [start, end]."""
    win = pd.Timedelta(hours=LOOKBACK_H)
    idx = {mid: g.set_index("ts") for mid, g in alarms.groupby("machine_id")}
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    fails = fails[(fails.ts > lo) & (fails.ts <= hi)]
    rand_pts = alarms[(alarms.ts > lo) & (alarms.ts <= hi)].sample(n_random, random_state=7)[["machine_id", "ts"]]
    report: dict[str, dict] = {}
    for s in SENSORS + ("any_sensor",):
        cols = [f"alarm_{x}" for x in SENSORS] if s == "any_sensor" else [f"alarm_{s}"]

        def fired(mid: int, t: pd.Timestamp, cols: list[str] = cols) -> bool:
            g = idx[mid].loc[t - win: t - pd.Timedelta(hours=1)]
            return bool(g[cols].to_numpy().any())
        hit = np.mean([fired(r.machine_id, r.ts) for r in fails.itertuples()])
        base = np.mean([fired(r.machine_id, r.ts) for r in rand_pts.itertuples()])
        report[s] = {"hit_rate_before_failure": float(hit), "rate_at_random_times": float(base),
                     "lift": float(hit / base) if base > 0 else None}
    report["n_failures"] = int(len(fails))
    return report


def plot_spc(tel: pd.DataFrame, fails: pd.DataFrame, machine_id: int = 99, sensor: str = "vibration") -> dict:
    g = tel[tel.machine_id == machine_id].set_index("ts")[sensor].resample("D").mean()
    lcl, cl, ucl = spc_limits(g.iloc[:BASELINE_DAYS])
    algo = rpt.Pelt(model="rbf").fit(g.to_numpy().reshape(-1, 1))
    cps = algo.predict(pen=10)[:-1]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(g.index, g.values, lw=1, color="#333")
    for y, ls in ((lcl, "--"), (cl, "-"), (ucl, "--")):
        ax.axhline(y, color="#2f6f4f", ls=ls, lw=1)
    out_ctrl = g[(g > ucl) | (g < lcl)]
    ax.scatter(out_ctrl.index, out_ctrl.values, color="orange", s=14, label="outside 3-sigma limits", zorder=3)
    for c in cps:
        ax.axvline(g.index[c], color="purple", alpha=0.3, lw=1)
    for t in fails[fails.machine_id == machine_id].ts:
        ax.axvline(t, color="red", lw=1.5, alpha=0.8)
    cp_note = ", purple = change-point" if cps else ""
    ax.set_title(f"Machine {machine_id}: daily {sensor} SPC chart (red = failure{cp_note})")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORTS / "spc_chart.png", dpi=130)
    plt.close(fig)
    return {"machine_id": machine_id, "sensor": sensor, "n_change_points": len(cps),
            "n_out_of_control_days": int(len(out_ctrl))}


def run() -> dict:
    tel, fails = load_hourly()
    alarms = compute_alarms(tel)
    res = {"cusum_lift_48h_train": lift_report(alarms, fails, "2015-01-15", "2015-08-31"),
           "cusum_lift_48h_test": lift_report(alarms, fails, "2015-09-30 23:59:59", "2016-01-02"),
           "spc_example": plot_spc(tel, fails),
           "settings": {"k": CUSUM_K, "h": CUSUM_H, "short_window_h": SHORT_H, "baseline_days": BASE_DAYS,
                        "lookback_h": LOOKBACK_H, "tuned_on": "train months only"}}
    (REPORTS / "anomaly.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run()
