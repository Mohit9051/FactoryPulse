"""Core prediction service. The FastAPI app, the LangGraph agent and the MCP server all call these
functions, so there is exactly one implementation of 'how we score a machine'."""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd

from .config import ARTIFACTS, STALE_AFTER_HOURS, WAREHOUSE
from .explain import explain_alert, humanize


def normalize_as_of(as_of: Any) -> str | None:
    """Accept whatever an LLM or user passes as a time ('now', 'latest', '', None, '2015-12-01')
    and return an ISO timestamp string, or None meaning 'latest available data'."""
    if as_of is None:
        return None
    text = str(as_of).strip().strip('"').strip("'")
    if not text or text.lower() in {"now", "latest", "today", "current", "none", "null", "right now"}:
        return None
    try:
        ts = pd.Timestamp(text)
        return (ts.tz_localize(None) if ts.tzinfo else ts).isoformat()
    except (ValueError, TypeError):
        return None


@lru_cache(maxsize=1)
def load_bundle() -> dict[str, Any]:
    path = ARTIFACTS / "model.joblib"
    if not path.exists():
        raise FileNotFoundError("artifacts/model.joblib missing - run `python -m factorypulse.train` first")
    return joblib.load(path)


@lru_cache(maxsize=1)
def _explainer():
    import shap
    return shap.TreeExplainer(load_bundle()["model"])


def _connect() -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(WAREHOUSE), read_only=True)


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    for m in ("model1", "model2", "model3", "model4"):
        df[f"is_{m}"] = (df["model"] == m).astype(int)
    return df


def latest_features(machine_id: int, as_of: str | None = None) -> pd.DataFrame:
    """Most recent feature row for a machine at or before `as_of` (default: latest available)."""
    as_of = normalize_as_of(as_of)
    con = _connect()
    q = "SELECT * FROM feature_store WHERE machine_id = ?"
    params: list[Any] = [int(machine_id)]
    if as_of:
        q += " AND ts <= CAST(? AS TIMESTAMP)"
        params.append(as_of)
    df = con.execute(q + " ORDER BY ts DESC LIMIT 1", params).df()
    con.close()
    if df.empty:
        raise ValueError(f"no feature row for machine {machine_id} at/before {as_of}")
    return _prepare(df)


def score_frame(df: pd.DataFrame) -> np.ndarray:
    b = load_bundle()
    raw = b["model"].predict_proba(df[b["features"]])[:, 1]
    return b["calibrator"].predict(raw)


def predict_machine(machine_id: int, as_of: str | None = None, top_k: int = 5) -> dict[str, Any]:
    b = load_bundle()
    as_of = normalize_as_of(as_of)
    row = latest_features(machine_id, as_of)
    X = row[b["features"]]
    prob = float(score_frame(row)[0])
    comp_probs = b["component_model"].predict_proba(X)[0]
    comps = list(b["component_model"].classes_)
    sv = _explainer().shap_values(X)
    sv = sv[1] if isinstance(sv, list) else sv
    contrib = pd.Series(sv[0], index=b["features"])
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(top_k)
    data_ts = pd.Timestamp(row.ts.iloc[0])
    age_h = (pd.Timestamp(as_of) - data_ts).total_seconds() / 3600 if as_of else 0.0
    out = {
        "machine_id": int(machine_id),
        "as_of": str(data_ts),
        "data_age_hours": round(age_h, 1),
        "stale": bool(age_h > STALE_AFTER_HOURS),
        "failure_prob_24h": round(prob, 4),
        "alert": bool(prob >= b["threshold"]),
        "threshold": round(float(b["threshold"]), 4),
        "likely_component": comps[int(np.argmax(comp_probs))],
        "component_probs": {c: round(float(p), 3) for c, p in zip(comps, comp_probs)},
        "top_drivers": [{"feature": f, "value": round(float(X[f].iloc[0]), 3),
                         "shap": round(float(v), 4),
                         "direction": "raises risk" if v > 0 else "lowers risk",
                         "plain_english": humanize(f, float(X[f].iloc[0]), float(v))} for f, v in top.items()],
        "model": b["model_name"],
    }
    out["explanation"] = explain_alert(out) + (
        f"\nWARNING: newest data is {age_h:.0f} h old - treat this prediction as stale." if out["stale"] else "")
    return out


def fleet_top_risk(as_of: str | None = None, n: int = 10) -> list[dict[str, Any]]:
    """Score every machine at `as_of` and return the n riskiest."""
    as_of = normalize_as_of(as_of)
    con = _connect()
    if as_of is None:
        as_of = str(con.execute("SELECT max(ts) FROM feature_store").fetchone()[0])
    df = con.execute(
        "SELECT * FROM feature_store WHERE ts <= CAST(? AS TIMESTAMP) "
        "QUALIFY row_number() OVER (PARTITION BY machine_id ORDER BY ts DESC) = 1", [as_of]).df()
    con.close()
    df = _prepare(df)
    df["failure_prob_24h"] = score_frame(df)
    thr = load_bundle()["threshold"]
    top = df.sort_values("failure_prob_24h", ascending=False).head(int(n))
    return [{"machine_id": int(r.machine_id), "as_of": str(r.ts),
             "failure_prob_24h": round(float(r.failure_prob_24h), 4), "alert": bool(r.failure_prob_24h >= thr),
             "model": r.model, "age_years": int(r.age_years)} for r in top.itertuples()]
