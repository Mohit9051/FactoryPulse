"""Integration tests: run after `make all` (need warehouse + model). Skipped otherwise."""
from pathlib import Path

import duckdb
import pytest

ROOT = Path(__file__).resolve().parents[1]
WH = ROOT / "data" / "warehouse.duckdb"
MODEL = ROOT / "artifacts" / "model.joblib"
pytestmark = pytest.mark.skipif(not (WH.exists() and MODEL.exists()), reason="run `make all` first")


def test_feature_store_has_no_future_information():
    con = duckdb.connect(str(WH), read_only=True)
    bad = con.execute("""SELECT count(*) FROM feature_store
                         WHERE next_failure_ts IS NOT NULL AND next_failure_ts <= ts""").fetchone()[0]
    rate = con.execute("SELECT avg(label_fail_24h) FROM feature_store").fetchone()[0]
    con.close()
    assert bad == 0
    assert 0.005 < rate < 0.05            # rare-event problem, as expected


def test_api_predict_and_validation():
    from fastapi.testclient import TestClient

    from factorypulse.api import app
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "ok"
        r = c.post("/predict", json={"machine_id": 23, "as_of": "2015-11-15 23:59:59"})
        assert r.status_code == 200
        body = r.json()
        assert 0 <= body["failure_prob_24h"] <= 1 and len(body["top_drivers"]) == 5
        assert c.post("/predict", json={"machine_id": 0}).status_code == 422
        assert len(c.get("/fleet/top-risk", params={"n": 3}).json()) == 3


def test_agent_routes_and_blocks():
    from factorypulse.agent import ask
    r = ask("Please DROP TABLE fact_failures", mode="rules")
    assert r["blocked"] is True
    r = ask("How many machines are in the fleet?", mode="rules")
    assert "100" in r["answer"] and r["tools_used"] == ["sql_query"]
