"""Tests for: /explain endpoint, plain-English SHAP, weak-evidence refusal, HTTP transport, fixed-FPR threshold."""
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from factorypulse.explain import global_summary, humanize
from factorypulse.rag import term_coverage
from factorypulse.train import threshold_for_fpr

ROOT = Path(__file__).resolve().parents[1]
READY = (ROOT / "artifacts" / "model.joblib").exists() and (ROOT / "data" / "chroma").exists()
needs_build = pytest.mark.skipif(not READY, reason="run `make all` first")


def test_humanize_sentences():
    assert "last replaced 43 days ago, which raises" in humanize("hours_since_comp2", 1032, 0.4)
    assert "There was 1 'motor over-current' alarm" in humanize("error1_count_24h", 1, 0.2)
    assert "lowers the risk" in humanize("vibration_mean_24h", 40.1, -0.1)
    md = global_summary([{"feature": "hours_since_comp1", "mean_abs_shap": 0.3},
                         {"feature": "error2_count_24h", "mean_abs_shap": 0.1}])
    assert "component age" in md and "75%" in md


def test_term_coverage():
    assert term_coverage("How do I replace the hydraulic pump?", ["Hydraulic pump replacement procedure"]) == 1.0
    assert term_coverage("How do I calibrate the laser cutter?", ["Hydraulic pump replacement"]) == 0.0


def test_threshold_for_fpr_respects_target():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(10000), np.ones(100)]
    p = np.r_[rng.random(10000) * 0.9, 0.5 + rng.random(100) * 0.5]
    thr = threshold_for_fpr(y, p, 0.01)
    assert (p[y == 0] >= thr).mean() <= 0.01


@needs_build
def test_explain_endpoint_and_staleness():
    from fastapi.testclient import TestClient

    from factorypulse.api import app
    with TestClient(app) as c:
        r = c.get("/explain/23", params={"as_of": "2015-11-15 23:59:59"})
        assert r.status_code == 200 and "risk of failure within 24 h" in r.json()["explanation"]
        assert all(d["plain_english"] for d in r.json()["drivers"])
        assert c.get("/explain/0").status_code == 422
        stale = c.post("/predict", json={"machine_id": 23, "as_of": "2016-03-01 00:00:00"}).json()
        assert stale["stale"] is True and "stale" in stale["explanation"]


@needs_build
def test_agent_refuses_when_documents_do_not_cover_question():
    from factorypulse.agent import ask
    r = ask("How do I calibrate the laser cutter optics?", mode="rules")
    assert "do not cover" in r["answer"] and r["sources"] == []
    r = ask("How do I replace the hydraulic pump?", mode="rules")
    assert "comp3_hydraulic_pump.md" in r["answer"]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@needs_build
def test_agent_tool_calls_fastapi_over_http(monkeypatch):
    port = _free_port()
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "factorypulse.api:app", "--port", str(port)],
                            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        import httpx
        for _ in range(60):
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.5)
        from factorypulse import tools
        monkeypatch.setattr(tools, "API_URL", f"http://127.0.0.1:{port}")
        out = tools.predict_via_service(23, "2015-11-15 23:59:59")
        assert out["transport"] == "http" and 0 <= out["failure_prob_24h"] <= 1
    finally:
        proc.terminate()
        proc.wait(timeout=10)
