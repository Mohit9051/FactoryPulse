"""Pure-function tests (no warehouse needed)."""
import numpy as np
import pytest

from factorypulse.anomaly import cusum_alarms, spc_limits
from factorypulse.rag import HashingEmbedding, chunk_fixed, chunk_sections
from factorypulse.tools import make_work_order
from factorypulse.train import best_f1_threshold


def test_cusum_detects_mean_shift_and_stays_quiet_on_noise():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, 500)
    assert cusum_alarms(noise, k=2, h=10).sum() == 0
    shifted = np.r_[noise, rng.normal(4, 1, 50)]
    first = int(np.argmax(cusum_alarms(shifted, k=2, h=10)))
    assert 500 <= first < 510          # fires within a few samples of the shift


def test_spc_limits_are_three_sigma():
    import pandas as pd
    lcl, cl, ucl = spc_limits(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert cl == 3.0 and ucl - cl == pytest.approx(3 * np.std([1, 2, 3, 4, 5], ddof=1))


def test_chunkers():
    text = "# Title\n\n## A\nalpha text\n\n## B\nbeta text\n"
    secs = chunk_sections(text, "doc.md")
    assert [c.section for c in secs] == ["A", "B"] and secs[0].text.startswith("Title - ")
    fixed = chunk_fixed("x" * 1200, "doc.md", size=500, overlap=100)
    assert len(fixed) == 3


def test_hashing_embedding_is_normalised_and_deterministic():
    ef = HashingEmbedding(dim=64)
    a, b = ef(["replace the pump", "replace the pump"])
    assert np.allclose(a, b) and np.isclose(np.linalg.norm(a), 1.0)


def test_best_f1_threshold_separates_perfect_scores():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert 0.3 < best_f1_threshold(y, p) <= 0.8


def test_work_order_schema_and_priority():
    wo = make_work_order(5, "comp2", 0.9, ["error2 x3"], ["comp2_spindle_bearing.md"])
    assert wo["priority"] == "P1-urgent" and wo["work_order_id"].startswith("WO-")
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        make_work_order(5, "gearbox", 0.9, ["x"], [])
