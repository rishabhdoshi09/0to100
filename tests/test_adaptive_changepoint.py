"""Bayesian online changepoint detection (Adams & MacKay 2007), native, optional second detector."""
from __future__ import annotations

import json

import numpy as np

from product.adaptive.changepoint import OnlineBOCD
from product.adaptive.ranker import AdaptiveRanker, Config


def test_a_stable_stream_does_not_fire_and_a_shift_fires_soon_after():
    rng = np.random.default_rng(7)
    fa, delays = 0, []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        b = OnlineBOCD()
        fa += sum(b.update(x)["fired"] for x in 0.10 + 0.08 * rng.standard_normal(300))
        after = [b.update(x) for x in -0.15 + 0.08 * rng.standard_normal(40)]
        delays.append(next(i for i, r in enumerate(after) if r["fired"]))
    assert fa / (20 * 300) < 0.006 and max(delays) < 15


def test_a_gradual_drift_is_seen_by_the_run_length_posterior():
    seen = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        b = OnlineBOCD()
        for x in 0.10 + 0.06 * rng.standard_normal(150):
            b.update(x)
        seen += any(b.update(x)["fired"] for x in np.linspace(0.10, -0.20, 120) + 0.06 * rng.standard_normal(120))
    assert seen >= 18


def test_state_round_trips_and_nan_is_ignored():
    b = OnlineBOCD()
    for x in (0.1, 0.2, float("nan"), 0.15):
        b.update(x)
    c = OnlineBOCD.from_state(json.loads(json.dumps(b.to_state())))
    assert c.update(0.12) == b.update(0.12) and c.n == 4


def test_the_ranker_keeps_old_state_compatible_when_the_detector_is_off():
    off = AdaptiveRanker(["a", "b"], Config()).to_state()
    assert "bocd" not in off["config"] and "bocd_state" not in off
    on = AdaptiveRanker(["a", "b"], Config(bocd=True)).to_state()
    assert on["config"]["bocd"] is True and "bocd_state" in on
    assert AdaptiveRanker.from_state(on)._bocd is not None and AdaptiveRanker.from_state(off)._bocd is None
