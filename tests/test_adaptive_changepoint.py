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


def test_the_detector_is_on_by_default_and_its_settings_never_enter_the_saved_config(monkeypatch):
    on = AdaptiveRanker(["a", "b"], Config()).to_state()
    assert not {"bocd", "bocd_expected_run", "bocd_threshold"} & set(on["config"]) and "bocd_state" in on
    assert AdaptiveRanker.from_state(on)._bocd is not None
    legacy = dict(on)
    legacy.pop("bocd_state")
    assert AdaptiveRanker.from_state(legacy)._bocd is not None                 # an older state gains a fresh detector
    monkeypatch.setenv("QT_ADAPTIVE_BOCD", "0")
    off = AdaptiveRanker(["a", "b"], Config())
    assert off._bocd is None and "bocd_state" not in off.to_state()
