"""research.vol_sizing: vol targeting can only shrink a position; every house cap holds on random sweeps."""
from __future__ import annotations

import json
import math
import random

import numpy as np
import pandas as pd
import pytest

from research import vol_sizing as VS
from risk.position_sizer import size_position


def _check_caps(entry, stop, capital, open_risk, qty):
    risk = entry - stop
    assert qty >= 0 and isinstance(qty, int)
    assert qty * risk <= 0.01 * capital + 1e-6
    assert qty * entry <= 0.10 * capital + 1e-6
    assert open_risk + qty * risk <= 0.05 * capital + 1e-6 or qty == 0
    assert qty <= size_position(entry, stop, capital=capital, risk_pct=0.01)["qty"]


def test_random_sweep_never_breaks_a_cap():
    rng = random.Random(20261212)
    for _ in range(20_000):
        capital = rng.choice([1e4, 1e5, 1e6, 1e7, 3.3e7]) * rng.uniform(0.5, 2)
        entry = math.exp(rng.uniform(math.log(1), math.log(50_000)))
        stop = entry * (1 - rng.uniform(0.001, 0.5))
        vol = rng.choice([None, 0.0, float("nan"), rng.uniform(0.02, 3.0)])
        open_risk = rng.choice([0.0, rng.uniform(0, 0.06) * capital])
        tgt = rng.uniform(0.005, 0.5)
        out = VS.vol_target_qty(entry, stop, capital, vol, open_risk_rupees=open_risk, position_vol_target=tgt)
        _check_caps(entry, stop, capital, open_risk, out["qty"])
        if vol is None or not (isinstance(vol, float) and math.isfinite(vol) and vol > 0):
            assert out["qty"] == 0 and out["reason"] == "VOL_UNAVAILABLE"


def test_higher_volatility_never_gives_more_shares():
    rng = random.Random(7)
    for _ in range(2_000):
        entry = rng.uniform(10, 5000)
        stop = entry * (1 - rng.uniform(0.01, 0.2))
        vols = sorted(rng.uniform(0.05, 2.0) for _ in range(5))
        qs = [VS.vol_target_qty(entry, stop, 1e7, v)["qty"] for v in vols]
        assert qs == sorted(qs, reverse=True)


def test_calm_stock_is_capped_by_the_one_percent_rule_and_wild_stock_by_vol():
    calm = VS.vol_target_qty(100.0, 97.0, 1e7, 0.05)            # vol target alone would buy 80,000 shares
    assert calm["binding"] in ("risk_per_trade", "concentration", "production_sizer")
    assert calm["qty"] == size_position(100.0, 97.0, capital=1e7, risk_pct=0.01)["qty"]
    wild = VS.vol_target_qty(100.0, 97.0, 1e7, 1.5)
    assert wild["binding"] == "vol_target" and wild["qty"] == math.floor(1e7 * 0.04 / 1.5 / 100.0)


def test_full_open_book_leaves_no_room():
    out = VS.vol_target_qty(100.0, 95.0, 1e6, 0.3, open_risk_rupees=0.05 * 1e6)
    assert out["qty"] == 0 and out["reason"] == "CAP_LEAVES_NO_SHARE"


def test_a_looser_env_cannot_widen_the_house_caps(monkeypatch):
    import config
    monkeypatch.setattr(config.settings, "risk_per_trade_pct", 0.05, raising=False)
    monkeypatch.setattr(config.settings, "max_position_size_pct", 0.5, raising=False)
    out = VS.vol_target_qty(100.0, 99.0, 1e6, 0.01)
    _check_caps(100.0, 99.0, 1e6, 0.0, out["qty"])
    assert out["qty"] <= 1000                                     # 10% of 1e6 at 100


@pytest.mark.parametrize("bad", [(0, 0, 1e6), (100, 100, 1e6), (100, 110, 1e6), (100, 90, 0),
                                 (float("inf"), 90, 1e6), ("x", 90, 1e6)])
def test_invalid_plans_fail_closed(bad):
    assert VS.vol_target_qty(*bad, 0.3)["qty"] == 0


def test_realised_vol_needs_enough_finite_returns():
    idx = pd.bdate_range("2024-01-01", periods=100)
    rng = np.random.default_rng(0)
    c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 100))), index=idx)
    v = VS.realised_vol(c)
    assert v == pytest.approx(0.02 * math.sqrt(252), rel=0.3)
    assert VS.realised_vol(c.iloc[:30]) is None
    c2 = c.copy()
    c2.iloc[-50:] = np.nan
    assert VS.realised_vol(c2) is None


def test_fixture_cli_is_labelled(tmp_path):
    out = tmp_path / "vs.json"
    assert VS.main(["--fixture", "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["data_label"].startswith("FIXTURE") and rep["detections"] > 0
    assert sum(rep["binding_constraint_counts"].values()) > 0
