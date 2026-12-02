"""Economic screen and multi-formation redundancy (features only)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.auto_research import costs as C
from research.prospective import candidate_screen as S
from research.prospective import redundancy as RD


def test_round_trip_cost_uses_the_repository_model_and_falls_with_slot_size():
    assert S.round_trip_cost(10_000) == pytest.approx(
        (C.buy_side_cost(10_000) + C.sell_side_cost(10_000)) / 10_000 + 0.0008)
    assert S.round_trip_cost(10_000) == pytest.approx(0.00456, abs=0.0002)     # the registered 45.6 bp
    assert S.round_trip_cost(10_000) > S.round_trip_cost(50_000) > S.round_trip_cost(100_000)


def test_verdicts():
    fast = S.Candidate("x", "t", "m", 0.02, "a", horizon=20, turnover_per_rebalance=1.0)
    assert S.screen(fast)["verdict"] == "REJECT_SPEED_LIMIT"
    hopeless = S.Candidate("y", "t", "m", 0.0005, "a", horizon=60)
    assert S.screen(hopeless)["verdict"] == "REJECT_NEGATIVE_NET"
    slow = S.Candidate("z", "t", "m", 0.01, "a", horizon=120, turnover_per_rebalance=0.5)
    r = S.screen(slow)
    assert r["verdict"] == "PASS" and r["net_per_formation"] == pytest.approx(r["gross_per_formation"] - r["cost_per_formation"])
    assert r["utilisation"] == pytest.approx(0.5) and r["downside_p5_excess"] < 0


def _world(n_days=300, n=200, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-01-01", periods=n_days)
    cols = [f"INE{i:06d}" for i in range(n)]
    vol = np.linspace(0.005, 0.04, n)
    ret = pd.DataFrame(rng.normal(0, 1, (n_days, n)) * vol, index=idx, columns=cols)
    turn = pd.DataFrame(5000.0, index=idx, columns=cols)
    ret.attrs["eq"] = pd.DataFrame(True, index=idx, columns=cols)
    return ret, turn


def test_low_volatility_is_persistent_and_its_book_is_ex_ante_quieter():
    ret, turn = _world()
    res = RD.study(ret, turn, every=5)
    lv = res["persistence"]["LR_low_volatility"]["lag_20"]
    assert lv["rank_autocorr"] > 0.8                                     # volatility ranks barely move
    risk = res["ex_ante_top5_risk"]["LR_low_volatility"]
    assert risk["top5_vol_60_median"] < risk["universe_vol_60_median"]
    assert res["note"].startswith("features only")


def test_identical_signals_are_flagged_redundant():
    ret, turn = _world(n_days=280)
    res = RD.study(ret, turn, every=5)
    pair = res["pairs"]["B1_momentum | R2_registered"]
    assert pair["dates"] >= 1 and pair["rho_mean"] > 0.95                # R2 = momentum when median momentum ~ 0
