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


def test_persistence_lags_are_exact_sessions_whatever_the_sampling():
    """Review L4: with every = 30 the old lag_5 stepped back 30 // 5 = 0 samples and compared a date with itself
    (rank_autocorr 1.0, nothing replaced). The lag is now exact sessions: the reported value equals the direct
    computation over every sampled date and the session 5 before it."""
    ret, turn = _world()
    rev = RD.study(ret, turn, every=30)["persistence"]["STR_reversal_20"]["lag_5"]
    ac, rep = [], []
    for i in range(RD.MIN_HISTORY + 20, len(ret), 30):
        if i - 5 < RD.MIN_HISTORY + 20:
            continue
        a, b = RD.scores_at(ret, turn, i - 5)["STR_reversal_20"], RD.scores_at(ret, turn, i)["STR_reversal_20"]
        c = a.dropna().index.intersection(b.dropna().index)
        ac.append(a[c].corr(b[c], method="spearman"))
        rep.append(1 - len(set(a[c].nlargest(5).index) & set(b[c].nlargest(5).index)) / 5)
    assert rev["lag_sessions"] == 5 and rev["pairs"] == len(ac) == 7
    assert rev["rank_autocorr"] == pytest.approx(np.mean(ac), abs=1e-12) and rev["rank_autocorr"] < 0.95
    assert rev["top5_replaced"] == pytest.approx(np.mean(rep), abs=1e-12) and rev["top5_replaced"] > 0


def test_concentration_multiplier_uses_the_anchors_own_sort():
    """Review L6: E[z | top q] = phi(Phi^-1(1 - q)) / q, and every anchor states its long-leg fraction (OSAP
    SignalDoc "LS Quantile" at 9f053398; IIMA 30/40/30). A decile anchor's multiplier is 2.75 / 1.755, not / 1.40."""
    assert S.e_z_top(0.2) == pytest.approx(1.400, abs=1e-3) and S.e_z_top(0.1) == pytest.approx(1.755, abs=1e-3)
    assert S.e_z_top(0.3) == pytest.approx(1.159, abs=1e-3)
    assert all(c.anchor_sort in (0.1, 0.2, 0.3) for c in S.CANDIDATES)
    by = {c.name: c for c in S.CANDIDATES}
    st = S.screen(by["STR 20-session reversal"])
    assert st["anchor_sort"] == 0.1 and st["concentration_multiplier"] == pytest.approx(2.75 / 1.755, abs=1e-3)
    assert S.screen(by["R2 momentum (registered)"])["concentration_multiplier"] == pytest.approx(2.75 / 1.159, abs=1e-3)
