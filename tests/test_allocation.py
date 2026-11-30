"""research.allocation: slot arithmetic stays the approved limits; composite NAV adds up."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research import allocation as al


def test_sleeve_keeps_ten_thousand_rupee_slots_and_one_thousand_risk():
    r = al.sleeve_rules(50_000, 5)
    assert r.max_position_rupees == pytest.approx(10_000)      # fixed rupees, whatever the sleeve's equity
    assert r.max_positions == 5 and r.capital == 50_000
    with pytest.raises(ValueError):
        al.sleeve_rules(0, 5)


def test_core_nav_charges_entry_and_tracking_difference():
    idx = pd.bdate_range("2020-01-01", periods=253)
    flat = pd.Series(0.0, index=idx)
    nav = al.core_nav(flat, 50_000, td_per_year=0.0021)
    assert nav.iloc[0] == pytest.approx(50_000 * (1 - al.ONE_WAY_COST_CORE) * (1 - 0.0021 / 252))
    assert nav.iloc[-1] / nav.iloc[0] == pytest.approx((1 - 0.0021 / 252) ** 252, rel=1e-9)


def test_composite_is_core_plus_active_plus_cash():
    idx = pd.bdate_range("2020-01-01", periods=5)
    core = pd.Series([50_000, 50_500, 51_000, 50_800, 51_200.0], index=idx)
    active = pd.Series([40_000, 40_100, 39_900, 40_300, 40_600.0], index=idx)
    tot = al.composite(core, active, 10_000, idx)
    assert tot.tolist() == pytest.approx([100_000, 100_600, 100_900, 101_100, 101_800])
    m = al.metrics(tot, pd.Series(0.0, index=idx))
    assert m["max_drawdown"] <= 0 and m["excess_annual"] > 0


# ---------------------------------------------------------------- review QT-C5 (cycle 5)
def test_sleeve_caps_hold_after_a_gain():
    """QT-C5-10: slots stay Rs 10k when the sleeve's equity has grown."""
    from research import execution_sim as es

    d0, d1, d2 = pd.bdate_range("2020-01-01", periods=3)
    bars = pd.DataFrame([(d0, "A", 100, 100, 100), (d1, "A", 100, 100, 140),
                         (d2, "A", 140, 140, 140), (d2, "B", 100, 100, 100)],
                        columns=["date", "symbol", "open", "low", "close"])
    returns = bars[["date", "symbol"]].assign(factor=1.0, dividend=0.0, status="OK")
    scores = pd.DataFrame([(d0, "A", 1.0), (d1, "B", 1.0)], columns=["date", "symbol", "value"])
    rules = al.sleeve_rules(50_000, 2, es.BookRules(rebalance_every=1))
    buy = es.simulate_book(scores, bars, returns, rules).trades.query("symbol == 'B' and side == 'BUY'").iloc[0]
    assert buy.shares * buy.price <= 10_000


def test_share_of_years_behind_uses_compounded_leg_returns():
    """QT-C5-10: compare each year's compounded returns, not compounded daily differences."""
    days = pd.bdate_range("2020-01-01", periods=3)
    nav = pd.Series([100.0, 100.0, 100.0], index=days)
    benchmark = pd.Series([0.50, -0.40], index=days[1:])
    assert al.metrics(nav, benchmark)["share_of_years_behind_benchmark"] == 0.0


def test_downside_and_utilisation_reports_every_benchmark():
    idx = pd.bdate_range("2020-01-01", periods=300)
    nav = pd.Series(np.linspace(100_000, 90_000, 300), index=idx)
    inv = pd.Series(45_000.0, index=idx)
    out = al.downside_and_utilisation(nav, inv, {"cash": pd.Series(0.0, index=idx),
                                                 "nifty50": pd.Series(0.0005, index=idx)})
    assert out["worst_12m_return"] < 0 and out["max_drawdown"] < 0
    assert 0.45 <= out["mean_invested_share"] <= 0.51
    assert set(k for k in out if k.startswith("vs_")) == {"vs_cash", "vs_nifty50"}
