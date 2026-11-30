"""research.allocation: slot arithmetic stays the approved limits; composite NAV adds up."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research import allocation as al


def test_sleeve_keeps_ten_thousand_rupee_slots_and_one_thousand_risk():
    r = al.sleeve_rules(50_000, 5)
    assert r.capital * r.max_weight == pytest.approx(10_000)
    assert r.capital * r.risk_per_trade == pytest.approx(1_000)
    assert r.max_positions == 5
    full = al.sleeve_rules(100_000, 5)                    # the approved book itself
    assert (full.max_weight, full.risk_per_trade) == (pytest.approx(0.10), pytest.approx(0.01))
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
