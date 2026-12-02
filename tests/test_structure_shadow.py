"""Prospective structure shadow: exact cost accounting, non-overlapping formations, and the signal-vs-exposure
decomposition the D9 question needs. Synthetic."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research import allocation as al
from research.prospective import structure_shadow as SS

NAMES = [f"N{i}" for i in range(8)]


def _inp(n=20, stock=0.0, index=0.0, horizon=5, every=1, extra=None):
    sessions = list(pd.bdate_range("2027-01-04", periods=n))
    ret = pd.DataFrame(stock, index=sessions, columns=NAMES)
    if extra is not None:
        ret[NAMES[:5]] += extra
    books = {s: NAMES for i, s in enumerate(sessions) if i % every == 0}
    idx = pd.Series(index, index=sessions)
    return SS.Inputs(sessions=sessions, ret=ret, entry_ret=ret.copy(), index_ret=idx, index_entry_ret=idx.copy(),
                     books=books, horizon=horizon)


def test_non_overlapping_schedule():
    p = SS.schedule(_inp(n=20, horizon=5))
    assert [x["entry"] for x in p] == [1, 6, 11, 16] and [x["exit"] for x in p] == [5, 10, 15, 19]
    assert [x["complete"] for x in p] == [True, True, True, False]


def test_flat_market_costs_are_exact():
    out = {k: SS.simulate(_inp(n=7, horizon=5), k) for k in ("S0", "P", "CASH")}
    entry = 5 * 10_000 * SS.ACTIVE_RT / 2
    assert out["S0"]["nav"].iloc[0] == pytest.approx(al.ACCOUNT - entry)
    assert out["S0"]["nav"].iloc[4] == pytest.approx(al.ACCOUNT - 2 * entry)           # exited at session 5 close
    assert out["CASH"]["nav"].iloc[-1] == pytest.approx(al.ACCOUNT)
    p0 = al.ACCOUNT - al.ACCOUNT * al.ONE_WAY_COST_CORE
    assert out["P"]["nav"].iloc[0] == pytest.approx(p0)
    assert out["P"]["nav"].iloc[1] == pytest.approx(p0 * (1 - SS.CORE_TD / 252))


def test_a_signal_equal_to_the_index_is_worth_minus_its_extra_cost():
    c = SS.compare(_inp(n=30, stock=0.001, index=0.001, horizon=5))
    sv = c["structures"]["S0"]["signal_value_vs_exposure_matched"]
    # 5 round trips + 1 entry; active 45.6 bp vs the ETF's 2 x 14 bp on 50k: (5 x 88 + 44) / 1 lakh, less the
    # twin's tracking difference
    assert sv == pytest.approx(-(5 * 88 + 44) / al.ACCOUNT, abs=0.0003)
    assert c["structures"]["S0"]["exposure_value_vs_cash"] > 0


def test_a_real_edge_shows_as_signal_value_not_exposure():
    c = SS.compare(_inp(n=60, stock=0.0, index=0.0, horizon=5, extra=0.002))     # selected names +20 bp/day
    s = c["structures"]
    assert s["S0"]["signal_value_vs_exposure_matched"] > 0.04
    # flat market: exposure earned nothing and paid the ETF's costs (11 round trips + 1 entry on 50k)
    assert s["S0"]["exposure_value_vs_cash"] == pytest.approx(-(11 * 140 + 70) / al.ACCOUNT, abs=0.0003)
    assert s["S3"]["signal_value_vs_exposure_matched"] < s["S0"]["signal_value_vs_exposure_matched"]  # 3 slots
    assert s["S0R"]["turnover_annual"] > s["S0"]["turnover_annual"]              # re-based slots grow
    assert s["P"]["max_drawdown"] <= 0 and "cvar_5_daily" in s["S0"]


def test_missing_returns_are_held_flat_and_counted():
    inp = _inp(n=10, stock=0.001)
    inp.ret.loc[inp.sessions[3], "N0"] = np.nan
    r = SS.simulate(inp, "S0")
    assert r["flat_name_days"] == 1


def test_a_missing_index_bar_holds_the_core_flat_instead_of_truncating_it():
    """Review M7: NaN is truthy, so ``float(x or 0.0)`` let a missing reference bar through; every later core NAV
    became NaN and was dropped, so P, S2, S3 and their twins were reported over a 9-session window."""
    inp = _inp(n=40, stock=0.001, index=0.001)
    inp.index_ret.iloc[10] = np.nan
    runs = {k: SS.simulate(inp, k) for k in ("P", "S2", "S0")}
    assert len({len(r["nav"]) for r in runs.values()}) == 1 and len(runs["P"]["nav"]) == 39
    assert runs["P"]["missing_index_bars"] == 1 and runs["S0"]["missing_index_bars"] == 0
    assert np.isfinite(runs["P"]["nav"].iloc[-1])
    c = SS.compare(inp)
    assert c["status"] == "OK" and c["structures"]["P"]["missing_index_bars"] == 1
    assert "signal_value_vs_exposure_matched" in c["structures"]["S2"]
