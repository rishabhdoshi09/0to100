"""H-TS-01 protocol tests on synthetic paths (TEST_FIXTURE, never evidence)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research import trend_exposure as TE


def _path(rets, start="2004-01-01"):
    idx = pd.bdate_range(start, periods=len(rets))
    return pd.Series(100 * np.cumprod(1 + np.asarray(rets)), index=idx)


def test_positions_never_use_information_after_the_signal_close():
    rng = np.random.default_rng(1)
    close = _path(rng.normal(0.0004, 0.01, 1500))
    pos = TE.daily_positions(close, 100)
    cut = 900
    altered = close.copy()
    altered.iloc[cut:] = altered.iloc[cut:] * np.exp(np.cumsum(rng.normal(0, 0.05, len(close) - cut)))
    pos2 = TE.daily_positions(altered, 100)
    # a position earning the return of session k is fixed by closes up to k-2
    assert pos.iloc[: cut + 2].equals(pos2.iloc[: cut + 2])


def test_switch_costs_are_charged_and_cash_earns_the_stated_rate():
    close = _path(np.r_[np.full(300, 0.002), np.full(300, -0.002), np.full(300, 0.002)])
    d = TE.strategy_daily(close, 100, cash_rate=0.0, cost=0.01)
    assert d["switch"].sum() >= 2
    out = d[d["pos"] == 0]
    assert (out["timed"][out["switch"] == 0] == 0).all()
    assert (d.loc[d["switch"] > 0, "timed"] <= d.loc[d["switch"] > 0, "pos"] * d.loc[d["switch"] > 0, "hold"] - 0.01 + 1e-12).all()


def test_trend_with_a_long_crash_cuts_drawdown():
    rng = np.random.default_rng(3)
    r = np.r_[rng.normal(0.0008, 0.009, 1200), rng.normal(-0.003, 0.02, 250), rng.normal(0.0008, 0.009, 1200)]
    rep = TE.describe(TE.weekly(TE.strategy_daily(_path(r), 200)), TE.strategy_daily(_path(r), 200))
    assert rep["timed"]["max_drawdown"] < rep["hold"]["max_drawdown"]


def test_pure_noise_is_not_a_pass():
    rng = np.random.default_rng(11)
    close = _path(rng.normal(0.0003, 0.012, 3900))
    close = close[close.index <= TE.LAST_DAY]
    rep = TE.evaluate(close, n_boot=300)
    assert all(v["status"] != "PASS" for v in rep["variants"].values())
    assert rep["prereg_sha256"] == TE.prereg_sha()


def test_reserve_boundary_is_refused():
    close = _path(np.full(6000, 0.0001), start="2003-01-01")
    assert close.index.max() >= pd.Timestamp("2025-11-01")
    with pytest.raises(ValueError, match="reserve boundary"):
        TE.evaluate(close, n_boot=10)
