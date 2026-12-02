"""Matched event study: known answers on synthetic panels with sector shocks."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.prospective import event_study as ES


def _panel(seed=0, n=300, T=400, sectors=8):
    rng = np.random.default_rng(seed)
    sec = rng.integers(0, sectors, n)
    f = rng.normal(0, 0.015, (T, sectors))
    beta = rng.normal(1, 0.3, n)
    m = rng.normal(0, 0.01, T)
    R = m[:, None] * beta[None, :] + f[:, sec] + rng.normal(0, 0.015, (T, n))
    idx = pd.bdate_range("2025-01-01", periods=T)
    cols = [f"N{i}" for i in range(n)]
    ret = pd.DataFrame(R, index=idx, columns=cols)
    onehot = pd.DataFrame(np.eye(sectors)[sec] * 3, index=cols, columns=[f"s{j}" for j in range(sectors)])
    expo = pd.concat([pd.Series(beta, index=cols, name="beta"), onehot], axis=1)
    return ret, ret.copy(), expo, sec, rng


def _events(rng, ret, sec, n_dates=60, per_date=3, sector_bias=True, drift=0.0, h=5):
    evs = []
    dates = rng.choice(np.arange(10, len(ret) - h - 2), n_dates, replace=False)
    for t in dates:
        pool = [i for i in range(ret.shape[1]) if (sec[i] == 0 if sector_bias else True)]
        for i in rng.choice(pool, per_date, replace=False):
            evs.append((ret.index[t], ret.columns[i]))
            if drift:                                  # exactly over the measured window t+2 .. t+h
                ret.iloc[t + 2: t + h + 1, i] += drift / (h - 1)
    return evs


def test_null_is_calibrated_with_date_clustering():
    fp, n = 0, 120
    for s in range(n):
        ret, entry, expo, sec, rng = _panel(seed=s, T=250)
        evs = _events(rng, ret, sec, n_dates=30)
        r = ES.study(evs, ret, entry, lambda t: expo, h=5, round_trip=0.0, event_spread=0.0)
        fp += r["matched"]["p_one_sided"] < 0.05
    assert fp / n < 0.10


def test_matching_removes_sector_shocks_and_a_planted_drift_is_found_net_of_costs():
    ret, entry, expo, sec, rng = _panel(seed=3)
    evs = _events(rng, ret, sec, n_dates=80, drift=0.03)
    r = ES.study(evs, ret, entry, lambda t: expo, h=5)
    assert r["matched"]["sd"] < r["vs_market"]["sd"]                  # matching cuts the variance
    assert r["matched"]["mean_net"] > 0.015 and r["matched"]["p_one_sided"] < 0.01
    assert r["matched"]["mean_net"] == pytest.approx(0.03 - 0.00456 - 0.002, abs=0.01)
    assert r["matched"]["anytime_reject"]


def test_costs_can_turn_a_real_small_effect_negative():
    ret, entry, expo, sec, rng = _panel(seed=5)
    evs = _events(rng, ret, sec, n_dates=80, drift=0.004)
    r = ES.study(evs, ret, entry, lambda t: expo, h=5)
    assert r["matched"]["mean_net"] < 0.002                             # 0.4% gross vs 0.66% cost


def test_events_needed():
    assert ES.events_needed(0.01, 0.03) == 56 and ES.events_needed(0.0, 0.03) > 10 ** 8
