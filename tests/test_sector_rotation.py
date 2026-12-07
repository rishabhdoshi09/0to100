"""H-SR-01 protocol tests on synthetic sector paths (TEST_FIXTURE, never evidence)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from research import sector_rotation as SR


def _panel(T=4000, n=8, seed=0, persistent=False):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2004-01-01", periods=T)
    idx = idx[idx <= SR.LAST_DAY]
    drift = rng.normal(0, 0.0006, n)
    cols = {}
    for j in range(n):
        mu = np.full(len(idx), 0.0003)
        if persistent:  # regime-persistent sector drifts that momentum should pick up
            mu = 0.0003 + np.repeat(rng.normal(0, 0.0015, len(idx) // 250 + 1), 250)[: len(idx)]
        cols[f"S{j}"] = 100 * np.cumprod(1 + mu + drift[j] * 0 + rng.normal(0, 0.012, len(idx)))
    return pd.DataFrame(cols, index=idx)


def test_no_lookahead_rotation_returns_unchanged_by_future_prices():
    c = _panel(T=1500)
    b1 = SR.books(c, 6)
    c2 = c.copy()
    cut = c.index[1000]
    c2.loc[c2.index > cut] *= 3.0 ** np.linspace(0, 1, int((c2.index > cut).sum()))[:, None]
    b2 = SR.books(c2, 6)
    upto = b1.index[b1.index <= cut]
    pd.testing.assert_frame_equal(b1.loc[upto], b2.loc[upto])


def test_noise_sectors_do_not_pass():
    rep = SR.evaluate(_panel(seed=4), n_boot=300)
    assert all(v["status"] != "PASS" for v in rep["variants"].values())


def test_too_few_sectors_is_blocked():
    rep = SR.evaluate(_panel(n=4), n_boot=50)
    assert rep["status"] == "BLOCKED"


def test_costs_reduce_rotation_returns(monkeypatch):
    c = _panel(T=1200)
    gross = SR.books(c, 3)
    monkeypatch.setattr(SR, "COST", 0.05)
    net = SR.books(c, 3)
    assert net["rot"].sum() < gross["rot"].sum()
