"""H-XS-E3-01 protocol tests on synthetic panels (TEST_FIXTURE)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from research import xs_rank as XS


def _panel(T=700, N=160, seed=0, planted=0.0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2016-01-01", periods=T)
    quality = rng.normal(0, 1, N)
    r = rng.normal(0.0003, 0.015, (T, N)) + planted * quality[None, :] * 0.001
    c = pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=idx, columns=[f"S{j}" for j in range(N)])
    o = c.shift(1).fillna(c) * (1 + rng.normal(0, 0.001, (T, N)))
    h, v = c * 1.01, pd.DataFrame(1e6, index=idx, columns=c.columns)
    return o, h, c, v


def test_features_at_a_decision_ignore_future_bars():
    o, h, c, v = _panel()
    F1 = XS.features(o, h, c, v)
    c2 = c.copy()
    c2.iloc[500:] *= 2.5
    F2 = XS.features(o, h, c2, v)
    for k in XS.FEATURES:
        pd.testing.assert_series_equal(F1[k].iloc[499], F2[k].iloc[499], check_names=False)


def test_unreversed_jump_is_flagged_but_a_spike_is_not():
    idx = pd.bdate_range("2020-01-01", periods=20)
    c = pd.DataFrame({"SPLIT": [100.0] * 10 + [50.0] * 10, "SPIKE": [100.0] * 10 + [160.0] + [100.0] * 9}, index=idx)
    f = XS.ca_flags(c)
    assert f["SPLIT"].sum() == 1 and f["SPIKE"].sum() == 0


def test_planted_persistent_drift_is_ranked_and_shuffle_is_not():
    o, h, c, v = _panel(T=900, planted=2.0, seed=3)
    rows = XS.build_rows(o, h, c, v)
    good = XS.portfolio(rows, XS.scores(rows, "M1"))
    shuf = XS.portfolio(rows, XS.scores(rows, "SHUFFLED"))
    assert good["ic"].mean() > 0.05
    assert abs(shuf["ic"].mean()) < 0.05
    assert (good["top"] - good["ew"]).mean() > (shuf["top"] - shuf["ew"]).mean()


def test_labels_use_next_open_entry_and_turnover_costs():
    o, h, c, v = _panel(T=600)
    rows = XS.build_rows(o, h, c, v)
    r0 = rows.iloc[0]
    i, s = int(r0["i"]), r0["symbol"]
    assert abs(r0["ret"] - (o[s].iloc[i + 1 + XS.HOLD] / o[s].iloc[i + 1] - 1)) < 1e-12
    p = XS.portfolio(rows, XS.scores(rows, "M1"))
    assert p["turnover"].iloc[0] == 1.0 and (p["turnover"] <= 2.0).all()
