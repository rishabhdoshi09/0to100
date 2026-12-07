"""PR-2026-12-07-XS8 runner: frozen spec, Holm, and no look-ahead in any score (synthetic data only)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from research import xs_family as X


def test_spec_is_frozen():
    assert X.spec_sha256() == X.FROZEN_SHA256


def test_holm_step_down():
    h = X.holm({"a": 0.001, "b": 0.02, "c": 0.04}, 0.05)
    assert h == {"a": True, "b": True, "c": True}
    h = X.holm({"a": 0.001, "b": 0.03, "c": 0.04}, 0.05)
    assert h == {"a": True, "b": False, "c": False}


def _panel(T=330, N=130, seed=0):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0005, 0.02, (T, N))
    close = 100 * np.cumprod(1 + ret, axis=0)
    tv = rng.lognormal(3, 1, (T, N))
    return {"ret": ret, "close": close, "tv_cr": tv, "ok": np.ones((T, N), bool), "present": np.ones((T, N), bool),
            "dates": np.array(pd.bdate_range("2015-01-01", periods=T), dtype="datetime64[ns]"),
            "ents": np.array([f"S{i:03d}" for i in range(N)])}


def test_scores_use_only_past_data():
    P = _panel()
    base = X.compute_scores(P, {})["rows"]
    cut = P["dates"][300]
    Q = dict(P)
    Q["ret"] = P["ret"].copy()
    Q["ret"][301:] *= -3.0                       # change every session after the decision close
    Q["tv_cr"] = P["tv_cr"].copy()
    Q["tv_cr"][301:] *= 7.0
    alt = X.compute_scores(Q, {})["rows"]
    a = base[(base["date"] <= cut) & (base["score"] != "F8_REGIME_MOM")].sort_values(["score", "date", "symbol"])
    b = alt[(alt["date"] <= cut) & (alt["score"] != "F8_REGIME_MOM")].sort_values(["score", "date", "symbol"])
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_window_return_is_nan_across_a_bad_session():
    logr = np.log1p(np.array([[0.1], [0.1], [0.1], [0.1]]))
    cs = np.vstack([np.zeros((1, 1)), np.cumsum(logr, axis=0)])
    bad = np.array([[0], [1], [0], [0]])
    cb = np.vstack([np.zeros((1, 1), dtype=np.int64), np.cumsum(bad, axis=0)])
    assert np.isnan(X._window_ret(cs, cb, 0, 3)[0])        # sessions 1..3 include the bad session 1
    assert abs(X._window_ret(cs, cb, 1, 3)[0] - (1.1 ** 2 - 1)) < 1e-12
