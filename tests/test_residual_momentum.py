"""research.residual_momentum: definition, point-in-time, minimum history, FIXTURE labelling."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from research import residual_momentum as RM

N = 800
IDX = pd.bdate_range("2022-01-03", periods=N)


def _series(logret: np.ndarray, start: float = 100.0) -> pd.Series:
    return pd.Series(start * np.exp(np.concatenate([[0.0], np.cumsum(logret[1:])])), index=IDX)


@pytest.fixture()
def market():
    rng = np.random.default_rng(1)
    return rng.normal(0.0003, 0.01, N)


def test_pure_beta_stock_scores_near_zero_and_beta_is_recovered(market):
    rng = np.random.default_rng(2)
    stock = 1.5 * market + rng.normal(0, 0.01, N)
    r = RM.residual_momentum(_series(stock), _series(market), IDX[-1])
    assert r["status"] == RM.OK
    assert r["beta"] == pytest.approx(1.5, abs=0.15)
    # pure noise residuals: score / sqrt(n_form) is ~ N(0, 1); a 3-sigma bound
    assert abs(r["score"]) / np.sqrt(r["n_form"]) < 3


def test_positive_idiosyncratic_drift_in_the_score_window_scores_high(market):
    rng = np.random.default_rng(3)
    drift = np.zeros(N)
    drift[N - RM.FORMATION:N - RM.SKIP] = 0.004            # residual trend only inside the 12-1 window
    up = 1.0 * market + rng.normal(0, 0.01, N) + drift
    down = 1.0 * market + rng.normal(0, 0.01, N) - drift
    ru = RM.residual_momentum(_series(up), _series(market), IDX[-1])
    rd = RM.residual_momentum(_series(down), _series(market), IDX[-1])
    z = lambda r: r["score"] / np.sqrt(r["n_form"])
    assert z(ru) > 4 and z(rd) < -4


def test_market_rally_alone_does_not_create_residual_momentum(market):
    """A high-beta stock in a rising market has total-return momentum but no residual momentum."""
    rng = np.random.default_rng(4)
    m = market.copy()
    m[N - RM.FORMATION:] += 0.003                          # strong market rally in the formation window
    stock = 2.0 * m + rng.normal(0, 0.01, N)
    s, ms = _series(stock), _series(m)
    total_12_1 = s.iloc[-RM.SKIP - 1] / s.iloc[-RM.FORMATION - 1] - 1
    r = RM.residual_momentum(s, ms, IDX[-1])
    assert total_12_1 > 0.5
    assert abs(r["score"]) / np.sqrt(r["n_form"]) < 3


def test_point_in_time_future_bars_cannot_change_the_score(market):
    rng = np.random.default_rng(5)
    stock = market + rng.normal(0, 0.01, N)
    s, m = _series(stock), _series(market)
    as_of = IDX[700]
    base = RM.residual_momentum(s, m, as_of)
    s2, m2 = s.copy(), m.copy()
    s2.iloc[701:] *= 10.0                                  # poison everything after as_of
    m2.iloc[701:] *= 0.1
    assert RM.residual_momentum(s2, m2, as_of) == base
    # the last SKIP sessions before as_of are also unused
    s3 = s.copy()
    s3.iloc[700 - RM.SKIP + 1:701] *= 3.0
    assert RM.residual_momentum(s3, m, as_of)["score"] == pytest.approx(base["score"])


def test_minimum_history_and_gaps_are_insufficient_never_imputed(market):
    short = _series(market).iloc[:RM.EST_WINDOW]           # fewer than est_window + skip returns
    assert RM.residual_momentum(short, _series(market), short.index[-1])["status"] == RM.INSUFFICIENT_HISTORY
    s = _series(market * 1.1)
    s.iloc[N - 200:N - 150] = np.nan                       # 50 missing sessions inside the score window
    r = RM.residual_momentum(s, _series(market), IDX[-1])
    assert r["status"] == RM.INSUFFICIENT_HISTORY and r["score"] is None


def test_constant_benchmark_is_degenerate(market):
    flat = pd.Series(100.0, index=IDX)
    assert RM.residual_momentum(_series(market), flat, IDX[-1])["status"] == RM.DEGENERATE


def test_rank_universe_and_fixture_cli(tmp_path):
    out = tmp_path / "rm.json"
    assert RM.main(["--fixture", "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["data_label"].startswith("FIXTURE")
    assert rep["scored"] > 0 and rep["scored"] <= rep["universe"]
    scores = [r["score"] for r in rep["scores"]]
    assert scores == sorted(scores, reverse=True)
    assert all(0 < r["pct_rank"] <= 1 for r in rep["scores"])


def test_invalid_windows_raise(market):
    with pytest.raises(ValueError):
        RM.residual_momentum(_series(market), _series(market), IDX[-1], formation=10, skip=21)
