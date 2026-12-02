"""Known-answer tests: what each evidence method buys, and that none breaks error control."""
from __future__ import annotations

import numpy as np
import pytest

from research.prospective import evidence_methods as M


def test_eb_shrinkage_lowers_estimation_error_across_related_signals():
    rng = np.random.default_rng(0)
    mse_raw = mse_eb = 0.0
    for _ in range(300):
        theta = rng.normal(0.02, 0.01, 8)                        # 8 related signals in one theme
        se = np.full(8, 0.02)
        x = theta + rng.normal(0, se)
        r = M.eb_shrink(x, se)
        mse_raw += ((x - theta) ** 2).mean()
        mse_eb += ((r["posterior_mean"] - theta) ** 2).mean()
    assert mse_eb < 0.6 * mse_raw


def test_posterior_probability_respects_the_prior():
    weak = M.posterior_positive(0.01, 0.02, prior_mean=0.0, prior_sd=0.01, threshold=0.0)
    strong = M.posterior_positive(0.01, 0.002, prior_mean=0.0, prior_sd=0.01, threshold=0.0)
    assert 0.5 < weak["p_above"] < strong["p_above"] and strong["p_above"] > 0.99


def test_conditional_ic_detects_concentration_and_is_calibrated_without_it():
    rng = np.random.default_rng(1)
    fp = sum(M.conditional_ic_test(rng.normal(0.01, 0.1, 40), rng.normal(0.01, 0.1, 40))["p_two_sided"] < 0.05
             for _ in range(400))
    assert fp / 400 < 0.08
    r = M.conditional_ic_test(rng.normal(0.08, 0.1, 60), rng.normal(0.0, 0.1, 60))
    assert r["p_two_sided"] < 0.01 and r["difference"] > 0.04


def _formations(rng, n_form=40, n=300, b_info=0.0, b_copy=False):
    ys, fa, fb = [], [], []
    for _ in range(n_form):
        a_true = rng.normal(0, 1, n)
        b_true = rng.normal(0, 1, n)
        y = 0.1 * a_true + b_info * b_true + rng.normal(0, 1, n) + rng.normal(0, 0.5) * rng.normal(0, 1, n)
        fa.append(a_true)
        fb.append(a_true + rng.normal(0, 0.3, n) if b_copy else b_true)
        ys.append(y)
    return ys, fa, fb


def test_encompassing_separates_redundant_from_incremental_forecasts():
    rng = np.random.default_rng(2)
    fp = 0
    for _ in range(150):
        ys, fa, fb = _formations(rng, b_copy=True)
        fp += (M.encompassing_test(ys, fa, fb)["p_one_sided"] or 1) < 0.05
    assert fp / 150 < 0.10                                       # a noisy copy of A adds nothing
    ys, fa, fb = _formations(rng, b_info=0.1)
    assert M.encompassing_test(ys, fa, fb)["p_one_sided"] < 0.01


def test_score_portfolio_carries_the_same_information_as_the_ic():
    rng = np.random.default_rng(3)
    ys, fa, _ = _formations(rng, n_form=60)
    port = M.score_portfolio_returns(fa, ys)
    ic = np.array([np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(y)))[0, 1] for a, y in zip(fa, ys)])
    assert np.corrcoef(port, ic)[0, 1] > 0.8


def test_ridge_combination_weights_real_signals_and_ignores_noise_out_of_sample():
    rng = np.random.default_rng(4)
    X_hist, y_hist = [], []
    for _ in range(60):
        X = rng.normal(0, 1, (300, 4))
        y = 0.15 * X[:, 0] + 0.10 * X[:, 1] + rng.normal(0, 1, 300)
        X_hist.append(X)
        y_hist.append(y)
    w = M.ridge_combination(X_hist, y_hist, lam=5.0)
    assert w[0] > w[1] > max(abs(w[2]), abs(w[3]))
