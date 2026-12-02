"""Statistically defensible ways to learn more from the same prospective observations.

Each method states what it buys; none weakens an error rate.

| Function | Buys | Does not buy |
| --- | --- | --- |
| ``eb_shrink`` hierarchical empirical Bayes across related signals (normal-normal, method-of-moments tau^2) | lower mean-squared error of each signal's estimated mean IC by borrowing strength within a theme (JKP's hierarchical idea) | a faster test of any single signal |
| ``posterior_positive`` Bayesian shrinkage with a stated prior (e.g. the economic screen's prior IC) | the probability, under that prior, that a signal's IC exceeds its break-even | evidence independent of the prior |
| ``conditional_ic_test`` IC under condition A minus IC under condition B, calibrated | whether information is concentrated (liquidity, regime, sector), which can raise the economic payoff by trading only there | anything without enough formations in each condition |
| ``encompassing_test`` Fama-MacBeth slope of outcomes on forecast B given forecast A | whether B adds information beyond A (redundancy measured on outcomes, not only on scores) | — |
| ``score_portfolio_returns`` continuous score-weighted (z-scored, demeaned) portfolio return | an economically interpretable return equivalent of the IC | more power than the IC (it is the same information) |
| ``ridge_combination`` cross-sectional ridge of outcomes on several scores, shrunk toward equal weights, fit only on past formations | out-of-sample combination weights | a claim of diversification before each component is evidenced |
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def eb_shrink(means, ses) -> dict:
    """Normal-normal empirical Bayes: theta_j ~ N(mu, tau^2), x_j ~ N(theta_j, se_j^2)."""
    x, s2 = np.asarray(means, float), np.asarray(ses, float) ** 2
    w = 1 / s2
    mu = float((w * x).sum() / w.sum())
    tau2 = max(0.0, float(np.var(x, ddof=1) - s2.mean())) if len(x) > 1 else 0.0
    B = tau2 / (tau2 + s2)
    post = mu + B * (x - mu)
    post_sd = np.sqrt(B * s2)
    return {"prior_mean": mu, "tau2": tau2, "posterior_mean": post, "posterior_sd": post_sd, "shrinkage": 1 - B}


def posterior_positive(mean: float, se: float, prior_mean: float, prior_sd: float, threshold: float = 0.0) -> dict:
    """Conjugate normal update; P(theta > threshold | data, prior)."""
    v = 1 / (1 / prior_sd ** 2 + 1 / se ** 2)
    m = v * (prior_mean / prior_sd ** 2 + mean / se ** 2)
    return {"posterior_mean": m, "posterior_sd": math.sqrt(v),
            "p_above": float(1 - stats.norm.cdf((threshold - m) / math.sqrt(v)))}


def conditional_ic_test(ic_a, ic_b) -> dict:
    """Welch t on independent per-formation ICs (use non-overlapping formations, or alternate-block means)."""
    a, b = np.asarray(ic_a, float), np.asarray(ic_b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return {"n_a": len(a), "n_b": len(b), "p_two_sided": None}
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return {"n_a": len(a), "n_b": len(b), "difference": float(a.mean() - b.mean()), "t": float(t),
            "p_two_sided": float(p)}


def _z(x):
    x = pd.Series(x).rank(pct=True)
    return ((x - x.mean()) / x.std()).to_numpy()


def encompassing_test(outcomes: list, f_a: list, f_b: list) -> dict:
    """Per (non-overlapping) formation: OLS of ranked outcome on [z(A), z(B)]; Fama-MacBeth t on B's slope.
    B 'encompassed' by A if its slope is not positive."""
    slopes = []
    for y, a, b in zip(outcomes, f_a, f_b):
        y, a, b = np.asarray(y, float), np.asarray(a, float), np.asarray(b, float)
        ok = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 30:
            continue
        X = np.column_stack([np.ones(ok.sum()), _z(a[ok]), _z(b[ok])])
        coef = np.linalg.lstsq(X, _z(y[ok]), rcond=None)[0]
        slopes.append(coef[2])
    s = np.array(slopes)
    if len(s) < 3:
        return {"formations": len(s), "p_one_sided": None}
    t = float(s.mean() / (s.std(ddof=1) / math.sqrt(len(s))))
    return {"formations": len(s), "slope_b_given_a": float(s.mean()), "t": t,
            "p_one_sided": float(1 - stats.t.cdf(t, len(s) - 1))}


def score_portfolio_returns(scores: list, outcomes: list) -> np.ndarray:
    """Return of a demeaned, unit-gross z-score-weighted portfolio per formation."""
    out = []
    for sc, y in zip(scores, outcomes):
        sc, y = np.asarray(sc, float), np.asarray(y, float)
        ok = np.isfinite(sc) & np.isfinite(y)
        z = _z(sc[ok])
        w = z / np.abs(z).sum()
        out.append(float(w @ y[ok]))
    return np.array(out)


def ridge_combination(X_hist: list, y_hist: list, lam: float = 10.0) -> np.ndarray:
    """Pooled cross-sectional ridge of z(outcome) on z(scores) over PAST formations, shrunk toward equal
    weights: argmin ||y - Xw||^2 + lam ||w - w_eq||^2 (each formation's rows equally weighted)."""
    k = np.asarray(X_hist[0]).shape[1]
    w_eq = np.full(k, 1.0 / k)
    A = lam * np.eye(k)
    c = lam * w_eq
    for X, y in zip(X_hist, y_hist):
        X, y = np.asarray(X, float), np.asarray(y, float)
        ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        Z = np.column_stack([_z(X[ok, j]) for j in range(k)]) / math.sqrt(ok.sum())
        yz = _z(y[ok]) / math.sqrt(ok.sum())
        A += Z.T @ Z
        c += Z.T @ yz
    return np.linalg.solve(A, c)
