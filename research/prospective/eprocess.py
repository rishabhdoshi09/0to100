"""Anytime-valid evidence across candidates, horizons and repeated looks: betting e-processes and e-BH.

Why: a p-value recomputed at every monthly look does not bound the error across looks, and a confidence
sequence with a variance plugged in from the same data loses its guarantee. Two tools that keep their
guarantees by construction:

1. **Betting e-process for a bounded mean** (Waudby-Smith & Ramdas 2023, "Estimating means of bounded random
   variables by betting"). Observations x_t in [-1, 1] (block means of rank ICs are bounded), null
   H0: E[x_t | past] <= 0. Wealth K_t = prod (1 + lambda_t x_t) with bets lambda_t in [0, 1/2] chosen from
   the PAST only (a predictable, GRAPA-style plug-in). Under H0, K is a nonnegative supermartingale, so by
   Ville's inequality P(sup_t K_t >= 1/alpha) <= alpha: valid however often, and whenever, it is looked at.
   Its value at any stopping time is an e-value.
2. **e-BH** (Wang & Ramdas 2022): with e-values e_1..e_m, reject the k* largest, k* = max{k : e_(k) >= m /
   (alpha k)}. Controls the false-discovery rate at alpha under ARBITRARY dependence (candidates and horizons
   share outcomes). ``e_bonferroni`` (reject e_j >= m / alpha) controls the family-wise error rate.

Assumption stated, not hidden: under the null, a block's mean IC has non-positive expectation given everything
observed before it. Alternate blocks (separated by a full horizon) make consecutive blocks' outcome windows
disjoint.
"""
from __future__ import annotations

import numpy as np

LAMBDA_MAX = 0.5


def alternate_block_means(x, block: int) -> np.ndarray:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    block = max(int(block), 1)
    return np.array([x[s:s + block].mean() for s in range(0, len(x) - block + 1, 2 * block)])


def betting_eprocess(x, *, prior_mean: float = 0.0, prior_var: float = 0.25, prior_n: float = 1.0) -> np.ndarray:
    """K_t for observations in [-1, 1] against H0: mean <= 0. Bets use only the past (with a weak prior)."""
    x = np.clip(np.asarray(x, dtype=float), -1.0, 1.0)
    K = np.empty(len(x))
    w, s1, s2, n = 1.0, prior_mean * prior_n, (prior_var + prior_mean ** 2) * prior_n, prior_n
    for t, v in enumerate(x):
        mu = s1 / n
        var = max(s2 / n - mu * mu, 1e-4)
        lam = min(LAMBDA_MAX, max(0.0, mu / (var + mu * mu)))      # predictable: from data before t
        w *= 1.0 + lam * v
        K[t] = w
        s1, s2, n = s1 + v, s2 + v * v, n + 1
    return K


def e_bh(evalues, alpha: float = 0.05) -> np.ndarray:
    """Rejection mask (input order). FDR <= alpha under arbitrary dependence."""
    e = np.asarray(evalues, dtype=float)
    m = len(e)
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(-e)
    ks = [k for k in range(1, m + 1) if e[order[k - 1]] >= m / (alpha * k)]
    rej = np.zeros(m, dtype=bool)
    if ks:
        rej[order[: max(ks)]] = True
    return rej


def e_bonferroni(evalues, alpha: float = 0.05) -> np.ndarray:
    """Rejection mask. Family-wise error <= alpha under arbitrary dependence."""
    e = np.asarray(evalues, dtype=float)
    return e >= len(e) / alpha


def evidence(ic_series: dict, horizons: dict, alpha: float = 0.05) -> dict:
    """``ic_series``: {(candidate, h): daily rank ICs in formation order}. One e-process per stream on its
    alternate-block means; e-BH and e-Bonferroni across every stream at this look."""
    keys = list(ic_series)
    out = {}
    ev = []
    for k in keys:
        bm = alternate_block_means(ic_series[k], horizons[k])
        K = betting_eprocess(bm) if len(bm) else np.array([1.0])
        out[k] = {"blocks": int(len(bm)), "e_value": float(K[-1]), "max_e": float(K.max())}
        ev.append(float(K[-1]))
    rbh, rbon = e_bh(ev, alpha), e_bonferroni(ev, alpha)
    for k, a, b in zip(keys, rbh, rbon):
        out[k].update({"e_bh_reject": bool(a), "e_bonferroni_reject": bool(b)})
    return {"streams": out, "alpha": alpha, "m": len(keys),
            "guarantee": "FDR <= alpha (e-BH) and FWER <= alpha (e-Bonferroni) across streams, at any look"}
