"""Which research design extracts the most information from the same prospective observations? (simulation)

Calibrated to the REAL cross-section (the betas and volatilities of the 739 eligible names on the 1 Dec freeze:
features only, no outcome), with a market factor and cluster factors that make cross-sectional ICs noisy the
way real markets do. A signal with a known information coefficient is planted; every design is run on the same
simulated paths, and each reports (a) power: the share of paths on which it detects the signal at its own
error rate, and (b) its false-positive rate when the IC is zero.

Designs (each a one-sided 5% test unless stated):

| Key | Design | What it measures |
| --- | --- | --- |
| BOOK5_REGISTERED | the registered 5-name book over non-overlapping formations, block-bootstrap lower bound > 0 of beta-adjusted excess | executable profit of the 5-name rule |
| BOOK5_MATCHED | the same 5 names minus 5 matched non-selected names (nearest beta and volatility), non-overlapping | selection with exposures removed |
| QUINTILE_LS | top minus bottom quintile, non-overlapping | ranking information (long-short) |
| QUINTILE_LONG | top quintile minus the universe, non-overlapping | long-side information |
| IC_NONOVERLAP | mean cross-sectional rank IC over non-overlapping formations | ranking information |
| IC_DAILY_HAC | mean rank IC over EVERY daily formation, Newey-West with h lags | ranking information, overlap-aware |
| IC_SEQUENTIAL | an always-valid normal-mixture confidence sequence on the daily IC stream (Howard et al. 2021), checked every session: error controlled at 5% however often it is looked at | ranking information, monitored continuously |

The conclusion is a design recommendation, not evidence about any candidate.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

Z95 = 1.6448536269514722


def _rank(x: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(x, axis=-1), axis=-1).astype(float)


def _spearman_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ra, rb = _rank(a), _rank(b)
    ra -= ra.mean(axis=1, keepdims=True)
    rb -= rb.mean(axis=1, keepdims=True)
    return (ra * rb).sum(axis=1) / np.sqrt((ra ** 2).sum(axis=1) * (rb ** 2).sum(axis=1))


def _newey_west_t(x: np.ndarray, lags: int) -> float:
    x = x - 0.0
    n = len(x)
    m = x.mean()
    e = x - m
    s = (e @ e) / n
    for l in range(1, min(lags, n - 1) + 1):
        w = 1 - l / (lags + 1)
        s += 2 * w * (e[l:] @ e[:-l]) / n
    return m / math.sqrt(max(s, 1e-18) / n)


def _block_lb(x: np.ndarray, rng, reps: int = 400) -> float:
    n = len(x)
    if n < 3:
        return -math.inf
    means = [x[rng.integers(0, n, n)].mean() for _ in range(reps)]
    return float(np.quantile(means, 0.05))


def _mixture_cs_reject(x: np.ndarray, sigma: float, rho: float = 1.0, alpha: float = 0.05) -> bool:
    """Robbins' normal-mixture boundary for sub-Gaussian sums: reject 'mean <= 0' as soon as
    S_t > sqrt((t*sigma^2 + rho^2)... ) (two-sided form used one-sided: conservative)."""
    s = np.cumsum(x)
    t = np.arange(1, len(x) + 1)
    v = t * sigma ** 2
    bound = np.sqrt((v + rho ** 2) * (2 * np.log(1 / alpha) + np.log((v + rho ** 2) / rho ** 2)))
    return bool(np.any(s > bound))


def simulate(betas: np.ndarray, vols: np.ndarray, *, ic: float, years: float, h: int = 60, reps: int = 100,
             score_persistence_20: float = 0.9, clusters: int = 10, cluster_vol: float = 0.006,
             market_vol: float = 0.010, score_factor_corr: float = 0.5, seed: int = 0) -> dict:
    """Detection rates of every design at ``years`` of daily sessions, for a planted rank IC ``ic`` at h."""
    rng = np.random.default_rng(seed)
    n = len(betas)
    burn = 252                                   # a year of past returns for estimated (PCA) loadings
    T = int(252 * years) + h + burn
    idio = np.sqrt(np.maximum(vols ** 2 - (betas * market_vol) ** 2 - cluster_vol ** 2 * 0.5, (0.3 * vols) ** 2))
    phi = score_persistence_20 ** (1 / 20)
    hits = {k: 0 for k in ("BOOK5_REGISTERED", "BOOK5_MATCHED", "QUINTILE_LS", "QUINTILE_LONG", "IC_NONOVERLAP",
                           "IC_DAILY_HAC", "IC_DAILY_BLOCKBOOT", "IC_BLOCKMEANS", "IC_SEQUENTIAL",
                           "IC_NEUTRAL_BETA", "IC_NEUTRAL_ORACLE", "IC_NEUTRAL_PCA")}
    ic_daily_sd = []
    for rep in range(reps):
        load = rng.normal(0, 1, (n, clusters))
        # scores load on factor exposures (as real signals do): factor shocks then move the whole cross-section's IC
        expo = load @ rng.normal(0, 1, clusters)
        expo = (expo - expo.mean()) / expo.std()
        c = score_factor_corr
        u = rng.normal(0, 1, n)
        Z = np.empty((T, n))
        for t in range(T):
            u = phi * u + math.sqrt(1 - phi ** 2) * rng.normal(0, 1, n)
            Z[t] = c * expo + math.sqrt(1 - c * c) * u
        m = rng.normal(0, market_vol, T)
        f = rng.normal(0, cluster_vol, (T, clusters))
        R = m[:, None] * betas[None, :] + f @ load.T / math.sqrt(clusters) + rng.normal(0, 1, (T, n)) * idio[None, :]
        # plant the signal: the h-session forward return gets ic * dispersion * z of the formation day, spread daily
        disp_h = math.sqrt(h) * float(np.median(vols))
        R[1:] += (ic * disp_h / h) * Z[:-1]
        C = np.vstack([np.zeros(n), np.cumsum(R, axis=0)])
        fwd = C[h + 1:] - C[1:-h]                       # forward h-session return from each formation day
        Zf = Z[: len(fwd)]
        past_R = R
        fwd, Zf = fwd[burn:], Zf[burn:]                  # formations only after a year of history
        basket = fwd.mean(axis=1)
        ics = _spearman_rows(Zf, fwd)
        ic_daily_sd.append(float(ics.std()))
        nonover = np.arange(0, len(fwd), h)
        top5 = np.argsort(-Zf, axis=1)[:, :5]
        order = np.argsort(Zf, axis=1)
        q = n // 5
        book = np.take_along_axis(fwd, top5, axis=1).mean(axis=1)
        beta5 = betas[top5].mean(axis=1)
        excess = book - beta5 * basket - 0.00456
        # matched: for each selected name, the non-selected name nearest in (beta, vol) z-space
        feat = np.column_stack([(betas - betas.mean()) / betas.std(), (vols - vols.mean()) / vols.std()])
        matched = []
        for t in nonover:
            sel = set(top5[t])
            pool = np.array([i for i in order[t][: n - 5] if i not in sel])
            d = ((feat[top5[t]][:, None, :] - feat[pool][None, :, :]) ** 2).sum(axis=2)
            match = pool[np.argmin(d, axis=1)]
            matched.append(fwd[t, top5[t]].mean() - fwd[t, match].mean())
        matched = np.array(matched)
        qls = np.take_along_axis(fwd, order[:, -q:], axis=1).mean(axis=1) - \
            np.take_along_axis(fwd, order[:, :q], axis=1).mean(axis=1)
        qlong = np.take_along_axis(fwd, order[:, -q:], axis=1).mean(axis=1) - basket
        hits["BOOK5_REGISTERED"] += _block_lb(excess[nonover], rng) > 0
        hits["BOOK5_MATCHED"] += _block_lb(matched, rng) > 0
        for key, series in (("QUINTILE_LS", qls[nonover]), ("QUINTILE_LONG", qlong[nonover]),
                            ("IC_NONOVERLAP", ics[nonover])):
            tt = series.mean() / (series.std(ddof=1) / math.sqrt(len(series))) if len(series) > 2 else 0
            hits[key] += tt > stats.t.ppf(0.95, max(len(series) - 1, 1))
        hits["IC_DAILY_HAC"] += _newey_west_t(ics, lags=h) > Z95
        # the diagnostics' current method: stationary block bootstrap of the daily IC series, block = h
        from research import harness
        bb = harness.block_bootstrap_mean_ci(ics, n_boot=500, block=float(h), seed=int(rng.integers(1 << 30)),
                                             alpha=0.10)
        hits["IC_DAILY_BLOCKBOOT"] += (bb.get("ci_lower") or -1) > 0
        # calibrated alternative: mean daily IC within each non-overlapping h-block, t-test across blocks
        bm = ics[: (len(ics) // h) * h].reshape(-1, h).mean(axis=1)
        if len(bm) > 2:
            tt = bm.mean() / (bm.std(ddof=1) / math.sqrt(len(bm)))
            hits["IC_BLOCKMEANS"] += tt > stats.t.ppf(0.95, len(bm) - 1)
        # sequential: per non-overlapping block of h days the mean IC is ~independent; monitor those block means
        blocks = ics[: (len(ics) // h) * h].reshape(-1, h).mean(axis=1)
        # outcome neutralisation: residualise forward returns on exposures before ranking (non-overlapping t-test)
        designs = [("IC_NEUTRAL_BETA", betas[:, None]), ("IC_NEUTRAL_ORACLE", np.column_stack([betas, load]))]
        for key, X in designs:
            A = np.column_stack([np.ones(n), X])
            P_ = A @ np.linalg.pinv(A)
            res = fwd[nonover] - fwd[nonover] @ P_.T
            icn = _spearman_rows(Zf[nonover], res)
            if len(icn) > 2:
                tt = icn.mean() / (icn.std(ddof=1) / math.sqrt(len(icn)))
                hits[key] += tt > stats.t.ppf(0.95, len(icn) - 1)
        # observable alternative: statistical sectors = top principal components of the trailing 252 sessions'
        # daily returns BEFORE each formation (past prices only), refreshed at every non-overlapping formation
        icp = []
        for t in nonover:
            W = past_R[t: t + burn]                         # the 252 sessions before formation t (index shift)
            W = W - W.mean(axis=0)
            U, S_, Vt = np.linalg.svd(W, full_matrices=False)
            Lp = Vt[:clusters].T
            A = np.column_stack([np.ones(n), betas, Lp])
            res = fwd[t] - A @ np.linalg.lstsq(A, fwd[t], rcond=None)[0]
            icp.append(_spearman_rows(Zf[t][None, :], res[None, :])[0])
        icp = np.array(icp)
        if len(icp) > 2:
            tt = icp.mean() / (icp.std(ddof=1) / math.sqrt(len(icp)))
            hits["IC_NEUTRAL_PCA"] += tt > stats.t.ppf(0.95, len(icp) - 1)
        hits["IC_SEQUENTIAL"] += _mixture_cs_reject(blocks, sigma=max(float(np.std(blocks, ddof=1)), 1e-6), rho=0.05)
    return {"ic": ic, "years": years, "h": h, "reps": reps, "n_names": n,
            "power": {k: v / reps for k, v in hits.items()},
            "daily_ic_sd_median": float(np.median(ic_daily_sd))}
