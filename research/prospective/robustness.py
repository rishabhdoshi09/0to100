"""Error control of the diagnostics' tests under market processes other than the one they were calibrated on.

Null throughout: candidate scores carry NO information about idiosyncratic returns. Processes:

| Key | Process | What it breaks |
| --- | --- | --- |
| GAUSS | Gaussian market + 10 clusters (the power study's) | reference |
| FAT | idiosyncratic t(3), factor t(4) | normality |
| GARCH | GARCH(1,1) volatility on market, clusters and names | constant variance |
| REGIME | cluster volatility x2.5 and correlations up during persistent crisis spells (30% of time) | stationarity of the correlation structure |
| DRIFT | cluster factors with persistent AR(1) means (factor momentum); scores load on factors | zero-mean factors: raw ICs see factor premia |
| MISSING | 15% of names missing per formation, 10% of sessions without a formation, names entering and leaving | complete panels |

Scores are persistent and correlated 0.5 with factor exposures (as real signals are). For each process and test,
the share of paths with ANY rejection over 24 monthly looks is reported (the repeated-look error), plus the
single-look rate at the end. Joint error: 6 candidates x 4 horizons per path, all null, monthly looks.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from research.prospective import diagnostics as D
from research.prospective import eprocess as E

HORIZONS = (1, 5, 20, 60)
LOOK_EVERY = 21


def _rank_rows(a):
    return np.argsort(np.argsort(a, axis=-1), axis=-1).astype(float)


def _spearman_rows(a, b):
    ra, rb = _rank_rows(a), _rank_rows(b)
    ra -= ra.mean(axis=1, keepdims=True)
    rb -= rb.mean(axis=1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(axis=1) * (rb ** 2).sum(axis=1))
    return np.where(den > 0, (ra * rb).sum(axis=1) / np.where(den > 0, den, 1), np.nan)


def _paths(process: str, n: int, T: int, rng, clusters: int = 10, k_cand: int = 6):
    load = rng.normal(0, 1, (n, clusters))
    betas = rng.normal(1.0, 0.4, n)
    vols = rng.uniform(0.012, 0.035, n)
    mvol, cvol = 0.010, 0.017
    if process == "FAT":
        m = stats.t.rvs(4, size=T, random_state=rng) * mvol / math.sqrt(2)
        f = stats.t.rvs(4, size=(T, clusters), random_state=rng) * cvol / math.sqrt(2)
        eps = stats.t.rvs(3, size=(T, n), random_state=rng) / math.sqrt(3)
    elif process == "GARCH":
        def garch(shape, base):
            h = np.full(shape[1:], base ** 2)
            out = np.empty(shape)
            for t in range(shape[0]):
                z = rng.normal(0, 1, shape[1:])
                out[t] = np.sqrt(h) * z
                h = base ** 2 * 0.05 + 0.10 * out[t] ** 2 + 0.85 * h
            return out
        m = garch((T, 1), mvol)[:, 0]
        f = garch((T, clusters), cvol)
        eps = garch((T, n), 1.0)
    else:
        m = rng.normal(0, mvol, T)
        f = rng.normal(0, cvol, (T, clusters))
        eps = rng.normal(0, 1, (T, n))
        if process == "REGIME":
            crisis = np.zeros(T, bool)
            t = 0
            while t < T:
                L = int(rng.integers(20, 120))
                if rng.random() < 0.3:
                    crisis[t:t + L] = True
                t += L
            f[crisis] *= 2.5
            m[crisis] *= 1.8
        if process == "DRIFT":
            mu = np.zeros(clusters)
            for t in range(T):
                mu = 0.98 * mu + rng.normal(0, 0.0004, clusters)
                f[t] += mu
    idio = np.sqrt(np.maximum(vols ** 2 - (betas * mvol) ** 2, (0.3 * vols) ** 2))
    R = m[:, None] * betas[None, :] + f @ load.T / math.sqrt(clusters) + eps * idio[None, :]
    expo = load @ rng.normal(0, 1, (clusters, k_cand))
    expo = (expo - expo.mean(0)) / expo.std(0)
    phi = 0.9 ** (1 / 20)
    U = rng.normal(0, 1, (n, k_cand))
    Z = np.empty((T, n, k_cand))
    for t in range(T):
        U = phi * U + math.sqrt(1 - phi ** 2) * rng.normal(0, 1, (n, k_cand))
        Z[t] = 0.5 * expo + math.sqrt(0.75) * U
    return R, Z, betas


def _plugin_sequential_bound(x, block: int, alpha: float = 0.05, rho: float = 0.05) -> dict:
    """The WITHDRAWN method of protocol amendment 1, kept only so this study can measure it: a Robbins normal-
    mixture bound with sigma re-estimated from the same block means at every look (anti-conservative: 8-17% false
    crossings at a nominal 5%; independent review H1)."""
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    nb = len(x) // max(block, 1)
    if nb < 2:
        return {"blocks": int(nb), "crossed": False}
    bm = x[: nb * block].reshape(nb, block).mean(axis=1)
    sigma = float(bm.std(ddof=1)) or 1e-9
    S = np.cumsum(bm)
    V = np.arange(1, nb + 1) * sigma ** 2
    bound = np.sqrt((V + rho ** 2) * (2 * np.log(1 / alpha) + np.log((V + rho ** 2) / rho ** 2)))
    return {"blocks": int(nb), "crossed": bool(np.any(S > bound)), "margin_last": float(S[-1] - bound[-1])}


def run(process: str, *, reps: int = 60, n: int = 300, years: float = 2.0, seed: int = 0, alpha: float = 0.05) -> dict:
    rng = np.random.default_rng(seed)
    burn, hmax = 252, max(HORIZONS)
    T = burn + int(252 * years) + hmax + 1
    n_looks = int(252 * years) // LOOK_EVERY
    any_rej = {k: 0 for k in ("BLOCKMEANS_T_REPEATED", "BLOCKMEANS_T_FINAL", "NEUTRAL_T_REPEATED", "PLUGIN_SEQ_ANY",
                              "EPROCESS_ANY", "JOINT_PVALUE_BH_REPEATED", "JOINT_EBH_ANY", "JOINT_EBONF_ANY")}
    for rep in range(reps):
        R, Z, betas = _paths(process, n, T, rng)
        C = np.vstack([np.zeros(n), np.cumsum(R, axis=0)])
        miss = rng.random((T, n)) < (0.15 if process == "MISSING" else 0.0)
        skip = rng.random(T) < (0.10 if process == "MISSING" else 0.0)
        ics = {}
        neutral = {}
        for c in range(Z.shape[2]):
            for h in HORIZONS:
                days = [t for t in range(burn, T - h - 1) if not skip[t]]
                fwd = np.array([C[t + 1 + h] - C[t + 1] for t in days])
                sc = np.array([Z[t, :, c] for t in days])
                if process == "MISSING":
                    mk = np.array([miss[t] for t in days])
                    fwd = np.where(mk, np.nan, fwd)
                    ic = np.array([_spearman_rows(sc[i][None, ~mk[i]], fwd[i][None, ~mk[i]])[0]
                                   for i in range(len(days))])
                else:
                    ic = _spearman_rows(sc, fwd)
                ics[(c, h)] = (np.array(days), ic)
                if c == 0 and h == 60:                 # factor-neutral version for one stream (PCA, past only)
                    nic = []
                    for i, t in enumerate(days[::h]):
                        W = R[t - burn + 1: t + 1]
                        W = W - W.mean(0)
                        Vt = np.linalg.svd(W, full_matrices=False)[2][:10].T
                        A = np.column_stack([np.ones(n), betas, Vt])
                        y = C[t + 1 + h] - C[t + 1]
                        res = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
                        nic.append(_spearman_rows(Z[t, :, 0][None], res[None])[0])
                    neutral[(c, h)] = np.array(nic)
        # single stream (candidate 0, h = 20): repeated monthly looks
        days, ic = ics[(0, 20)]
        rej_any = rej_seq = rej_e = False
        for L in range(1, n_looks + 1):
            upto = ic[: L * LOOK_EVERY]
            bm = D.block_means_test(upto, 20)
            rej_any |= (bm["p_one_sided"] or 1) < alpha
            rej_seq |= _plugin_sequential_bound(upto, 20)["crossed"]
            K = E.betting_eprocess(E.alternate_block_means(upto, 20))
            rej_e |= bool(len(K) and K[-1] >= 1 / alpha)
        any_rej["BLOCKMEANS_T_REPEATED"] += rej_any
        any_rej["BLOCKMEANS_T_FINAL"] += (D.block_means_test(ic, 20)["p_one_sided"] or 1) < alpha
        any_rej["PLUGIN_SEQ_ANY"] += rej_seq
        any_rej["EPROCESS_ANY"] += rej_e
        nic = neutral[(0, 60)]
        nrej = False
        for L in range(1, n_looks + 1):
            k = int(L * LOOK_EVERY / 60)
            x = nic[:k]
            if len(x) >= 3:
                tt = x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))
                nrej |= tt > stats.t.ppf(1 - alpha, len(x) - 1)
        any_rej["NEUTRAL_T_REPEATED"] += nrej
        # joint: 6 candidates x 4 horizons, monthly looks
        j_bh = j_ebh = j_ebon = False
        for L in range(1, n_looks + 1):
            ps, es = [], []
            for key, (dd, ic_k) in ics.items():
                upto = ic_k[: L * LOOK_EVERY]
                p = D.block_means_test(upto, key[1])["p_one_sided"]
                ps.append(1.0 if p is None else p)
                bmk = E.alternate_block_means(upto, key[1])
                es.append(float(E.betting_eprocess(bmk)[-1]) if len(bmk) else 1.0)
            from research import harness
            j_bh |= bool(np.any(harness.benjamini_hochberg(ps, alpha=alpha)["rejected"]))
            j_ebh |= bool(np.any(E.e_bh(es, alpha)))
            j_ebon |= bool(np.any(E.e_bonferroni(es, alpha)))
        any_rej["JOINT_PVALUE_BH_REPEATED"] += j_bh
        any_rej["JOINT_EBH_ANY"] += j_ebh
        any_rej["JOINT_EBONF_ANY"] += j_ebon
    return {"process": process, "reps": reps, "n": n, "years": years, "looks": n_looks,
            "false_positive_rate": {k: v / reps for k, v in any_rej.items()}}


def run_group_sequential(process: str, *, reps: int = 80, n: int = 300, years: float = 2.0, seed: int = 0,
                         alpha: float = 0.05, h: int = 60, k_cand: int = 6) -> dict:
    """The adopted design under the same processes: factor-neutral IC (PCA of the trailing 252 sessions, past
    only) on non-overlapping h-session formations, O'Brien-Fleming looks, one stream (m=1) and a family of
    ``k_cand`` candidates (Bonferroni, m=k_cand). Null: no candidate carries information."""
    from research.prospective import group_sequential as G
    rng = np.random.default_rng(seed)
    burn = 252
    T = burn + int(252 * years) + h + 1
    n_form = (T - burn - h - 1) // h
    looks = tuple(sorted({max(3, round(n_form * f)) for f in (0.375, 0.5, 0.75, 1.0)}))
    one = fam = 0
    for rep in range(reps):
        R, Z, betas = _paths(process, n, T, rng, k_cand=k_cand)
        C = np.vstack([np.zeros(n), np.cumsum(R, axis=0)])
        series = {c: [] for c in range(k_cand)}
        for t in range(burn, T - h - 1, h):
            W = R[t - burn + 1: t + 1]
            W = W - W.mean(0)
            Vt = np.linalg.svd(W, full_matrices=False)[2][:10].T
            A = np.column_stack([np.ones(n), betas, Vt])
            y = C[t + 1 + h] - C[t + 1]
            if process == "MISSING":
                keep = rng.random(n) > 0.15
            else:
                keep = np.ones(n, bool)
            res = y[keep] - A[keep] @ np.linalg.lstsq(A[keep], y[keep], rcond=None)[0]
            for c in range(k_cand):
                series[c].append(_spearman_rows(Z[t, keep, c][None], res[None])[0])
        one += G.evaluate(series[0], looks, alpha=alpha, m=1)["confirmed"]
        fam += any(G.evaluate(series[c], looks, alpha=alpha, m=k_cand)["confirmed"] for c in range(k_cand))
    return {"process": process, "reps": reps, "looks": looks, "single_stream_fp": one / reps,
            "family_fwer": fam / reps}
