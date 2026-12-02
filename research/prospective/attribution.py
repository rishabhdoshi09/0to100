"""Attribution for the self-learning loop: which information families add INCREMENTAL economic value?

Per admissible formation (a candidate's stored ranking and the collector's realised outcomes), it separates:

| Component | Measurement |
| --- | --- |
| Market exposure | book beta × basket return |
| Style / sector exposure | the part of each name's outcome explained cross-sectionally by beta, volatility, liquidity (and sector dummies when a permitted sector map exists) |
| Genuine information | the candidate's PARTIAL rank coefficient: its rank's slope on outcomes after the exposures above |
| Redundancy | the same partial coefficient after also controlling for the OTHER candidates' ranks: what this family adds that the others do not |
| Luck | the book's percentile among exposure-matched random books (same beta and volatility terciles) |
| Transaction-cost loss | the round trip actually paid by the book (registered cost) |
| Deterioration | a one-sided CUSUM of the per-formation partial coefficient against the candidate's registered prior (ex ante) |
| Overconfidence | interval coverage: the share of formations whose realised book excess falls inside the range the decision sheet stated (only when a calibrated range existed) |

``promotion_gate`` is the only route by which a learned combination may replace a frozen baseline: a paired
out-of-sample improvement in partial information with a block-bootstrap lower bound above zero, over at least
``min_effective`` effective formations, Holm-adjusted across challengers. Without that, nothing is promoted.
No component here creates a BUY.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research import harness

ROUND_TRIP = 0.00456


def _ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    A = np.column_stack([np.ones(len(y)), X])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef


def _z(s: pd.Series) -> pd.Series:
    r = s.rank(pct=True)
    return (r - r.mean()) / r.std()


def formation(gross: pd.Series, basket: float, exposures: pd.DataFrame, ranks: dict[str, pd.Series], cid: str,
              book: list[str], *, draws: int = 300, seed: int = 0) -> dict:
    """One formation's attribution for candidate ``cid``. ``ranks``: every candidate's stored ranking."""
    names = gross.index.intersection(exposures.index).intersection(ranks[cid].dropna().index)
    if len(names) < 30:
        return {"status": "TOO_FEW_NAMES", "n": int(len(names))}
    y = gross[names].to_numpy(float)
    E = exposures.loc[names].apply(_z).fillna(0.0)
    own = _z(ranks[cid][names]).to_numpy()
    b_expo = _ols(y, E.to_numpy())
    resid = y - np.column_stack([np.ones(len(y)), E.to_numpy()]) @ b_expo
    # genuine information beyond exposures: slope of the own rank on the exposure residual
    info = float(_ols(resid, own[:, None])[1])
    others = [c for c in ranks if c != cid and ranks[c].reindex(names).notna().mean() > 0.5]
    uniqueness = 1.0
    if others:
        # Frisch-Waugh, kept bounded under collinearity: residualise the outcome AND the own rank on the
        # exposures and the other candidates' ranks; incremental information = corr(residuals) x sd(outcome
        # residual). It goes to 0 when the candidate adds nothing the others carry.
        O = np.column_stack([_z(ranks[c].reindex(names)).fillna(0.0).to_numpy() for c in others])
        Xc = np.column_stack([np.ones(len(y)), E.to_numpy(), O])
        ry = y - Xc @ np.linalg.lstsq(Xc, y, rcond=None)[0]
        ro = own - Xc @ np.linalg.lstsq(Xc, own, rcond=None)[0]
        uniqueness = float(ro.var() / own.var()) if own.var() > 0 else 0.0
        c = np.corrcoef(ry, ro)[0, 1] if ro.std() > 1e-12 and ry.std() > 0 else 0.0
        incr = float(c * ry.std()) if np.isfinite(c) else 0.0
    else:
        incr = info
    bk = [b for b in book if b in gross.index]
    book_g = float(gross[bk].mean()) if bk else float("nan")
    beta = exposures.get("beta")
    book_beta = float(beta.reindex(bk).mean()) if beta is not None and bk else float("nan")
    # luck: exposure-matched random books (same beta and volatility terciles as each book name)
    rng = np.random.default_rng(seed)
    cells = pd.DataFrame({"b": pd.qcut(exposures.loc[names].get("beta", pd.Series(0, index=names)).rank(method="first"),
                                       3, labels=False),
                          "v": pd.qcut(exposures.loc[names].get("vol", pd.Series(0, index=names)).rank(method="first"),
                                       3, labels=False)}, index=names)
    pools = {key: grp.index.to_numpy() for key, grp in cells.groupby(["b", "v"])}
    sims = []
    for _ in range(draws):
        pick = [rng.choice(pools[tuple(cells.loc[b])]) for b in bk if b in cells.index]
        if pick:
            sims.append(float(gross[pick].mean()))
    luck_pct = float(np.mean(np.array(sims) < book_g)) if sims else None
    return {"status": "OK", "n": int(len(names)), "partial_information": info, "incremental_information": incr,
            "uniqueness_vs_others": uniqueness,
            "others_controlled": others, "book_gross": book_g, "market_part": book_beta * basket,
            "selection_after_market": book_g - book_beta * basket, "cost": ROUND_TRIP,
            "net_after_market_and_cost": book_g - book_beta * basket - ROUND_TRIP,
            "exposure_matched_random_percentile": luck_pct}


def cusum_deterioration(series: list[float], prior: float, k: float | None = None, h: float | None = None) -> dict:
    """One-sided lower CUSUM of the partial-information series against its registered prior: flags a sustained
    shortfall, not one bad formation. k = half the prior; h = 4 standard deviations of the series."""
    x = np.asarray([v for v in series if v is not None and np.isfinite(v)], dtype=float)
    if len(x) < 4:
        return {"n": int(len(x)), "alarm": False}
    sd = float(x.std(ddof=1)) or 1e-9
    k = prior / 2 if k is None else k
    h = 4 * sd if h is None else h
    s, path = 0.0, []
    for v in x:
        s = min(0.0, s + (v - prior) + k)
        path.append(s)
    return {"n": int(len(x)), "alarm": bool(min(path) < -h), "min_cusum": float(min(path)), "threshold": -h}


def coverage(realised: list[float], ranges: list[tuple[float, float] | None]) -> dict:
    """Overconfidence check: the share of realised outcomes inside the stated ranges (when ranges existed)."""
    pairs = [(r, lo_hi) for r, lo_hi in zip(realised, ranges) if lo_hi is not None and r is not None]
    if not pairs:
        return {"n": 0, "coverage": None}
    inside = [lo <= r <= hi for r, (lo, hi) in pairs]
    return {"n": len(pairs), "coverage": float(np.mean(inside))}


def promotion_gate(challengers: dict[str, list[float]], baseline: list[float], *, block: int,
                   min_effective: int = 24, alpha: float = 0.05) -> dict:
    """Paired, out-of-sample: challenger minus frozen baseline per formation. Promote only if the
    block-bootstrap lower bound is > 0, the effective formations reach ``min_effective``, and the result survives
    Holm across challengers. Returns, for every challenger, why it is or is not promoted."""
    out, pvals, keys = {}, [], []
    for name, series in challengers.items():
        d = np.asarray(series, dtype=float) - np.asarray(baseline, dtype=float)
        d = d[np.isfinite(d)]
        eff = len(d) / max(block, 1)
        if eff < min_effective:
            out[name] = {"promote": False, "reason": f"INSUFFICIENT_EVIDENCE ({eff:.1f} effective < {min_effective})"}
            continue
        ci = harness.block_bootstrap_mean_ci(d, n_boot=2000, block=float(block), seed=0, alpha=alpha)
        se = ((ci["ci_upper"] - ci["ci_lower"]) / (2 * 1.959964)) or 1e-12
        from scipy.stats import norm
        p = float(1 - norm.cdf(float(np.mean(d)) / se))
        out[name] = {"mean_difference": float(np.mean(d)), "ci_lower": ci["ci_lower"], "p_one_sided": p,
                     "effective_formations": eff}
        pvals.append(p)
        keys.append(name)
    if pvals:
        holm = harness.holm_bonferroni(pvals, alpha=alpha)
        for name, rej, adj in zip(keys, holm["reject"], holm["adjusted"]):
            ok = rej and (out[name]["ci_lower"] or 0) > 0
            out[name].update({"holm_adjusted_p": adj, "promote": bool(ok),
                              "reason": "PROMOTE (owner review still required)" if ok else "NOT_SIGNIFICANT"})
    return out
