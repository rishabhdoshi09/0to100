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
| Deterioration | a two-state CUSUM of the per-formation partial coefficient against the candidate's registered prior, with a pre-registered scale: an alarm needs a sustained shortfall, and a sustained return to the prior clears it |
| Overconfidence | interval coverage: the share of formations whose realised book excess falls inside the range the decision sheet stated (only when a calibrated range existed) |

``promotion_gate`` is the only route by which a learned combination may replace a frozen baseline: a paired
out-of-sample improvement, tested on the means of ALTERNATE blocks of ``block`` formations (independent despite
overlapping outcome windows; the stationary bootstrap it used before promoted 7-10% of null challengers at a
nominal 2.5%, independent review M3), over at least ``min_blocks`` independent block means, Holm-adjusted across
challengers. Without that, nothing is promoted. No component here creates a BUY.

Fixes of 2 Dec (independent review): the partial coefficient now residualises the own rank on the exposures too
(Frisch-Waugh; before, it was attenuated by 1 - R^2 of the rank on the exposures, M2); book names without an
outcome are charged the formation's worst outcome, as the diagnostics do (L3); the CUSUM uses a pre-registered
scale, a standard design (slack 0.5 sd, threshold 5 sd, in-control run about 900 blocks) and can recover (H3).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research import harness

ROUND_TRIP = 0.00456
# A partial slope is reported only when at least this share of the own rank's variance is left after the
# controls; below it the slope's standard error is > 4.5x the unconfounded one, so the value is reported as 0.0
# with exposure_only / redundant set (conservative: it never promotes and pushes the CUSUM towards an alarm).
MIN_UNIQUENESS = 0.05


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
    XE = np.column_stack([np.ones(len(y)), E.to_numpy()])
    resid = y - XE @ np.linalg.lstsq(XE, y, rcond=None)[0]
    own_e = own - XE @ np.linalg.lstsq(XE, own, rcond=None)[0]
    # genuine information beyond exposures: the PARTIAL slope (Frisch-Waugh: both sides residualised).
    # When the rank is (almost) a relabelled exposure the slope is not estimable; it is then reported as 0.0
    # with exposure_only=True, never NaN/None: a consumer that drops missing values (the CUSUM, the paired
    # promotion gate) would otherwise lose exactly the formations where a candidate collapsed into an exposure.
    uniq_expo = float(own_e.var() / own.var()) if own.var() > 0 else 0.0
    exposure_only = uniq_expo < MIN_UNIQUENESS
    info = 0.0 if exposure_only else float(resid @ own_e / (own_e @ own_e))
    others = [c for c in ranks if c != cid and ranks[c].reindex(names).notna().mean() > 0.5]
    uniqueness, redundant = uniq_expo, False
    if others and not exposure_only:
        # Frisch-Waugh: residualise the outcome AND the own rank on the exposures and the other candidates'
        # ranks. Reported on the SAME scale as partial_information (a partial slope); when the rank is almost
        # fully explained by the others the slope is unstable: REDUNDANT, incremental information 0.0.
        O = np.column_stack([_z(ranks[c].reindex(names)).fillna(0.0).to_numpy() for c in others])
        Xc = np.column_stack([np.ones(len(y)), E.to_numpy(), O])
        ry = y - Xc @ np.linalg.lstsq(Xc, y, rcond=None)[0]
        ro = own - Xc @ np.linalg.lstsq(Xc, own, rcond=None)[0]
        uniqueness = float(ro.var() / own.var())
        c = np.corrcoef(ry, ro)[0, 1] if ro.std() > 1e-12 and ry.std() > 0 else 0.0
        incr_corr = float(c) if np.isfinite(c) else 0.0
        redundant = uniqueness < MIN_UNIQUENESS
        incr = 0.0 if redundant else float(ry @ ro / (ro @ ro))
    else:
        incr, incr_corr = info, None
    worst = float(gross.min())
    bk = [b for b in book if b in gross.index]
    missing = [b for b in book if b not in gross.index]
    # a book name without an outcome (suspended, delisted) is charged the worst outcome, never dropped
    book_g = float(np.mean([float(gross[b]) for b in bk] + [worst] * len(missing))) if book else float("nan")
    beta = exposures.get("beta")
    # beta is known ex ante, so the market part covers every book name, including those without an outcome
    book_beta = float(beta.reindex(book).mean()) if beta is not None and book else float("nan")
    # luck: exposure-matched random books (same beta and volatility terciles as each book name)
    rng = np.random.default_rng(seed)
    cells = pd.DataFrame({"b": pd.qcut(exposures.loc[names].get("beta", pd.Series(0, index=names)).rank(method="first"),
                                       3, labels=False),
                          "v": pd.qcut(exposures.loc[names].get("vol", pd.Series(0, index=names)).rank(method="first"),
                                       3, labels=False)}, index=names)
    pools = {key: grp.index.to_numpy() for key, grp in cells.groupby(["b", "v"])}
    sims = []
    for _ in range(draws):
        pick = [rng.choice(pools[tuple(cells.loc[b])]) if b in cells.index else rng.choice(names.to_numpy())
                for b in book]
        if pick:
            sims.append(float(gross[pick].mean()))
    luck_pct = float(np.mean(np.array(sims) < book_g)) if sims else None
    return {"status": "OK", "n": int(len(names)), "partial_information": info, "incremental_information": incr,
            "incremental_correlation": incr_corr, "uniqueness_vs_exposures": uniq_expo,
            "uniqueness_vs_others": uniqueness, "exposure_only": bool(exposure_only), "redundant": bool(redundant),
            "book_names_without_outcome": len(missing),
            "others_controlled": others, "book_gross": book_g, "market_part": book_beta * basket,
            "selection_after_market": book_g - book_beta * basket, "cost": ROUND_TRIP,
            "net_after_market_and_cost": book_g - book_beta * basket - ROUND_TRIP,
            "exposure_matched_random_percentile": luck_pct}


CUSUM_K_SD = 0.5          # slack: detects a shift of about 1 sd
CUSUM_H_SD = 5.0          # threshold: in-control average run length about 900 independent blocks (normal data)


def cusum_deterioration(series: list[float], prior: float, *, sd: float | None = None,
                        k_sd: float = CUSUM_K_SD, h_sd: float = CUSUM_H_SD) -> dict:
    """Two-state CUSUM on INDEPENDENT blocks (one value per non-overlapping formation or alternate block).

    IN CONTROL -> a lower CUSUM against the prior, L = min(0, L + x - prior + k), alarms when L < -h;
    DETERIORATED -> an upper CUSUM, U = max(0, U + x - prior + k), clears the alarm when U > h (the mean has come
    back to about the prior). ``alarm`` is the CURRENT state, never the historical minimum.
    ``sd`` is the pre-registered per-block scale (for example the power study's); when it is not given the
    realised sd is used and the result says so. A prior <= 0 has nothing to deteriorate from: not applicable."""
    x = np.asarray([v for v in series if v is not None and np.isfinite(v)], dtype=float)
    if prior <= 0:
        return {"n": int(len(x)), "alarm": False, "status": "NOT_APPLICABLE_PRIOR_NOT_POSITIVE"}
    if len(x) < 4:
        return {"n": int(len(x)), "alarm": False, "status": "TOO_FEW_BLOCKS"}
    source = "pre-registered" if sd is not None else "realised (not pre-registered)"
    sd = float(sd) if sd is not None else (float(x.std(ddof=1)) or 1e-9)
    k, h = k_sd * sd, h_sd * sd
    state, L, U, alarms, clears = "IN_CONTROL", 0.0, 0.0, [], []
    for i, v in enumerate(x):
        if state == "IN_CONTROL":
            L = min(0.0, L + (v - prior) + k)
            if L < -h:
                state, U = "DETERIORATED", 0.0
                alarms.append(i)
        else:
            U = max(0.0, U + (v - prior) + k)
            if U > h:
                state, L = "IN_CONTROL", 0.0
                clears.append(i)
    return {"n": int(len(x)), "alarm": state == "DETERIORATED", "status": state, "alarms_at": alarms,
            "cleared_at": clears, "lower_cusum": L, "threshold": -h, "sd": sd, "sd_source": source,
            "k": k, "h": h}


def coverage(realised: list[float], ranges: list[tuple[float, float] | None]) -> dict:
    """Overconfidence check: the share of realised outcomes inside the stated ranges (when ranges existed)."""
    pairs = [(r, lo_hi) for r, lo_hi in zip(realised, ranges) if lo_hi is not None and r is not None]
    if not pairs:
        return {"n": 0, "coverage": None}
    inside = [lo <= r <= hi for r, (lo, hi) in pairs]
    return {"n": len(pairs), "coverage": float(np.mean(inside))}


def promotion_gate(challengers: dict[str, list[float]], baseline: list[float], *, block: int,
                   min_blocks: int = 12, alpha: float = 0.05) -> dict:
    """Paired, out-of-sample: challenger minus frozen baseline per formation, in formation order. The daily
    differences overlap by up to ``block`` - 1 sessions, so inference uses means of ALTERNATE blocks of ``block``
    formations (independent) and a one-sided t-test across them; Holm across challengers. Promote only with at
    least ``min_blocks`` independent block means, a positive mean and a Holm-adjusted p below ``alpha``. Returns,
    for every challenger, why it is or is not promoted."""
    from research.prospective.diagnostics import block_means_test
    out, pvals, keys = {}, [], []
    for name, series in challengers.items():
        d = np.asarray(series, dtype=float) - np.asarray(baseline, dtype=float)
        d = d[np.isfinite(d)]
        bm = block_means_test(d, block)
        if bm["blocks"] < min_blocks or bm.get("p_one_sided") is None:
            out[name] = {"promote": False, "independent_blocks": bm["blocks"],
                         "reason": f"INSUFFICIENT_EVIDENCE ({bm['blocks']} independent blocks < {min_blocks})"}
            continue
        out[name] = {"mean_difference": float(np.mean(d)), "block_mean": bm["mean"], "t": bm["t"],
                     "p_one_sided": bm["p_one_sided"], "independent_blocks": bm["blocks"]}
        pvals.append(bm["p_one_sided"])
        keys.append(name)
    if pvals:
        holm = harness.holm_bonferroni(pvals, alpha=alpha)
        for name, rej, adj in zip(keys, holm["reject"], holm["adjusted"]):
            ok = bool(rej) and out[name]["block_mean"] > 0
            out[name].update({"holm_adjusted_p": adj, "promote": ok,
                              "reason": "PROMOTE (owner review still required)" if ok else "NOT_SIGNIFICANT"})
    return out
