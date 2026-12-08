"""Point-in-time factor evaluation: one module for NEW cross-sectional research.

Answers one question honestly: does a score known at the close of day t rank the
*executable* forward returns of the names that were eligible on day t?

Methodology studied 29 Nov 2026 (pinned commits, ideas only, no code copied):

* Alphalens-reloaded @60755d1c ``src/alphalens/performance.py``
  (``factor_information_coefficient``, ``mean_return_by_quantile``,
  ``factor_rank_autocorrelation``, ``quantile_turnover``) and
  ``utils.get_clean_factor`` (``max_loss=0.35``).
* Qlib @54355232 ``qlib/contrib/eva/alpha.py`` (``calc_ic``, ``pred_autocorr``)
  and the Alpha158 label ``Ref($close,-2)/Ref($close,-1)-1``
  (``qlib/contrib/data/handler.py``): trade only after the signal day.
* ML4T 3e @bbaad90e ``07_defining_the_learning_task/06_ic_inference.py``:
  HAC bandwidth must cover the label overlap.

Deliberate differences from those libraries:

1. Forward returns start at the NEXT OPEN (t+1) and end at the close of t+h.
   Alphalens starts at the factor date's price, which assumes a fill at the
   close the score was computed from.
2. Nothing is dropped silently.  Every factor row is either evaluated or
   counted under a reason; there is no tolerated ``max_loss``.
3. Inference is dependence-aware.  h-session labels overlap, so the daily IC
   series is autocorrelated.  The primary gate is QuantTerm's overlap-robust
   test (``research.overlap_inference``).  Newey-West with lag >= h-1, a
   stationary block bootstrap and a non-overlapping subsample are reported as
   diagnostics: on real NSE returns, HAC at lag h-1 still over-rejected (15-20%)
   for very persistent information-free scores.
4. Costs are charged on measured turnover, at a slot-size-aware round trip
   (``docs/research/practical_executability_2026-11-29.md``).
5. Outcome windows may not reach the reserve boundary.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from research import harness
from research.panel.fullpanel import RESERVE_BOUNDARY


class ReservedOutcomeError(RuntimeError):
    """A forward window would read outcomes on or after the reserve boundary."""


def _wide(returns: pd.DataFrame, col: str, dates, symbols) -> np.ndarray:
    w = returns.pivot(index="date", columns="symbol", values=col)
    return w.reindex(index=dates, columns=symbols).to_numpy(dtype=float)


def forward_returns(returns: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Executable h-session forward return of every (date, symbol) row.

    fwd(t) = (1 + intraday(t+1)) * prod_{k=t+2..t+h} (1 + ret(k)) - 1

    i.e. buy at the open after the decision close, sell at the close of the
    h-th session.  Defined only when the symbol has an ``OK`` row on every
    session t+1..t+h of the panel's own calendar (a missing row, an unresolved
    action or a suspect move makes the window unmeasurable, never zero).
    Returns ``date, symbol, fwd, exit_date, fwd_status`` for every input row.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1 session")
    need = {"date", "symbol", "ret", "intraday", "status"}
    if not need <= set(returns.columns):
        raise ValueError(f"returns needs columns {sorted(need)}")
    r = returns.assign(date=pd.to_datetime(returns["date"]).astype("datetime64[ns]"))
    dates = np.array(sorted(r["date"].unique()), dtype="datetime64[ns]")
    symbols = np.array(sorted(r["symbol"].unique()))
    T, N = len(dates), len(symbols)
    ret = _wide(r, "ret", dates, symbols)
    intra = _wide(r, "intraday", dates, symbols)
    ok = (r.assign(ok=(r["status"] == "OK").astype(float))
          .pivot(index="date", columns="symbol", values="ok")
          .reindex(index=dates, columns=symbols).to_numpy(dtype=float)) == 1.0
    ok_ret = ok & np.isfinite(ret) & (ret > -1)
    ok_entry = ok & np.isfinite(intra) & (intra > -1)
    logr = np.where(ok_ret, np.log1p(np.where(ok_ret, ret, 0.0)), 0.0)
    bad = (~ok_ret).astype(np.int64)
    # prefix sums over sessions (row 0 = before the first session)
    cs_log = np.vstack([np.zeros((1, N)), np.cumsum(logr, axis=0)])
    cs_bad = np.vstack([np.zeros((1, N), dtype=np.int64), np.cumsum(bad, axis=0)])
    fwd = np.full((T, N), np.nan)
    reason = np.full((T, N), "NO_FUTURE_SESSIONS", dtype=object)
    last = T - horizon - 1                         # last decision row with a full window
    if last >= 0:
        t = np.arange(0, last + 1)
        e = t + 1                                  # entry session
        x = t + horizon                            # exit session
        entry_ok = ok_entry[e]
        # sessions e+1..x must all have OK close-to-close returns
        later_bad = cs_bad[x + 1] - cs_bad[e + 1]
        later_log = cs_log[x + 1] - cs_log[e + 1]
        valid = entry_ok & (later_bad == 0)
        val = np.exp(np.log1p(np.where(entry_ok, intra[e], 0.0)) + later_log) - 1.0
        fwd[: last + 1] = np.where(valid, val, np.nan)
        reason[: last + 1] = np.where(valid, "OK", np.where(entry_ok, "WINDOW_NOT_MEASURABLE", "ENTRY_NOT_MEASURABLE"))
    exit_dates = np.full(T, np.datetime64("NaT"), dtype="datetime64[ns]")
    if last >= 0:
        exit_dates[: last + 1] = dates[np.arange(0, last + 1) + horizon]
    out = pd.DataFrame({"date": np.repeat(dates, N), "symbol": np.tile(symbols, T),
                        "fwd": fwd.ravel(), "exit_date": np.repeat(exit_dates, N),
                        "fwd_status": reason.ravel()})
    present = r[["date", "symbol"]]
    out = out.merge(present, on=["date", "symbol"], how="inner")
    out.attrs.update(horizon=int(horizon), calendar_sha256=_calendar_sha(dates),
                     source_sha256=_source_sha(returns))
    return out


def _source_sha(returns: pd.DataFrame, chunk: int = 200_000) -> str:
    """Content fingerprint of the ordered source rows that determine every label (PR #335)."""
    import hashlib
    r = returns[["date", "symbol", "ret", "intraday", "status"]].copy()
    r["date"] = pd.to_datetime(r["date"]).dt.strftime("%Y-%m-%d")
    r = r.sort_values(["date", "symbol"], kind="mergesort").reset_index(drop=True)
    h = hashlib.sha256()
    for i in range(0, len(r), chunk):
        part = r.iloc[i:i + chunk]
        h.update(pd.util.hash_pandas_object(part, index=False).to_numpy().tobytes())
    h.update(str(len(r)).encode())
    return h.hexdigest()


def _calendar_sha(dates) -> str:
    import hashlib
    return hashlib.sha256("|".join(str(pd.Timestamp(d).date()) for d in dates).encode()).hexdigest()


def overlap_robust(series: pd.Series, ordinal: dict, horizon: int) -> dict:
    """QuantTerm's overlap-robust test (research.overlap_inference) on a date-indexed statistic.

    The primary gate: offset subsamples h sessions apart plus a Minkowski bound
    and residual-dependence widening.  On real 2021-25 NSE returns with
    persistent information-free scores, naive daily-IC t-tests rejected 40-65%
    of the time at a nominal 5%; this test is the conservative choice.
    """
    from research.overlap_inference import cells_from_pairs, overlap_robust_test

    pairs = [(ordinal[d], float(v)) for d, v in series.items() if d in ordinal and np.isfinite(v)]
    rep = overlap_robust_test(cells_from_pairs(pairs), horizon)
    keep = ("status", "reason", "mean", "se", "df", "t", "p_two_sided", "lower_95_one_sided", "independent_sessions")
    return {k: rep.get(k) for k in keep}


def _series_stats(x: np.ndarray, lag: int, block: float, n_boot: int, seed: int) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n < 3:
        return {"n_dates": n, "mean": float(x.mean()) if n else None}
    sd = float(x.std(ddof=1))
    nw = harness.newey_west_mean(x, lag=lag)
    boot = harness.block_bootstrap_mean_ci(x, n_boot=n_boot, block=block, seed=seed)
    return {"n_dates": n, "mean": float(x.mean()), "sd": sd,
            "ir": float(x.mean() / sd) if sd > 0 else None,
            "naive_t": float(x.mean() / (sd / math.sqrt(n))) if sd > 0 else None,
            "hac_t": nw["t"], "hac_lag": nw["lag"],
            "boot_ci_lower": boot["ci_lower"], "boot_ci_upper": boot["ci_upper"], "boot_block": boot["block"]}


def evaluate_factor(factor: pd.DataFrame, returns: pd.DataFrame, horizon: int, *, quantiles: int = 5,
                    eligible: pd.DataFrame | None = None, round_trip_cost: float = 0.0,
                    min_names: int = 20, n_boot: int = 2000, seed: int = 0,
                    reserve_boundary=RESERVE_BOUNDARY, forward: pd.DataFrame | None = None) -> dict:
    """Cross-sectional evaluation of a score known at the close of each date.

    ``factor``: ``date, symbol, value`` (decision at that date's close).
    ``eligible``: optional ``date, symbol`` rows that were eligible at the
    decision (point-in-time universe); other factor rows are counted, not used.
    ``round_trip_cost``: fraction per unit of turnover (e.g. 0.00456 for the
    ₹10k-slot statutory + DP + 4 bp/side scenario).
    ``forward``: optional output of ``forward_returns(returns, horizon)`` reused
    across many factors (it must be for the same panel and horizon).
    Returns a JSON-serialisable report; raises ``ReservedOutcomeError`` if any
    evaluated window ends on or after ``reserve_boundary``.
    """
    f = factor[["date", "symbol", "value"]].copy()
    f["date"] = pd.to_datetime(f["date"]).astype("datetime64[ns]")
    counts = {"factor_rows": int(len(f))}
    f = f[np.isfinite(f["value"].astype(float))]
    counts["non_finite_value"] = counts["factor_rows"] - int(len(f))
    if eligible is not None:
        el = eligible[["date", "symbol"]].assign(date=lambda d: pd.to_datetime(d["date"]).astype("datetime64[ns]"))
        before = len(f)
        f = f.merge(el.drop_duplicates(), on=["date", "symbol"], how="inner")
        counts["not_eligible"] = int(before - len(f))
    sessions = np.array(sorted(pd.to_datetime(returns["date"]).astype("datetime64[ns]").unique()), dtype="datetime64[ns]")
    if forward is None:
        fw = forward_returns(returns, horizon)
    else:                                   # QT-05: a cache must be for THIS panel calendar and horizon
        if forward.attrs.get("horizon") != int(horizon) or forward.attrs.get("calendar_sha256") != _calendar_sha(sessions):
            raise ValueError("forward= was not built by forward_returns for this panel and horizon")
        src = forward.attrs.get("source_sha256")
        if not src or src != _source_sha(returns):      # PR #335: same calendar, different content -> refuse
            raise ValueError("forward= labels were not built from this exact source panel (fingerprint mismatch or missing)")
        fw = forward
    m = f.merge(fw, on=["date", "symbol"], how="left")
    counts["not_in_returns_panel"] = int(m["fwd_status"].isna().sum())
    m = m[m["fwd_status"].notna()].copy()            # decision-time rows: present in the panel on the decision date
    # QT-05: the reserve check comes from the panel calendar and the requested horizon, never from a label column
    idx = np.searchsorted(sessions, m["date"].to_numpy(dtype="datetime64[ns]"))
    has_exit = idx + horizon < len(sessions)
    exits = sessions[np.minimum(idx + horizon, len(sessions) - 1)]
    if (has_exit & (exits >= np.datetime64(pd.Timestamp(reserve_boundary)))).any():
        raise ReservedOutcomeError(f"a forward window ends on/after the reserve boundary {reserve_boundary}")
    for k, v in m["fwd_status"].value_counts().items():
        if k != "OK":
            counts[f"forward_{k}"] = int(v)
    # QT-06: portfolios are formed from decision-time scores BEFORE outcomes are known; a name whose outcome
    # turns out unmeasurable stays in its quantile (counted), it is never replaced by the next-ranked name
    m = m[m["fwd_status"] != "NO_FUTURE_SESSIONS"].copy()
    n_dec = m.groupby("date")["symbol"].transform("size")
    counts["dates_below_min_names_rows"] = int((n_dec < min_names).sum())
    m = m[n_dec >= min_names].copy()
    if not len(m):
        counts["evaluated_rows"] = 0
        return {"horizon": horizon, "counts": counts, "verdict_inputs": None}
    gd = m.groupby("date", sort=True)
    m["rank_f"] = gd["value"].rank(method="average")
    m["pct"] = (m["rank_f"] - 0.5) / gd["symbol"].transform("size")
    m["q"] = np.minimum((m["pct"] * quantiles).astype(int), quantiles - 1) + 1
    decision = m                                       # membership known at the decision close
    unmeasured = decision.assign(u=decision["fwd_status"] != "OK").groupby("q")["u"].mean()
    m = decision[decision["fwd_status"] == "OK"].copy()
    counts["evaluated_rows"] = int(len(m))
    g = m.groupby("date", sort=True)
    m["rank_r"] = g["fwd"].rank(method="average")
    m["rank_fm"] = g["value"].rank(method="average")    # PR #334: Spearman needs score ranks over the SAME measured pairs
    n_by = decision.groupby("date")["symbol"].size()
    ic = g.apply(lambda d: np.corrcoef(d["value"], d["fwd"])[0, 1] if len(d) > 2 and d["value"].std() > 0 else np.nan)
    ric = g.apply(lambda d: np.corrcoef(d["rank_fm"], d["rank_r"])[0, 1] if len(d) > 2 and d["rank_fm"].std() > 0 else np.nan)
    qret = m.groupby(["date", "q"])["fwd"].mean().unstack("q").reindex(columns=range(1, quantiles + 1))
    basket = g["fwd"].mean()
    top, bot = qret[quantiles], qret[1]
    lag = max(horizon - 1, int(math.floor(4 * (len(ric) / 100.0) ** (2.0 / 9.0))))
    block = float(max(horizon, round(len(ric) ** (1.0 / 3.0))))
    dates = list(qret.index)
    step = dates[::horizon]                                   # non-overlapping decision dates

    # turnover and rank persistence between decision dates h sessions apart
    tops = decision[decision["q"] == quantiles].groupby("date")["symbol"].apply(set)     # decision-time sets
    ranks = decision.set_index(["date", "symbol"])["pct"]
    turn, ac = [], []
    for a, b in zip(step[:-1], step[1:]):
        ta, tb = tops.get(a, set()), tops.get(b, set())
        if ta:
            turn.append(1.0 - len(ta & tb) / len(ta))
        ra, rb = ranks.xs(a, level="date"), ranks.xs(b, level="date")
        common = ra.index.intersection(rb.index)
        if len(common) >= min_names:
            ac.append(float(np.corrcoef(ra.loc[common].rank(), rb.loc[common].rank())[0, 1]))
    turnover = float(np.mean(turn)) if turn else None
    excess_top = (top - basket).loc[step]
    net = excess_top - (turnover or 0.0) * round_trip_cost
    per_year = 250.0 / horizon

    def s(x, overlapping=True):
        return _series_stats(np.asarray(x, dtype=float), lag if overlapping else 0,
                             block if overlapping else float(max(1, round(len(x) ** (1 / 3)))), n_boot, seed)

    ordinal = {pd.Timestamp(d): i for i, d in enumerate(sessions)}
    ric.index = pd.to_datetime(ric.index)
    return {
        "primary_gate": "rank_ic_overlap_robust (research.overlap_inference); HAC/bootstrap are secondary",
        "rank_ic_overlap_robust": overlap_robust(ric, ordinal, horizon),
        "top_minus_bottom_overlap_robust": overlap_robust((top - bot).rename(lambda d: pd.Timestamp(d)), ordinal, horizon),
        "horizon": horizon, "quantiles": quantiles, "first_date": str(dates[0].date()), "last_date": str(dates[-1].date()),
        "mean_names_per_date": float(n_by.mean()), "counts": counts,
        "ic": s(ic.to_numpy()), "rank_ic": s(ric.to_numpy()),
        "rank_ic_non_overlapping": s(ric.loc[step].to_numpy(), overlapping=False),
        "quantile_mean_forward": {str(int(k)): float(v) for k, v in qret.mean().items()},
        "unmeasured_share_by_quantile": {str(int(k)): float(v) for k, v in unmeasured.items()},
        "top_minus_bottom": s((top - bot).to_numpy()),
        "top_minus_basket_gross_non_overlapping": s(excess_top.to_numpy(), overlapping=False),
        "top_minus_basket_net_non_overlapping": s(net.to_numpy(), overlapping=False),
        "top_turnover_per_rebalance": turnover,
        "rank_autocorrelation_at_horizon": float(np.mean(ac)) if ac else None,
        "annualised": {"top_minus_basket_gross": float(excess_top.mean() * per_year),
                       "cost_drag": float((turnover or 0.0) * round_trip_cost * per_year),
                       "top_minus_basket_net": float(net.mean() * per_year)},
    }
