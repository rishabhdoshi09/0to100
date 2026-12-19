"""Cost-aware evaluation of a cross-sectional signal: a small long book against the equal-weight universe.

Trading assumption, the same for every trial: the signal is known at the close of session t, the book is
bought at the open of t+1 and held h sessions (sold at the open of t+1+h). Costs are QuantTerm's one
delivery rulebook (core.costs: taxes and fees 0.22% plus slippage 0.10% round trip) charged on the part of
the book that changes. The equal-weight universe pays nothing, which is conservative for the signal.

Inference uses non-overlapping holding periods only: for a holding period of h sessions there are h
staggered books, each tested on its own independent periods; the reported t is the mean over the h books
(their periods overlap one another, so they are not pooled).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.costs import round_trip_cost_pct

COST = round_trip_cost_pct("CNC") / 100.0
HORIZONS = (1, 3, 5, 10, 21)
MIN_TURNOVER = 5e7           # 20-session median, rupees
MIN_PRICE = 20.0
MIN_HISTORY = 250
MIN_NAMES = 50


def eligibility(d: dict) -> pd.DataFrame:
    """Point-in-time tradable universe: liquid, priced above Rs 20, a year of bars, no suspected corporate action in 5 sessions."""
    liquid = d["turnover"].rolling(20, min_periods=15).median() >= MIN_TURNOVER
    seasoned = d["close"].notna().cumsum() >= MIN_HISTORY
    clean = ~(d["ca"].rolling(5, min_periods=1).max().fillna(0).astype(bool))
    return liquid & seasoned & clean & (d["close"] >= MIN_PRICE) & d["ret"].notna()


@dataclass
class Trial:
    name: str
    family: str
    sign: int
    horizon: int
    stats: dict


class Lab:
    """Holds one window of the panel. Nothing dated after `end` is ever loaded into it."""

    def __init__(self, d: dict, *, start: str, end: str, k: int = 10, cost: float = COST):
        self.d, self.k, self.cost = d, k, cost
        self.index = d["close"].index
        self.elig = d["eligible"].to_numpy()
        self.start, self.end = pd.Timestamp(start), pd.Timestamp(end)
        self._fwd: dict[int, np.ndarray] = {}
        self._days: dict[int, np.ndarray] = {}
        self._univ: dict[int, np.ndarray] = {}

    def fwd(self, h: int) -> np.ndarray:
        """Open(t+1) to open(t+1+h). Unknown when the entry session has no open or a suspected corporate action falls inside."""
        if h not in self._fwd:
            o = self.d["open"]
            entry = o.shift(-1)
            exit_ = o.bfill(limit=5).shift(-(1 + h))
            bad = self.d["ca"].astype(float).rolling(h + 1, min_periods=1).max().shift(-(1 + h)).fillna(1).astype(bool)
            self._fwd[h] = (exit_ / entry - 1).mask(bad).to_numpy(dtype=float)
            T = len(self.index)
            exit_pos = np.arange(T) + 1 + h
            valid = (self.index >= self.start) & (exit_pos <= T - 1)
            valid[valid] = self.index[exit_pos[valid]] <= self.end
            self._days[h] = np.flatnonzero(valid)
            f = np.where(self.elig, self._fwd[h], np.nan)
            with np.errstate(all="ignore"):
                self._univ[h] = np.nanmean(f, axis=1)
        return self._fwd[h]

    def days(self, h: int) -> np.ndarray:
        self.fwd(h)
        return self._days[h]

    def evaluate(self, signal: np.ndarray, h: int, *, active: np.ndarray | None = None, gate: np.ndarray | None = None,
                 k: int | None = None, with_ic: bool = False) -> dict:
        """signal: T x N, higher is better. active: sessions on which a book may be formed. gate: T x N extra eligibility."""
        k = k or self.k
        fwd, days, univ = self.fwd(h), self.days(h), self._univ[h]
        elig = self.elig if gate is None else (self.elig & gate)
        picks: dict[int, np.ndarray] = {}
        book = np.full(len(self.index), np.nan)
        ics = []
        for t in days:
            if active is not None and not active[t]:
                continue
            s = signal[t]
            ok = elig[t] & np.isfinite(s)
            n = int(ok.sum())
            if n < max(MIN_NAMES, 3 * k):
                continue
            cand = np.flatnonzero(ok)
            top = cand[np.argpartition(-s[cand], k - 1)[:k]]
            r = fwd[t, top]
            book[t] = np.where(np.isfinite(r), r, 0.0).mean()            # an unfilled or halted pick earns nothing
            picks[t] = top
            if with_ic:
                f = fwd[t, cand]
                good = np.isfinite(f)
                if good.sum() >= MIN_NAMES:
                    a, b = _rank(s[cand][good]), _rank(f[good])
                    ics.append(float(np.corrcoef(a, b)[0, 1]))
        per_offset = []
        for off in range(h):
            dates = days[off::h]
            net, gross, turn, prev = [], [], [], None
            for t in dates:
                if t not in picks:
                    if active is not None and not active[t]:
                        net.append(0.0)                                   # not invested by rule: no excess
                        gross.append(0.0)
                        prev = None
                    continue
                cur = picks[t]
                to = 1.0 if prev is None else 1.0 - len(np.intersect1d(cur, prev)) / k
                prev = cur
                u = univ[t] if np.isfinite(univ[t]) else 0.0
                gross.append(book[t] - u)
                net.append(book[t] - to * self.cost - u)
                turn.append(to)
            if len(net) >= 12:
                x = np.asarray(net)
                sd = x.std(ddof=1)
                per_offset.append({"n": len(x), "mean": float(x.mean()), "sd": float(sd),
                                   "t": float(x.mean() / (sd / math.sqrt(len(x)))) if sd > 0 else 0.0,
                                   "gross": float(np.mean(gross)), "turnover": float(np.mean(turn)) if turn else 0.0,
                                   "hit": float((x > 0).mean()), "first_half": float(x[: len(x) // 2].mean()),
                                   "second_half": float(x[len(x) // 2:].mean()), "series": x})
        if not per_offset:
            return {"status": "INSUFFICIENT_DATA", "t": 0.0, "books": len(picks)}
        m = lambda key: float(np.mean([p[key] for p in per_offset]))  # noqa: E731
        n = int(np.mean([p["n"] for p in per_offset]))
        mean, sd = m("mean"), m("sd")
        x0 = per_offset[0]["series"]
        curve = np.cumsum(x0)
        out = {"status": "OK", "t": m("t"), "n_periods": n, "net_excess_per_period": mean, "gross_excess_per_period": m("gross"),
               "net_excess_annual": mean * 252.0 / h, "gross_excess_annual": m("gross") * 252.0 / h,
               "sharpe_period": mean / sd if sd > 0 else 0.0, "sharpe_annual": (mean / sd) * math.sqrt(252.0 / h) if sd > 0 else 0.0,
               "turnover": m("turnover"), "hit_rate": m("hit"), "first_half": m("first_half"), "second_half": m("second_half"),
               "max_drawdown": float((np.maximum.accumulate(curve) - curve).max()) if len(curve) else 0.0,
               "skew": float(pd.Series(x0).skew()), "kurt": float(pd.Series(x0).kurt() + 3.0), "books": len(picks),
               "p_one_sided": _p_one_sided(m("t"), n - 1)}
        if with_ic and ics:
            ic = np.asarray(ics)[::h] if len(ics) >= h * 12 else np.asarray(ics)
            out["ic_mean"] = float(np.mean(ics))
            out["ic_t"] = float(ic.mean() / (ic.std(ddof=1) / math.sqrt(len(ic)))) if len(ic) > 2 and ic.std() > 0 else 0.0
        return out

    def random_books(self, h: int, *, n: int = 200, seed: int = 11, k: int | None = None) -> dict:
        """Distribution of the annual net excess of randomly chosen books of the same size (full costs)."""
        rng = np.random.default_rng(seed)
        vals = []
        for _ in range(n):
            s = rng.standard_normal(self.elig.shape).astype(np.float32)
            r = self.evaluate(s, h, k=k)
            if r["status"] == "OK":
                vals.append(r["net_excess_annual"])
        v = np.asarray(vals)
        return {"n": len(v), "mean": float(v.mean()), "p05": float(np.quantile(v, 0.05)), "p50": float(np.quantile(v, 0.5)),
                "p95": float(np.quantile(v, 0.95)), "values": v}


def _rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    return r


def _p_one_sided(t: float, df: int) -> float:
    from scipy import stats
    return float(stats.t.sf(t, max(df, 1)))


def deflated_sharpe(sr: float, n: int, skew: float, kurt: float, trial_srs: list[float]) -> dict:
    """Bailey and Lopez de Prado's deflated Sharpe ratio for the best of many trials (per-period Sharpe ratios)."""
    from scipy import stats
    N = max(2, len(trial_srs))
    v = float(np.var(trial_srs, ddof=1)) if len(trial_srs) > 1 else 0.0
    g = 0.5772156649
    sr0 = math.sqrt(v) * ((1 - g) * stats.norm.ppf(1 - 1 / N) + g * stats.norm.ppf(1 - 1 / (N * math.e)))
    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr * sr))
    z = (sr - sr0) * math.sqrt(max(1, n - 1)) / denom
    return {"trials": N, "expected_max_sharpe_by_luck": sr0, "deflated_sharpe_probability": float(stats.norm.cdf(z))}


def benjamini_hochberg(pvals: list[float], q: float = 0.10) -> list[bool]:
    m = len(pvals)
    order = np.argsort(pvals)
    passed = [False] * m
    cut = -1
    for rank, i in enumerate(order, 1):
        if pvals[i] <= q * rank / m:
            cut = rank
    for rank, i in enumerate(order, 1):
        passed[i] = rank <= cut
    return passed


def xrank(x: pd.DataFrame | np.ndarray, elig: np.ndarray) -> np.ndarray:
    """Cross-sectional percentile rank among eligible names (0..1), NaN elsewhere."""
    a = np.where(elig, np.asarray(x, dtype=float), np.nan)
    out = np.full(a.shape, np.nan, dtype=np.float32)
    for t in range(a.shape[0]):
        ok = np.isfinite(a[t])
        n = int(ok.sum())
        if n >= 2:
            out[t, ok] = _rank(a[t, ok]) / (n - 1)
    return out
