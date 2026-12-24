"""Replicated lead evidence for cards and frozen decisions (PR-2026-12-25-LEADS-ERA).

Three frozen native-discovery primitives replicated out of era (2014-01 → 2019-09, Holm over 5, one look) after their
2019–2024 discovery: ``max5_of_21`` (lottery profile, worse), ``overnight_mean_21`` (overnight drift, worse) and
``reversal_5`` (better), plus their equal-rank composite (rank IC +0.062). The information is asymmetric: the worst
composite quintile earned ~7%/yr less than the eligible basket; a rebalanced top-quintile book did NOT survive Indian
costs. So this module produces EVIDENCE, never a trade: a card in the worst quintile carries a CONFLICTING item, the
best quintile a SUPPORTING one, and every frozen decision records the values so the overlay can be evaluated on settled
counterfactual outcomes before it is ever allowed to change an entry.

Point in time: values use bars up to and including the scan session's close, the frozen definitions of
``research.native_discovery.primitives`` (re-implemented here, equality tested) and its eligibility rule (trailing 20-session median turnover ≥ ₹1 crore).
Ranks are taken over the eligible names of that session only.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable, Mapping

import numpy as np
import pandas as pd

LEADS = (("max5_of_21", -1), ("overnight_mean_21", -1), ("reversal_5", 1))
WINDOW = 80                       # sessions of history read per symbol (21-session features + 20-session turnover)
REGISTRATION = "PR-2026-12-25-LEADS-ERA"
EVIDENCE_CLASS = "BACKTEST"            # canonical class (product.evidence_class): historical, never market evidence
MIN_ELIGIBLE = 50


def _wide(frames: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame] | None:
    cols = {"ret": {}, "gap_ret": {}, "intraday": {}, "turnover_lacs": {}}
    for sym, df in frames.items():
        if df is None or len(df) < 25:
            continue
        d = df.tail(WINDOW + 1).copy()
        idx = pd.to_datetime(d["date"]) if "date" in d.columns else pd.to_datetime(d.index)
        close, opn, vol = (pd.Series(d[c].to_numpy(dtype=float), index=idx) for c in ("close", "open", "volume"))
        prev = close.shift(1)
        good = (close > 0) & (opn > 0) & (prev > 0)
        cols["ret"][sym] = (close / prev - 1).where(good)
        cols["gap_ret"][sym] = (opn / prev - 1).where(good)
        cols["intraday"][sym] = (close / opn - 1).where(good)
        cols["turnover_lacs"][sym] = close * vol / 1e5
    if not cols["ret"]:
        return None
    wide = {k: pd.DataFrame(v).sort_index() for k, v in cols.items()}
    idx = wide["ret"].index
    return {k: v.reindex(idx) for k, v in wide.items()}


def _rolling_topk_mean(x: pd.DataFrame, window: int, k: int, chunk: int = 250) -> pd.DataFrame:
    """Same arithmetic as research.native_discovery.primitives._rolling_topk_mean (frozen; equality is tested).
    Product code does not import the research package: its static closure is part of research code identity."""
    arr = x.to_numpy(dtype=float)
    T, N = arr.shape
    out = np.full((T, N), np.nan)
    if T < window:
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    for c0 in range(0, N, chunk):
        sub = arr[:, c0:c0 + chunk]
        win = np.lib.stride_tricks.sliding_window_view(sub, window, axis=0)
        filled = np.where(np.isnan(win), -np.inf, win)
        top = np.sort(filled, axis=2)[:, :, -k:]
        valid = np.isfinite(top).all(axis=2) & (np.isfinite(win).sum(axis=2) >= window - 3)
        m = np.where(valid, np.where(np.isfinite(top), top, 0).mean(axis=2), np.nan)
        out[window - 1:, c0:c0 + chunk] = m
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def compute(name: str, wide: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """The three replicated primitives, identical to research.native_discovery.primitives.compute (tested)."""
    if name == "overnight_mean_21":
        return wide["gap_ret"].rolling(21, min_periods=15).mean()
    if name == "reversal_5":
        return -np.log1p(wide["ret"]).rolling(5, min_periods=5).sum()
    if name == "max5_of_21":
        return _rolling_topk_mean(wide["ret"], 21, 5)
    raise KeyError(name)


def lead_scores(frames: Mapping[str, pd.DataFrame], session: str | None = None) -> dict[str, dict[str, Any]]:
    """{symbol: lead evidence} for the latest common session (or ``session``) of ``frames``."""
    wide = _wide(frames)
    if wide is None:
        return {}
    if session is not None:
        cut = pd.Timestamp(session)
        wide = {k: v[v.index <= cut] for k, v in wide.items()}
    if not len(wide["ret"].index):
        return {}
    day = wide["ret"].index[-1]
    med = wide["turnover_lacs"].rolling(20, min_periods=15).median().iloc[-1]
    eligible = (med >= 100.0) & wide["ret"].iloc[-1].notna()
    raw = {name: compute(name, wide).iloc[-1] for name, _ in LEADS}
    names = eligible[eligible].index
    if len(names) < MIN_ELIGIBLE:
        return {}
    pct = {name: (d * raw[name][names]).rank(pct=True) for name, d in LEADS}
    comp = pd.concat(pct.values(), axis=1)
    composite = comp.mean(axis=1).where(comp.notna().all(axis=1))      # all three (registered >= 3 of 4, delivery absent)
    q = composite.rank(pct=True)
    out: dict[str, dict[str, Any]] = {}
    for sym in wide["ret"].columns:
        is_el = bool(sym in names)
        c = float(composite.get(sym)) if is_el and np.isfinite(composite.get(sym, np.nan)) else None
        qq = float(q.get(sym)) if c is not None else None
        out[sym] = {
            "session": str(day.date()), "eligible": is_el, "registration": REGISTRATION, "evidence_class": EVIDENCE_CLASS,
            "max5_of_21": _r(raw["max5_of_21"].get(sym)), "overnight_mean_21": _r(raw["overnight_mean_21"].get(sym)),
            "reversal_5": _r(raw["reversal_5"].get(sym)),
            "composite_pct": None if qq is None else round(qq, 4),
            "quintile": None if qq is None else int(min(5, 1 + int(qq * 5 - 1e-9))),
            "universe_n": int(len(names)),
        }
    return out


def _r(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(f, 6) if np.isfinite(f) else None


def attach_to_records(records: Iterable[dict], symbols: Iterable[str],
                      loader: Callable[[str], pd.DataFrame | None], session: str | None = None) -> dict[str, Any]:
    """Compute over the scan universe (``symbols``) and add ``record["leads"]``. Never raises; returns a summary."""
    try:
        frames = {}
        for s in symbols:
            try:
                df = loader(str(s).upper())
            except Exception:
                df = None
            if df is not None and len(df):
                frames[str(s).upper()] = df
        scores = lead_scores(frames, session)
        n = 0
        for rec in records:
            ev = scores.get(str(rec.get("symbol") or "").upper())
            if ev is not None:
                rec["leads"] = ev
                n += 1
        some = next(iter(scores.values()), {})
        return {"status": "OK" if scores else "UNAVAILABLE", "records_tagged": n, "universe_n": some.get("universe_n"),
                "session": some.get("session"), "registration": REGISTRATION}
    except Exception as exc:                          # evidence is optional; a scan never fails for it
        return {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"[:200]}


def evidence_item(leads: Mapping[str, Any] | None) -> tuple[str, str, str] | None:
    """(direction, label, detail) for a card, or None when the lead says nothing (quintiles 2–4 or ineligible)."""
    if not isinstance(leads, Mapping) or leads.get("quintile") is None:
        return None
    q = int(leads["quintile"])
    detail = (f"Composite percentile {leads.get('composite_pct')}, session {leads.get('session')}; "
              f"{REGISTRATION}: replicated 2014–2019 after 2019–2024 discovery (rank IC +0.062). "
              "Ranking evidence only; a standalone book did not beat costs.")
    if q == 1:
        return ("conflicting", "Lottery / overnight-drift profile: worst lead quintile (historically ~7%/yr below the basket)", detail)
    if q == 5:
        return ("supporting", "Best lead quintile (low lottery profile, no overnight drift, short-term pullback)", detail)
    return None
