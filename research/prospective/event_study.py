"""Matched event study for tactical (1-10 session) candidates: net abnormal return of event stocks against
matched non-event stocks, with date-clustered inference and an anytime-valid e-process.

- **Event clock:** an event known by the close of session t is entered at the next open (open-to-close of t+1,
  then close-to-close to t+h).
- **Matched controls:** for each event name, the k nearest non-event names that day in standardised exposure
  space (beta, volatility, liquidity and statistical-sector loadings, all from data up to t). Matching removes
  the sector and risk shocks event names share, so the abnormal return's variance falls.
- **Costs:** the round trip at the slot size plus an event-day spread surcharge, charged to the event leg only
  (controls are a benchmark, not a trade).
- **Inference:** events on the same date share shocks, so per-date averages are the unit (date clustering); a
  one-sided t-test across dates for a single look, and a betting e-process on clipped per-date values for
  anytime validity.

Nothing here reads outcomes before an event's registration; prospective use only. Synthetic known-answer
tests: ``tests/test_event_study.py``.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from research.prospective import eprocess as E


def forward_return(ret: pd.DataFrame, entry_ret: pd.DataFrame, t: int, h: int) -> pd.Series:
    """Entry at the open of t+1 (open-to-close), then close-to-close through t+h."""
    if t + h >= len(ret):
        return pd.Series(dtype=float)
    first = entry_ret.iloc[t + 1]
    rest = ret.iloc[t + 2: t + h + 1]
    return (1 + first.fillna(0)) * (1 + rest.fillna(0)).prod() - 1


def match(exposures: pd.DataFrame, event_names: list, k: int = 5) -> dict:
    X = exposures.apply(lambda s: (s - s.mean()) / (s.std() or 1)).fillna(0.0)
    pool = X.index.difference(event_names)
    out = {}
    if not len(pool):
        return out
    P = X.loc[pool].to_numpy()
    for e in event_names:
        if e not in X.index:
            continue
        d = ((P - X.loc[e].to_numpy()) ** 2).sum(axis=1)
        out[e] = list(pool[np.argsort(d)[:k]])
    return out


def study(events: list[tuple], ret: pd.DataFrame, entry_ret: pd.DataFrame, exposures_at, *, h: int = 5,
          k: int = 5, round_trip: float = 0.00456, event_spread: float = 0.0020, alpha: float = 0.05) -> dict:
    """``events``: [(session Timestamp, isin)]; ``exposures_at(t_index)`` -> DataFrame of exposures known at t."""
    pos = {s: i for i, s in enumerate(ret.index)}
    by_date: dict = {}
    for s, isin in events:
        if s in pos:
            by_date.setdefault(pos[s], []).append(isin)
    rows = []
    for t, names in sorted(by_date.items()):
        fwd = forward_return(ret, entry_ret, t, h)
        if fwd.empty:
            continue
        expo = exposures_at(t)
        m = match(expo, names, k)
        per = []
        for e in names:
            if e not in fwd.index or not np.isfinite(fwd.get(e, np.nan)) or e not in m:
                continue
            ctrl = fwd.reindex(m[e]).dropna()
            if len(ctrl) == 0:
                continue
            per.append({"matched": float(fwd[e] - ctrl.mean()) - round_trip - event_spread,
                        "vs_market": float(fwd[e] - fwd.mean()) - round_trip - event_spread})
        if per:
            rows.append({"t": t, "events": len(per), "matched": float(np.mean([p["matched"] for p in per])),
                         "vs_market": float(np.mean([p["vs_market"] for p in per]))})
    out = {"dates": len(rows), "events": int(sum(r["events"] for r in rows)), "h": h}
    for key in ("matched", "vs_market"):
        x = np.array([r[key] for r in rows])
        if len(x) >= 3:
            t_ = float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x))))
            K = E.betting_eprocess(np.clip(x / 0.2, -1, 1))       # per-date net CAR scaled into [-1, 1]
            out[key] = {"mean_net": float(x.mean()), "sd": float(x.std(ddof=1)), "t": t_,
                        "p_one_sided": float(1 - stats.t.cdf(t_, len(x) - 1)), "e_value": float(K[-1]),
                        "anytime_reject": bool(K.max() >= 1 / alpha)}
        else:
            out[key] = {"mean_net": float(x.mean()) if len(x) else None}
    return out


def events_needed(effect: float, sd_per_date: float, power: float = 0.8, alpha: float = 0.05) -> int:
    """Event-dates needed for a one-sided t-test to reach ``power`` (normal approximation)."""
    z = stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)
    return int(math.ceil((z * sd_per_date / effect) ** 2)) if effect > 0 else 10 ** 9
