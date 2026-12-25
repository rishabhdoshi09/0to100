"""End to end through Service.freeze/settle with the production settlement calendar (25 Dec 2026).

Pending -> confirmed transition, duplicate delivery, restart, and a missing session inside the 10-session horizon,
on real 2026 NSE sessions with synthetic prices (public repo)."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

import research.intelligence.data.nse_calendar as CAL
from product.adaptive import features as FX
from product.adaptive import service as SV

H = CAL.load_holidays()
DAYS = [d.isoformat() for d in (date.fromordinal(o) for o in range(date(2026, 1, 1).toordinal(), date(2026, 12, 25).toordinal()))
        if CAL.is_session(d, H)]
SESSION = DAYS[200]
WINDOW = DAYS[201:211]


class Store:
    def __init__(self, official):
        self._d = [date.fromisoformat(x) for x in official]

    def _dates_on_disk(self):
        return list(self._d)


def _frames(n=40, seed=0, drop=()):
    rng = np.random.default_rng(seed)
    idx = pd.to_datetime(DAYS)
    out = {}
    for j in range(n):
        c = 100 * np.exp(np.cumsum(0.0005 * (j - n / 2) / n + 0.015 * rng.standard_normal(len(idx))))
        o = np.concatenate([[c[0]], c[:-1]])
        f = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99, "close": c,
                          "volume": np.full(len(idx), 1e6)}, index=idx)
        out[f"S{j:02d}"] = f.drop(index=[pd.Timestamp(d) for d in drop]) if drop else f
    return out


def _scan(frames, session):
    recs = []
    for j, (sym, f) in enumerate(sorted(frames.items())):
        px = float(f["close"][f.index <= session].iloc[-1])
        recs.append({"symbol": sym, "price": px, "entry": px * 1.01, "stop": px * 0.95, "target": px * 1.12, "rsi": 55 + j % 20,
                     "avg_vol20": 1e6, "volume_ratio": 1 + (j % 5) / 5, "above_sma50": j % 2 == 0, "above_sma200": j % 3 == 0,
                     "score": 40 + j, "reward_risk": 1.8, "momentum_5d": 1.0, "change_pct": 0.5, "pivot_distance_pct": 1.0 + j / 10,
                     "upside_pct": 11.0, "downside_pct": 6.0, "breakout_conviction": 50, "status": FX.STATUS[j % 3],
                     "verdict": "WATCH", "edge_gated": j % 4 == 0, "signals": [FX.SIGNALS[j % 16], FX.SIGNALS[(j + 5) % 16]]})
    return {"records": recs, "provenance": {"market_session_date": session}, "scanned_at": session + "T12:00:00Z"}


def _settle(base, frames, official, level, today):
    cal, unconfirmed, diag = SV.settlement_calendar(Store(official), today=today, level=level)
    return SV.Service(base).settle(history=lambda s: SV._withhold(frames.get(s), unconfirmed), calendar=cal), diag


def test_pending_then_confirmed_settles_exactly_once_and_survives_restart(tmp_path):
    frames = _frames()
    assert SV.Service(tmp_path).freeze(_scan(frames, SESSION), history=frames.get).get("frozen")
    before = SV.Service(tmp_path).load().ranker.cohorts
    official = DAYS[: 210]                                           # last window session not official yet
    provisional = lambda d: "VENDOR_PROVISIONAL" if d.isoformat() == WINDOW[-1] else "MISSING"   # noqa: E731
    out, diag = _settle(tmp_path, frames, official, provisional, date.fromisoformat(WINDOW[-1]))
    assert out["settled"] == 0 and diag["pending_tail"] == 1         # provisional close never settles
    final = lambda d: "VENDOR_FINAL" if d.isoformat() == WINDOW[-1] else "MISSING"                 # noqa: E731
    out, _ = _settle(tmp_path, frames, official, final, date.fromisoformat(WINDOW[-1]))
    assert out["settled"] == 1 and out["sessions"] == [SESSION]
    mid = SV.Service(tmp_path).load().ranker.cohorts
    assert 0 <= mid - before <= 1
    again, _ = _settle(tmp_path, frames, official, final, date.fromisoformat(WINDOW[-1]))           # duplicate delivery
    assert again["settled"] == 0 and not again.get("recovered")
    fresh = SV.Service(tmp_path).load()                              # restart: state reloads from disk
    assert fresh.ranker.cohorts == mid
    rows = [r for r in (fresh.forward().get("last") or []) if r.get("session") == SESSION]
    assert len(rows) == 1 and rows[0]["window"] == [WINDOW[0], WINDOW[-1]]


def test_missing_session_inside_horizon_waits_then_teaches_nothing_and_is_not_stretched(tmp_path):
    gap = WINDOW[4]
    frames = _frames(drop=(gap,))                                    # every name lost one session
    assert SV.Service(tmp_path).freeze(_scan(frames, SESSION), history=frames.get).get("frozen")
    before = SV.Service(tmp_path).load().ranker.cohorts
    # phase 1: the gap is inside the vendor repair window -> the calendar waits before it (it may still be finalised)
    official = [d for d in DAYS[: 211] if d != gap]
    out, diag = _settle(tmp_path, frames, official, lambda d: "MISSING", date.fromisoformat(WINDOW[-1]))
    assert out["settled"] == 0 and gap in diag["awaiting_repair"]
    # phase 2: past the repair window the gap is permanent -> withheld; the decision closes on the EXACT window
    official = [d for d in DAYS[: 211 + SV.REPAIR_HORIZON + 1] if d != gap]
    out, diag = _settle(tmp_path, frames, official, lambda d: "MISSING", date.fromisoformat(official[-1]))
    assert gap in diag["unconfirmed_interior"] and out["settled"] == 1
    row = [r for r in (SV.Service(tmp_path).forward().get("last") or []) if r.get("session") == SESSION][0]
    assert row["admissible"] is False and row["window"] == [WINDOW[0], WINDOW[-1]]
    assert SV.Service(tmp_path).load().ranker.cohorts == before      # teaches nothing
