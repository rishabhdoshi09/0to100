"""Features of one evening's exploration cohort, computed the same way in the live service and in the historical seed.

Everything is known at the close of the scan's session. Scanner fields come from the scan record; six price-history
fields come from the official price store (or, for the seed, from the replay panel). Each feature is ranked inside
the cohort to [-0.5, 0.5]; a missing value is neutral (0), and the share of missing cells is reported so the
caller can treat a hollow cohort as a data-integrity failure.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

SIGNALS = ("PULLBACK_SUPPORT", "CUP_HANDLE", "MOMENTUM", "POCKET_PIVOT", "PRE_BREAKOUT", "ASC_TRIANGLE", "ACCUMULATION", "VOL_SQUEEZE",
           "NR7_COIL", "FLAT_BASE", "DOUBLE_BOTTOM", "GOLDEN_CROSS", "VCP", "BREAKOUT_RES", "BREAKOUT_52W", "HIGH_TIGHT_FLAG")
STATUS = ("Watch for breakout", "Wait for pullback", "Watch")
SCAN_NUM = ("score", "rsi", "volume_ratio", "reward_risk", "momentum_5d", "change_pct", "pivot_distance_pct", "upside_pct",
            "downside_pct", "breakout_conviction", "desk_score")
SCAN_FLAG = ("above_sma50", "above_sma200", "chase_risk")
HISTORY = ("mom_12_1", "mom_6_1", "high_252", "low_vol_60", "run_up_5", "run_up_20")
LIVE_FEATURES = SCAN_NUM + SCAN_FLAG + ("log_turnover",) + HISTORY + tuple(f"sig_{s}" for s in SIGNALS) + tuple(f"st_{i}" for i in range(len(STATUS)))


def _f(x) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def history_features(frame, session: str) -> dict[str, float]:
    """Six price-history fields from one name's official daily bars dated on or before `session`."""
    out = {k: float("nan") for k in HISTORY}
    if frame is None or not len(frame):
        return out
    try:
        keep = [str(i)[:10] <= session for i in frame.index]
        c = frame["close"].to_numpy(dtype=float)[keep]
        h = frame["high"].to_numpy(dtype=float)[keep]
    except Exception:
        return out
    c = c[np.isfinite(c)]
    n = len(c)
    if n >= 253 and c[-253] > 0:
        out["mom_12_1"] = c[-22] / c[-253] - 1
    if n >= 127 and c[-127] > 0:
        out["mom_6_1"] = c[-22] / c[-127] - 1
    if n >= 200:
        hi = np.nanmax(h[-252:])
        out["high_252"] = c[-1] / hi if hi > 0 else float("nan")
    if n >= 50:
        r = np.diff(c[-61:]) / c[-61:-1]
        out["low_vol_60"] = -float(np.std(r, ddof=1))
    if n >= 6 and c[-6] > 0:
        out["run_up_5"] = c[-1] / c[-6] - 1
    if n >= 21 and c[-21] > 0:
        out["run_up_20"] = c[-1] / c[-21] - 1
    return out


def raw_row(record: Mapping[str, Any], desk_score: float, hist: Mapping[str, float]) -> list[float]:
    price = _f(record.get("price"))
    turnover = _f(record.get("avg_vol20")) * (price if price == price else _f(record.get("entry")))
    signals = {str(s) for s in (record.get("signals") or [])}
    row = [_f(record.get(k)) if k != "desk_score" else float(desk_score) for k in SCAN_NUM]
    row += [float(bool(record.get(k))) for k in SCAN_FLAG]
    row.append(math.log10(max(turnover, 1.0)) if turnover == turnover else float("nan"))
    row += [float(hist.get(k, float("nan"))) for k in HISTORY]
    row += [float(s in signals) for s in SIGNALS]
    row += [float(str(record.get("status") or "") == s) for s in STATUS]
    return row


def rank_matrix(raw: np.ndarray) -> tuple[np.ndarray, float]:
    """Each column ranked within the cohort to [-0.5, 0.5] (ties share a rank); missing -> 0. Returns the missing share."""
    raw = np.asarray(raw, dtype=float)
    n, m = raw.shape if raw.ndim == 2 else (0, len(LIVE_FEATURES))
    out = np.zeros((n, m))
    missing = float((~np.isfinite(raw)).mean()) if raw.size else 1.0
    for j in range(m):
        col = raw[:, j]
        ok = np.isfinite(col)
        k = int(ok.sum())
        if k < 2:
            continue
        order = np.argsort(col[ok], kind="mergesort")
        ranks = np.empty(k)
        ranks[order] = np.arange(1, k + 1)
        vals = col[ok]
        for v in np.unique(vals):                                   # average rank for ties, as pandas rank(pct=True)
            sel = vals == v
            if sel.sum() > 1:
                ranks[sel] = ranks[sel].mean()
        out[ok, j] = ranks / k - 0.5
    return out, missing


def setups(record: Mapping[str, Any]) -> list[str]:
    have = {str(s) for s in (record.get("signals") or [])}
    return [s for s in SIGNALS if s in have]


def cohort(records: Sequence[Mapping[str, Any]], session: str, *, rank: Callable[[Mapping[str, Any]], Mapping[str, Any]],
           ready: Callable[[Mapping[str, Any]], bool], history: Callable[[str], Any] | None = None) -> dict:
    """The exploration-eligible candidates of one scan, in symbol order, with ranked features and the fixed benchmark score."""
    rows = {}
    for r in records:
        sym = str(r.get("symbol") or "").upper()
        if not sym:
            continue
        rk = rank(r)
        if rk.get("eligible"):
            rows[sym] = (r, float(rk.get("score") or 0.0))
    symbols = sorted(rows)
    raw, bench, plans, sets = [], [], [], []
    for sym in symbols:
        r, score = rows[sym]
        hist = history_features(history(sym), session) if history else {}
        raw.append(raw_row(r, score, hist))
        bench.append((1000.0 if ready(r) else 0.0) + score)
        plans.append([_f(r.get("entry")), _f(r.get("stop")), _f(r.get("target"))])
        sets.append(setups(r))
    raw_m = np.asarray(raw, dtype=float).reshape(len(symbols), len(LIVE_FEATURES))
    X, missing = rank_matrix(raw_m)
    mom = raw_m[:, LIVE_FEATURES.index("mom_12_1")] if len(symbols) else np.zeros(0)
    return {"symbols": symbols, "X": X, "bench": np.asarray(bench, dtype=float), "plans": plans, "setups": sets,
            "missing_share": missing, "mom_12_1": [None if not math.isfinite(v) else float(v) for v in mom]}
