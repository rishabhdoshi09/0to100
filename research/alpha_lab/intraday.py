"""Intraday programme: opening-range, gap, VWAP and intraday-momentum mechanisms on held 30-minute bars.

    PYTHONPATH=. python -m research.alpha_lab.intraday search    # window A; freezes the selection
    PYTHONPATH=. python -m research.alpha_lab.intraday test      # window B, once

Data: 30-minute bars from 3 January 2022 for the Nifty 50 and Nifty Bank indices and 150 liquid F&O names
(today's F&O list, ranked on 2021 turnover: names that left F&O before today are missing).
Window A 2022-01-03 .. 2023-06-30 (search), window B 2023-07-03 .. 2024-10-31 (one test). Nothing later is read.

Stock rules: each day the K names with the strongest signal are bought at the open of the bar AFTER the
signal is known and sold at the stated exit; the result is their mean return minus costs minus the
equal-weight return of all names over the same interval. Costs: intraday 0.20% round trip (core.costs MIS
plus slippage), overnight 0.32% (delivery). Index rules: long or short the index for the interval by the
sign of the signal, cost 0.06% round trip (futures charges plus slippage; a stated assumption, since no
historical futures quotes are held: the index level stands in for the future).
Every evaluated rule and direction is a counted trial. A pass on B is a LEAD, never a confirmation.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from core.costs import round_trip_cost_pct
from research.alpha_lab import evaluate as EV
from research.alpha_lab import panel as P

PROGRAMME = "alpha-lab-intraday-v1"
A = ("2022-01-03", "2023-06-30")
B = ("2023-07-03", "2024-10-31")
K = 10
BARS = 13
COST_MIS = round_trip_cost_pct("MIS") / 100.0
COST_CNC = round_trip_cost_pct("CNC") / 100.0
COST_INDEX = 0.0006
T_MIN = 2.5
MAX_TESTS = 6
Q = 0.10
INDEX_KEYS = ("NSE_INDEX|Nifty 50", "NSE_INDEX|Nifty Bank")


def root() -> Path:
    return P.cache_dir().parent / "discovery" / PROGRAMME


def load(end: str) -> dict:
    """Arrays shaped (days, 13 bars, names). A day is kept only if the Nifty has all 13 bars."""
    series = P._series(P.intraday_root(), "minutes", 30, field="timestamp")
    keys = sorted(series)
    frames = {}
    for i, f in enumerate(P.FIELDS):
        frames[f] = pd.DataFrame({k: pd.Series({ts: v[i] for ts, v in s.items()}, dtype=float) for k, s in series.items()})
    idx = pd.to_datetime(frames["close"].index.str.slice(0, 19))
    for f in frames:
        frames[f].index = idx
        frames[f] = frames[f].sort_index()
        frames[f] = frames[f][frames[f].index <= pd.Timestamp(end) + pd.Timedelta(days=1)]
    ref = frames["close"][INDEX_KEYS[0]].dropna()
    per_day = ref.groupby(ref.index.normalize()).size()
    days = per_day[per_day == BARS].index
    stamps = [f"{h:02d}:{m:02d}" for h, m in ((9, 15), (9, 45), (10, 15), (10, 45), (11, 15), (11, 45), (12, 15), (12, 45),
                                              (13, 15), (13, 45), (14, 15), (14, 45), (15, 15))]
    ok = ref[ref.index.strftime("%H:%M").isin(stamps)]
    per_day = ok.groupby(ok.index.normalize()).size()
    days = per_day[per_day == BARS].index
    out = {"days": days, "keys": keys, "stamps": stamps}
    full = pd.DatetimeIndex([d + pd.Timedelta(s + ":00") for d in days for s in stamps])
    for f in P.FIELDS:
        out[f] = frames[f].reindex(full)[keys].to_numpy(dtype=float).reshape(len(days), BARS, len(keys))
    out["stock"] = np.array([k not in INDEX_KEYS for k in keys])
    return out


def stock_signals(d: dict) -> dict[str, tuple]:
    """name -> (signal by day and name, entry bar, exit code, cost). Exit codes: bar index (its open) or 'next_open'."""
    O, H, L, C, V = (d[f][:, :, d["stock"]] for f in P.FIELDS)
    prev_close = np.vstack([np.full((1, C.shape[2]), np.nan), C[:-1, -1, :]])
    gap = O[:, 0] / prev_close - 1
    first = C[:, 0] / O[:, 0] - 1
    two = C[:, 1] / O[:, 0] - 1
    typ = (H + L + C) / 3
    cumv = np.cumsum(V, axis=1)
    vwap = np.cumsum(typ * V, axis=1) / np.where(cumv > 0, cumv, np.nan)
    or_hi, or_lo = H[:, :2].max(axis=1), L[:, :2].min(axis=1)
    rng = np.where(or_hi > or_lo, or_hi - or_lo, np.nan)
    v0 = V[:, 0]
    relvol = v0 / pd.DataFrame(v0).shift(1).rolling(20, min_periods=10).median().to_numpy()
    last_hour = C[:, -1] / O[:, 10] - 1
    cl = (C[:, -1] - L.min(axis=1)) / np.where(H.max(axis=1) > L.min(axis=1), H.max(axis=1) - L.min(axis=1), np.nan)
    day_so_far = lambda k: C[:, k] / O[:, 0] - 1  # noqa: E731
    LAST = BARS - 1
    return {
        "first_30m_momentum": (first, 1, LAST, COST_MIS), "first_60m_momentum": (two, 2, LAST, COST_MIS),
        "gap_and_go": (gap, 1, LAST, COST_MIS), "gap_and_go_to_midday": (gap, 1, 7, COST_MIS),
        "gap_with_first_bar": (np.where(np.sign(gap) == np.sign(first), gap + first, np.nan), 1, LAST, COST_MIS),
        "opening_range_breakout": ((C[:, 3] - or_hi) / rng, 4, LAST, COST_MIS),
        "opening_range_position": ((C[:, 3] - or_lo) / rng, 4, LAST, COST_MIS),
        "vwap_distance_1115": (C[:, 4] / vwap[:, 4] - 1, 5, LAST, COST_MIS),
        "vwap_distance_1315": (C[:, 8] / vwap[:, 8] - 1, 9, LAST, COST_MIS),
        "first_bar_volume_surge": (relvol * np.sign(first), 1, LAST, COST_MIS),
        "first_bar_volume_attention": (relvol, 1, LAST, COST_MIS),
        "midday_momentum_last_hour": (day_so_far(9), 10, LAST, COST_MIS),
        "morning_momentum_afternoon": (day_so_far(5), 6, LAST, COST_MIS),
        "last_hour_strength_overnight": (last_hour, "close", "next_open", COST_CNC),
        "close_location_overnight": (cl, "close", "next_open", COST_CNC),
        "day_return_overnight": (day_so_far(LAST), "close", "next_open", COST_CNC),
    }


def eval_stock(d: dict, spec: tuple, sign: int, lo: int, hi: int, k: int = K) -> dict:
    sig, entry, exit_, cost = spec
    O, C = d["open"][:, :, d["stock"]], d["close"][:, :, d["stock"]]
    if entry == "close":
        px_in = C[:, -1]
        px_out = np.vstack([O[1:, 0], np.full((1, O.shape[2]), np.nan)])
    else:
        px_in, px_out = O[:, entry], O[:, exit_]
    ret = px_out / px_in - 1
    xs = []
    for t in range(lo, hi):
        s = sig[t] * sign
        ok = np.isfinite(s) & np.isfinite(ret[t])
        if ok.sum() < 3 * k:
            continue
        cand = np.flatnonzero(ok)
        top = cand[np.argpartition(-s[cand], k - 1)[:k]]
        xs.append(ret[t, top].mean() - cost - ret[t, cand].mean())
    return _stats(np.asarray(xs))


def index_signals(d: dict, j: int) -> dict[str, tuple]:
    O, C = d["open"][:, :, j], d["close"][:, :, j]
    prev = np.concatenate([[np.nan], C[:-1, -1]])
    gap, first = O[:, 0] / prev - 1, C[:, 0] / O[:, 0] - 1
    LAST = BARS - 1
    prev_last_hour = np.concatenate([[np.nan], C[:-1, -1] / O[:-1, 10] - 1])
    return {
        "first_30m_to_last_30m": (first, O[:, LAST], C[:, LAST]), "first_30m_to_rest_of_day": (first, O[:, 1], O[:, LAST]),
        "gap_to_rest_of_day": (gap, O[:, 1], O[:, LAST]), "gap_plus_first_to_last_30m": (gap + first, O[:, LAST], C[:, LAST]),
        "first_hour_to_afternoon": (C[:, 1] / O[:, 0] - 1, O[:, 2], O[:, LAST]),
        "morning_to_last_hour": (C[:, 9] / O[:, 0] - 1, O[:, 10], C[:, LAST]),
        "previous_last_hour_to_first_hour": (prev_last_hour, O[:, 0], C[:, 1]),
    }


def eval_index(spec: tuple, sign: int, lo: int, hi: int) -> dict:
    sig, px_in, px_out = spec
    r = (px_out / px_in - 1)[lo:hi]
    s = np.sign(sig[lo:hi]) * sign
    ok = np.isfinite(r) & np.isfinite(s) & (s != 0)
    return _stats(s[ok] * r[ok] - COST_INDEX)


def _stats(x: np.ndarray) -> dict:
    if len(x) < 60:
        return {"status": "INSUFFICIENT_DATA", "t": 0.0}
    sd = x.std(ddof=1)
    t = float(x.mean() / (sd / math.sqrt(len(x)))) if sd > 0 else 0.0
    h = len(x) // 2
    return {"status": "OK", "t": t, "n_days": len(x), "net_per_day": float(x.mean()), "net_annual": float(x.mean() * 252),
            "hit_rate": float((x > 0).mean()), "first_half": float(x[:h].mean()), "second_half": float(x[h:].mean()),
            "p_one_sided": EV._p_one_sided(t, len(x) - 1)}


def _trials(d: dict, lo: int, hi: int, only: set | None = None) -> list[dict]:
    out = []
    for name, spec in stock_signals(d).items():
        for sign in (1, -1):
            key = f"stocks:{name}:{'+' if sign > 0 else '-'}"
            if only is None or key in only:
                out.append({"key": key, "kind": "stocks", "rule": name, "sign": sign, **eval_stock(d, spec, sign, lo, hi)})
    for ik in INDEX_KEYS:
        j = d["keys"].index(ik)
        for name, spec in index_signals(d, j).items():
            for sign in (1, -1):
                key = f"{ik.split('|')[1]}:{name}:{'+' if sign > 0 else '-'}"
                if only is None or key in only:
                    out.append({"key": key, "kind": "index", "rule": name, "sign": sign, **eval_index(spec, sign, lo, hi)})
    return out


def _span(d: dict, w: tuple) -> tuple[int, int]:
    days = d["days"]
    return int(np.searchsorted(days, pd.Timestamp(w[0]))), int(np.searchsorted(days, pd.Timestamp(w[1]), side="right"))


def search() -> dict:
    out = root()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "selection.json").exists():
        raise SystemExit("REFUSING: the selection for this programme is already frozen")
    d = load(A[1])
    lo, hi = _span(d, A)
    trials = _trials(d, lo, hi)
    ok = sorted((t for t in trials if t["status"] == "OK"), key=lambda t: -t["t"])
    chosen, rules = [], set()
    for t in ok:
        if len(chosen) >= MAX_TESTS or t["t"] < T_MIN:
            break
        if t["first_half"] > 0 and t["second_half"] > 0 and (t["kind"], t["rule"]) not in rules:
            chosen.append(t)
            rules.add((t["kind"], t["rule"]))
    sel = {"programme": PROGRAMME, "frozen_utc": datetime.now(timezone.utc).isoformat(), "window_a": A, "window_b": B,
           "rules": {"t_min": T_MIN, "max_tests": MAX_TESTS, "q": Q, "k": K}, "candidates": chosen}
    sel["sha256"] = hashlib.sha256(json.dumps(sel, sort_keys=True).encode()).hexdigest()
    rep = {"programme": PROGRAMME, "evidence_class": "HISTORICAL SEARCH · WINDOW A · NOT A CONFIRMATION", "window": A,
           "run_utc": datetime.now(timezone.utc).isoformat(), "trials": len(trials), "days": hi - lo, "names": int(d["stock"].sum()),
           "costs": {"intraday_stock": COST_MIS, "overnight_stock": COST_CNC, "index": COST_INDEX},
           "ranked": [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in t.items()} for t in ok], "selected_for_b": len(chosen)}
    (out / "stage_a.json").write_text(json.dumps(rep, indent=1))
    (out / "selection.json").write_text(json.dumps(sel, indent=1))
    return rep


def test() -> dict:
    out = root()
    if (out / "stage_b.json").exists():
        raise SystemExit("REFUSING: window B was already read for this programme")
    sel = json.loads((out / "selection.json").read_text())
    (out / "stage_b.json").write_text(json.dumps({"status": "RUNNING", "selection_sha256": sel["sha256"]}))
    d = load(B[1])
    lo, hi = _span(d, B)
    res = _trials(d, lo, hi, only={c["key"] for c in sel["candidates"]})
    a_by = {c["key"]: c for c in sel["candidates"]}
    passed = EV.benjamini_hochberg([r.get("p_one_sided", 1.0) for r in res], Q) if res else []
    for r, ok in zip(res, passed):
        r["a"] = {k: a_by[r["key"]].get(k) for k in ("t", "net_annual", "n_days")}
        r["bh_pass"] = bool(ok)
        net = r.get("net_annual") or 0.0
        r["verdict"] = "LEAD" if ok and net > 0 else "REJECTED" if net <= 0 else "INCONCLUSIVE"
    rep = {"programme": PROGRAMME, "evidence_class": "HISTORICAL TEST · WINDOW B · NOT A CONFIRMATION", "window": B, "status": "COMPLETE",
           "run_utc": datetime.now(timezone.utc).isoformat(), "selection_sha256": sel["sha256"], "tested": len(res),
           "leads": sum(r["verdict"] == "LEAD" for r in res), "q": Q,
           "results": [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in res]}
    (out / "stage_b.json").write_text(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    rep = search() if (sys.argv[1] if len(sys.argv) > 1 else "search") == "search" else test()
    print(json.dumps({k: v for k, v in rep.items() if k not in ("ranked", "results")}, indent=1))
    for t in (rep.get("ranked") or rep.get("results") or [])[:14]:
        print({k: t.get(k) for k in ("key", "t", "net_annual", "n_days", "first_half", "second_half", "verdict", "bh_pass", "a")})
