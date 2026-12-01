"""D9 structure re-run, Upstox-only (pre-registered: docs/research/d9_structure_rerun_prereg_2026-12-01.md).

A measurement of portfolio STRUCTURE with no signal. It replaces the pre-fix
stock-level figures of ``core_active_assessment_2026-11-30.md``, whose inputs
were held NSE files (D2 unresolved), with an index model:

* the core is an index ETF leg (``index + DY - TD``), as ``allocation.core_nav``;
* the no-skill active sleeve holds ``n`` slots in a SLEEVE PROXY index, reset
  every ``H`` sessions to FIXED rupee caps (``min(₹10k, sleeve equity / n)``,
  the QT-C5-10 fix), paying half the round trip on each sale and purchase;
* idle cash earns 0; the benchmark is the Nifty 500 proxy ``Nifty 500 + DY − 0.72%``.

**Amendment (1 Dec, before any result was computed):** Upstox serves the
Nifty500 EW index only from 2024-12-17, so the registered sleeve proxy does not
exist for W1/W2. The primary sleeve proxy is the Nifty 500 itself (no skill =
the benchmark's return before costs: pure structure); NIFTY500 MULTICAP (Track 1
store, 0 requests) and Nifty500 EW (its own short span) are sensitivity rows.

Idiosyncratic dispersion of a 5-name book is NOT modelled. With every slot
filled (``fill=1``) and no stops this is the most favourable case for the
active structures.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from research import allocation as al

N50, N500, EW = "NSE_INDEX|Nifty 50", "NSE_INDEX|Nifty 500", "NSE_INDEX|Nifty500 EW"
MULTICAP = "NSE_INDEX|NIFTY500 MULTICAP"     # Track 1 store, 0 requests
EW_FIRST = "2024-12-17"                      # first Upstox bar of Nifty500 EW (measured 1 Dec 2026)
FETCH_KEYS = (N50, EW)                    # Nifty 500 is read from the Track 1 store (0 requests)
START = date(2005, 1, 1)
MAX_REQUESTS = 8
TD = {"n50": 0.0021, "n500": 0.0072}
PROXY_TD = 0.0072
PRIMARY = {"dy": 0.012, "reset_every": 60, "rt_cost": 0.00456, "fill": 1.0}
SENSITIVITY = {"dy": (0.0, 0.016), "reset_every": (20, 120), "rt_cost": (0.00376, 0.00676), "fill": (0.8,)}
# name -> (core leg or None, core rupees, sleeve rupees, active slots); identical to the original runner
STRUCTURES = {
    "S0 approved: 5 active x Rs10k, rest cash": (None, 0, 100_000, 5),
    "S5 allowed today: Nifty 50 ETF Rs10k + 4 active": ("n50", 10_000, 90_000, 4),
    "S1 Nifty 50 core Rs50k + 5 active (limit change)": ("n50", 50_000, 50_000, 5),
    "S2 Nifty 500 core Rs50k + 5 active (limit change)": ("n500", 50_000, 50_000, 5),
    "S3 Nifty 50 core Rs70k + 3 active (limit change)": ("n50", 70_000, 30_000, 3),
    "S4 Nifty 50 core Rs100k, no active (limit change)": ("n50", 100_000, 0, 0),
}
WINDOWS = {"W1 2015-01..2019-09": ("2015-01-01", "2019-09-30"), "W2 2020-01..2025-09": ("2020-01-01", "2025-09-30")}


def sleeve_nav(ret: pd.Series, capital: float, n_slots: int, *, slot: float = al.SLOT, reset_every: int = 60,
               rt_cost: float = 0.00456, fill: float = 1.0,
               slot_share: float | None = None) -> tuple[pd.Series, pd.Series, float]:
    """No-skill sleeve on a proxy's daily returns. ``ret`` is indexed by session; its FIRST value is ignored
    (the first session is the entry at that day's close).

    Every ``reset_every`` sessions (and on the first) all slots are sold and re-bought at
    ``min(slot, equity / n) * fill`` each: fixed rupee caps, so gains accumulate as cash. Half the round-trip
    cost is paid on each sale and each purchase. ``slot_share`` (descriptive variant, added after the results)
    re-bases each slot to that share of the sleeve's equity instead of the fixed ₹10k.
    Returns (NAV, invested rupees, total costs)."""
    if capital <= 0 or n_slots <= 0:
        raise ValueError("a sleeve needs capital and slots")
    if not 0 < fill <= 1:
        raise ValueError("fill must be in (0, 1]")
    half = rt_cost / 2.0
    r = ret.to_numpy(dtype=float)
    cash, pos, costs = float(capital), 0.0, 0.0
    nav, inv = np.empty(len(r)), np.empty(len(r))
    for t in range(len(r)):
        if t > 0:
            pos *= 1.0 + (0.0 if np.isnan(r[t]) else r[t])
        if t % reset_every == 0:
            if pos > 0:                                   # sell every slot
                c = pos * half
                cash += pos - c
                costs += c
                pos = 0.0
            cap = slot_share * cash if slot_share else slot
            per = min(cap, cash / (n_slots * (1.0 + half))) * fill   # fixed cap (QT-C5-10); cost inside cash
            buy = per * n_slots
            if buy > 0:
                c = buy * half
                cash -= buy + c
                costs += c
                pos = buy
        nav[t], inv[t] = cash + pos, pos
    return pd.Series(nav, index=ret.index), pd.Series(inv, index=ret.index), costs


def core_nav(ret: pd.Series, capital: float, td: float) -> pd.Series:
    """``allocation.core_nav`` with the first session as the entry (its return is not earned)."""
    r = ret.copy()
    r.iloc[0] = 0.0
    return al.core_nav(r, capital, td) if capital > 0 else pd.Series(0.0, index=ret.index)


def _cagr(nav: pd.Series, start: float | None = None) -> float:
    """CAGR from ``start`` (the capital put in) to the last NAV. Erratum 1 (review, 1 Dec): measuring from
    ``nav.iloc[0]`` left the day-0 entry costs out of every structure's CAGR, because the first NAV is
    already net of them."""
    years = (len(nav) - 1) / 252.0
    base = float(nav.iloc[0]) if start is None else float(start)
    return float((nav.iloc[-1] / base) ** (1 / years) - 1) if years > 0 else float("nan")


def structure(legs: dict[str, pd.Series], name: str, *, dy: float, reset_every: int, rt_cost: float,
              fill: float) -> dict:
    """One structure on one window. ``legs``: daily PRICE returns for 'n50', 'n500' and the sleeve proxy
    'sleeve' (same index)."""
    core, ccap, scap, n = STRUCTURES[name]
    idx = legs["n500"].index
    tot = {k: v + dy / 252.0 for k, v in legs.items()}
    proxy = tot["n500"] - PROXY_TD / 252.0
    proxy_nav = (1 + proxy.iloc[1:]).cumprod().reindex(idx).fillna(1.0)
    parts, invested, costs = [], pd.Series(0.0, index=idx), 0.0
    if core:
        c = core_nav(tot[core], ccap, TD[core])
        parts.append(c)
        invested = invested + c
        costs += ccap * al.ONE_WAY_COST_CORE
    if n:
        s, si, sc = sleeve_nav(tot["sleeve"], scap, n, reset_every=reset_every, rt_cost=rt_cost, fill=fill)
        parts.append(s)
        invested = invested + si
        costs += sc
    nav = al.composite(parts[0] if parts else None, parts[1] if len(parts) > 1 else None,
                       al.ACCOUNT - ccap - scap, idx)
    m = al.metrics(nav, proxy.iloc[1:])
    years = (len(idx) - 1) / 252.0
    cagr, proxy_cagr = _cagr(nav, al.ACCOUNT), _cagr(proxy_nav, 1.0)
    return {"cagr": cagr, "proxy_cagr": proxy_cagr, "cagr_diff_pp": 100 * (cagr - proxy_cagr),
            "share_of_years_behind": m["share_of_years_behind_benchmark"], "max_drawdown": m["max_drawdown"],
            "tracking_error_annual": m["tracking_error_annual"],
            "mean_invested_share": float((invested / nav).mean()),
            "costs_pct_of_account_per_year": 100 * costs / al.ACCOUNT / years if years > 0 else None}


# ---------------------------------------------- descriptive additions, made AFTER the primary results were seen
def breakeven_alpha(legs: dict[str, pd.Series], name: str, *, dy: float, reset_every: int, rt_cost: float,
                    fill: float) -> float | None:
    """Annual alpha (added daily to the sleeve proxy) at which the structure matches the proxy's CAGR.

    Arithmetic, not a test: how much selection skill the active sleeve would need just to keep up."""
    if not STRUCTURES[name][3]:
        return None
    def gap(a: float) -> float:
        shifted = {**legs, "sleeve": legs["sleeve"] + a / 252.0}
        return structure(shifted, name, dy=dy, reset_every=reset_every, rt_cost=rt_cost, fill=fill)["cagr_diff_pp"]
    lo, hi = -0.5, 2.0
    if gap(hi) < 0 or gap(lo) >= 0:     # outside the bracket: no number, never a silent bound (review 1 Dec)
        return None
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gap(mid) < 0 else (lo, mid)
    return 100 * (lo + hi) / 2


def s0_rebased(legs: dict[str, pd.Series], *, dy: float, reset_every: int, rt_cost: float, fill: float) -> dict:
    """S0 with each slot re-based to 10% of the account's equity at every reset (TRADING_CAPITAL kept
    equal to equity), instead of the configured fixed ₹1 lakh. Separates the 50% deployment cap from the
    drag of never redeploying profits."""
    tot = {k: v + dy / 252.0 for k, v in legs.items()}
    proxy = tot["n500"] - PROXY_TD / 252.0
    proxy_nav = (1 + proxy.iloc[1:]).cumprod().reindex(proxy.index).fillna(1.0)
    nav, inv, _ = sleeve_nav(tot["sleeve"], al.ACCOUNT, 5, reset_every=reset_every, rt_cost=rt_cost, fill=fill,
                             slot_share=al.SLOT / al.ACCOUNT)
    return {"cagr_diff_pp": 100 * (_cagr(nav, al.ACCOUNT) - _cagr(proxy_nav, 1.0)),
            "mean_invested_share": float((inv / nav).mean())}


def window_legs(closes: dict[str, pd.Series], start: str, end: str) -> tuple[dict[str, pd.Series], dict]:
    """Daily price returns on the sessions where every series has a bar, inside [start, end]."""
    j = pd.concat({k: v for k, v in closes.items()}, axis=1)
    full = j.dropna()
    w = full.loc[start:end]
    if len(w) < 2:
        raise ValueError(f"no common sessions in {start}..{end}")
    ret = w.pct_change()
    ret.iloc[0] = 0.0
    info = {"first": str(w.index[0].date()), "last": str(w.index[-1].date()), "sessions": int(len(w)),
            "dropped_sessions": int(len(j.loc[start:end]) - len(w))}
    return {k: ret[k] for k in ret}, info


def run(closes: dict[str, pd.Series], windows: dict[str, tuple[str, str]] | None = None) -> dict:
    """Primary and one-at-a-time sensitivity rows, every structure, every window."""
    windows = dict(windows or WINDOWS)
    out = {"label": "index-based no-skill model (Upstox-only); stock-level dispersion not reproduced; "
                    "primary = the registered central parameters with every slot filled and no stops (NOT the "
                    "most favourable case on every axis: some sensitivity rows trail by less; erratum 1)",
           "primary": PRIMARY, "windows": {}}
    for wname, (lo, hi) in windows.items():
        legs, info = window_legs(closes, lo, hi)
        rows = {"info": info, "primary": {}, "sensitivity": {}}
        for s in STRUCTURES:
            rows["primary"][s] = structure(legs, s, **PRIMARY)
        for p, vals in SENSITIVITY.items():
            for v in vals:
                params = {**PRIMARY, p: v}
                rows["sensitivity"][f"{p}={v}"] = {s: structure(legs, s, **params)["cagr_diff_pp"] for s in STRUCTURES}
        rows["post_hoc_descriptive"] = {
            "note": "added after the primary results were seen; arithmetic on the same legs, not a test",
            "breakeven_sleeve_alpha_pp_per_year": {s: breakeven_alpha(legs, s, **PRIMARY) for s in STRUCTURES},
            "s0_slots_rebased_to_10pct_of_equity": s0_rebased(legs, **PRIMARY)}
        out["windows"][wname] = rows
    return out


def closes_from_store(store, key: str) -> pd.Series:
    from research.sources import upstox_history as H
    rows, _ = H.assemble(store, key)
    return pd.Series({pd.Timestamp(r["date"]): float(r["close"]) for r in rows if not r.get("conflict")}).sort_index()


def main(argv=None) -> int:
    import argparse
    from research.sources import upstox_history as H
    ap = argparse.ArgumentParser(description="D9 structure re-run (pre-registered; Upstox-only; no signal)")
    ap.add_argument("--root", required=True, help="private store for Nifty 50 and Nifty500 EW")
    ap.add_argument("--track1-root", required=True, help="Track 1 store holding Nifty 500 (read only)")
    ap.add_argument("--end", default="2026-11-30")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.root).expanduser().resolve()
    if H.inside_checkout(root):
        print(json.dumps({"error": "ROOT_INSIDE_CHECKOUT"}))
        return 2
    store = H.Store(root)
    if not a.offline:
        from data import upstox_client as U
        plan = [c for k in FETCH_KEYS for c in H.plan_chunks(k, "days", 1, START, date.fromisoformat(a.end))]
        rep = H.acquire(U.UpstoxClient(), store, plan, max_requests=MAX_REQUESTS)
        print(json.dumps({"acquire": rep}))
    t1 = H.Store(Path(a.track1_root).expanduser().resolve())
    series = {"n50": closes_from_store(store, N50), "n500": closes_from_store(t1, N500),
              "multicap": closes_from_store(t1, MULTICAP), "ew": closes_from_store(store, EW)}
    base = {"n50": series["n50"], "n500": series["n500"]}
    first_common = pd.concat(base, axis=1).dropna().index[0]
    long_w = {**WINDOWS, "W3 full common history": (str(first_common.date()), a.end)}
    res = {"amendment": "registered sleeve proxy (Nifty500 EW) starts 2024-12-17 on Upstox; primary sleeve proxy = "
                        "Nifty 500 (pure structure), sensitivity = NIFTY500 MULTICAP and Nifty500 EW (short span); "
                        "decided before any result was computed",
           "primary_sleeve_nifty500": run({**base, "sleeve": series["n500"]}, long_w),
           "sleeve_multicap": run({**base, "sleeve": series["multicap"]}, long_w),
           "sleeve_ew_short": run({**base, "sleeve": series["ew"]}, {"W4 EW span": (EW_FIRST, a.end)})}
    res["series_spans"] = {k: [str(v.index[0].date()), str(v.index[-1].date()), int(len(v))] for k, v in series.items()}
    (root / "d9_structure_report.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
