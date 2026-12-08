"""Economic autopsy of the desk's setups (owner P0, 8 Dec 2026): WHY they lose. Descriptive, research only.

Extends ``research.loss_attribution`` (same production walk-forward, one rulebook, STRICT tier, verified
membership, DISCOVERY decisions only) with what the owner asked for and it lacked. No alpha look is spent and
nothing reaches the BUY gate, paper book or broker. Rules fixed before running:

1. EXACT per-trade decomposition of net R (filled trades), with C = close h=10 sessions after the decision,
   D = decision close, F = fill, S = stop, risk = F - S, M = equal-weight market return D -> C:
       market       = M * D / risk
       selection    = (C - D) / risk - market            (stock vs market, entered at the decision close)
       entry_timing = (D - F) / risk                      (buy-stop fill vs the decision close)
       exit_effect  = gross_R - (C - F) / risk            (stops / targets / trail vs holding 10 sessions)
       costs        = -cost_R
   so net_R = market + selection + entry_timing + exit_effect + costs (identity, checked per trade).
2. UNCONDITIONED selection on EVERY detection (filled or not), at h in {1, 5, 10, 20, 60} sessions from the
   decision close, against four same-day benchmarks: equal-weight eligible, same-sector equal-weight,
   same-liquidity-quintile equal-weight (the expected value of a matched random pick) and the 12-1 momentum
   top quintile; plus a 252-session-beta-adjusted excess. A window must END before HOLDOUT_START, so no
   reserved outcome is read.
3. Path anatomy of filled trades: MFE/MAE in R, time to peak, and the share that reached +1R but ended <= 0.
4. Post-breakout continuation (added 8 Dec 09:12, before the run that computes it): for filled trades, the
   stock's return from the FILL price to the close h sessions after the fill day, minus the equal-weight
   market from the close before the fill day over the same span; and the clean version from the CLOSE of the
   fill day, minus the market over the same days. h in {1, 5, 10, 20, 60}; windows end before HOLDOUT_START.
   Exploratory (discovery windows): any finding is a hypothesis for an untouched sample, never a result.
Inference: research.overlap_inference with the label horizon h (dependence-aware); no multiplicity correction.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from research.loss_attribution import HOLDOUT_START, HORIZON

HORIZONS = (1, 5, 10, 20, 60)
PRICE_FLOOR = 20.0


def decompose(row: dict, path) -> dict | None:
    """Exact components of one filled trade (rule 1). ``path`` = loss_attribution._path(...)."""
    if path is None:
        return None
    opens, highs, lows, closes, dclose = path
    F, S = float(row["entry_price"]), float(row["stop_price"])
    risk = F - S
    m = row.get("bench_10")
    if risk <= 0 or m is None or not math.isfinite(m):
        return None
    C = float(closes[-1])
    market = m * dclose / risk
    selection = (C - dclose) / risk - market
    entry = (dclose - F) / risk
    exit_eff = float(row["gross_r"]) - (C - F) / risk
    costs = -float(row["cost_r"])
    total = market + selection + entry + exit_eff + costs
    peak = int(np.argmax(highs)) + 1
    return {"market": market, "selection": selection, "entry_timing": entry, "exit_effect": exit_eff,
            "costs": costs, "identity_error": total - float(row["net_r"]),
            "mfe_r": (float(np.max(highs)) - F) / risk, "mae_r": (float(np.min(lows)) - F) / risk,
            "time_to_peak": peak, "gave_back": float(np.max(highs)) >= F + risk and float(row["net_r"]) <= 0}


def infer(rows: list[dict], key: str, ordinal: dict, horizon: int) -> dict:
    from research.overlap_inference import cells_from_pairs, overlap_robust_test
    pairs = [(ordinal[r["decision"]], float(r[key])) for r in rows
             if r.get(key) is not None and r["decision"] in ordinal and math.isfinite(float(r[key]))]
    res = overlap_robust_test(cells_from_pairs(pairs), horizon)
    out = {k: res.get(k) for k in ("n", "independent_sessions", "mean", "se", "ci95", "status")}
    if out.get("mean") is not None:
        out["mean"] = round(float(out["mean"]), 5)
    if out.get("ci95"):
        out["ci95"] = [round(float(x), 5) for x in out["ci95"]]
    return out


def panel(frames) -> dict[str, Any]:
    dates = sorted({d for df in frames.values() for d in pd.DatetimeIndex(df.index).strftime("%Y-%m-%d")})
    syms = sorted(frames)
    idx = pd.Index(dates)
    close = np.full((len(dates), len(syms)), np.nan, dtype=np.float64)
    tv = np.full_like(close, np.nan)
    for j, s in enumerate(syms):
        df = frames[s]
        pos = idx.get_indexer(pd.DatetimeIndex(df.index).strftime("%Y-%m-%d"))
        c = df["close"].to_numpy(float)
        close[pos, j] = c
        if "volume" in df:
            tv[pos, j] = c * df["volume"].to_numpy(float)
    return {"dates": dates, "pos": {d: i for i, d in enumerate(dates)}, "syms": syms,
            "col": {s: j for j, s in enumerate(syms)}, "close": close, "tv": tv}


def day_benchmarks(P: dict, t: int, h: int, sectors: np.ndarray) -> dict[str, Any] | None:
    """Same-day forward returns of the eligible universe and its benchmark groups (decision close entry)."""
    c0, c1 = P["close"][t], P["close"][t + h]
    ok = np.isfinite(c0) & np.isfinite(c1) & (c0 >= PRICE_FLOOR)
    if ok.sum() < 100:
        return None
    fwd = np.where(ok, c1 / c0 - 1.0, np.nan)
    liq = np.nanmedian(P["tv"][max(0, t - 19):t + 1], axis=0)
    lq = np.full(len(liq), -1)
    good = ok & np.isfinite(liq)
    if good.sum() >= 100:
        lq[good] = pd.qcut(pd.Series(liq[good]).rank(method="first"), 5, labels=False).to_numpy()
    mom = np.full(len(c0), np.nan)
    if t >= 252:
        a, b = P["close"][t - 21], P["close"][t - 252]
        mom = np.where(np.isfinite(a) & np.isfinite(b) & (b > 0), a / b - 1.0, np.nan)
    mok = ok & np.isfinite(mom)
    mom_top = float(np.nanmean(fwd[mok][mom[mok] >= np.nanquantile(mom[mok], 0.8)])) if mok.sum() >= 100 else None
    sec_mean = pd.Series(fwd[ok]).groupby(sectors[ok]).mean().to_dict()
    liq_mean = {int(k): float(fwd[lq == k].mean()) for k in range(5) if (lq == k).sum() > 0}
    return {"ew": float(np.nanmean(fwd[ok])), "sector": sec_mean, "liq_bucket": lq, "liq_mean": liq_mean,
            "mom_top": mom_top}


def run(root: str | Path, *, symbols: int, sample_step: int = 5, accept_unbound_coverage: bool = False) -> dict:
    from research import edge_diagnosis as ED
    from research import loss_attribution as LA
    from scan.sector_heat import _load_map
    from scan.signal_backtest import realised_session_index

    copy = ED.load_copy(root, accept_unbound_coverage=accept_unbound_coverage)
    frames = copy["frames"]
    collected = ED.collect(frames, symbols=symbols, sample_step=sample_step)
    all_dates = sorted({d for df in frames.values() for d in pd.DatetimeIndex(df.index).strftime("%Y-%m-%d")})
    ordinal = realised_session_index(all_dates)
    cover, cover_end = ED.coverage_span(copy["coverage"])
    tiers = ED.tier_map(ordinal, cover, cover_end)
    member = ED.membership(copy["universe_rows"])
    ew = ED.equal_weight_index(frames)
    smap = _load_map()
    rows = ED.enrich(list(collected["trades"]), frames, ew, ED.regime_series(ew), ordinal, tiers, member, smap)
    strict = [r for r in rows if r["tier"] == "STRICT" and r["member"] is True
              and math.isfinite(r["risk_frac"]) and r["risk_frac"] > 0]
    days = sorted(ordinal, key=ordinal.get)
    ew_by_day = {str(k)[:10]: float(v) for k, v in ew.items()}

    def ew_ret(d, h):
        o = ordinal.get(d)
        if o is None or o + h >= len(days):
            return None
        b0, b1 = ew_by_day.get(d), ew_by_day.get(days[o + h])
        return (b1 / b0 - 1.0) if b0 and b1 else None

    # 1. exact decomposition on filled discovery trades whose 10-session window ends before the holdout
    filled = []
    for r in strict:
        o = ordinal.get(r["decision"])
        if o is None or o + HORIZON >= len(days) or days[o + HORIZON] >= HOLDOUT_START:
            continue
        r["bench_10"] = ew_ret(r["decision"], HORIZON)
        comp = decompose(r, LA._path(frames, r["symbol"], r["decision"]))
        if comp:
            filled.append({**{k: r[k] for k in ("decision", "symbol", "net_r", "exit_reason")}, **comp})
    comp_report = {k: infer(filled, k, ordinal, HORIZON) for k in
                   ("market", "selection", "entry_timing", "exit_effect", "costs", "mfe_r", "mae_r")}
    comp_report["net_r"] = infer(filled, "net_r", ordinal, HORIZON)
    comp_report["max_identity_error"] = max((abs(f["identity_error"]) for f in filled), default=None)
    comp_report["time_to_peak_distribution"] = dict(pd.Series([f["time_to_peak"] for f in filled]).value_counts().sort_index().astype(int)) if filled else {}
    comp_report["gave_back_share"] = (sum(f["gave_back"] for f in filled) / len(filled)) if filled else None
    by_exit = defaultdict(list)
    for f in filled:
        by_exit[str(f["exit_reason"])].append(f)
    comp_report["by_exit_reason"] = {k: {"n": len(v), "net_r_mean": float(np.mean([x["net_r"] for x in v]))}
                                     for k, v in by_exit.items()}

    # 4. post-breakout continuation from the fill (filled discovery trades)
    post = defaultdict(list)
    for r in strict:
        fd = str(r.get("entry_datetime") or "")[:10]
        o = ordinal.get(fd)
        df = frames.get(r["symbol"])
        if o is None or df is None or o < 1:
            continue
        dd = pd.DatetimeIndex(df.index).strftime("%Y-%m-%d")
        pos = int(np.searchsorted(dd, fd))
        if pos >= len(dd) or dd[pos] != fd:
            continue
        closes = df["close"].to_numpy(float)
        F = float(r["entry_price"])
        for h in HORIZONS:
            if pos + h >= len(dd) or o + h >= len(days) or days[o + h] >= HOLDOUT_START:
                continue
            ch = closes[pos + h]
            m_prev = ew_by_day.get(days[o - 1]); m_fill = ew_by_day.get(fd); m_end = ew_by_day.get(days[o + h])
            if not (m_prev and m_fill and m_end and F > 0 and closes[pos] > 0 and math.isfinite(ch)):
                continue
            post[h].append({"decision": fd, "from_fill_x": (ch / F - 1.0) - (m_end / m_prev - 1.0),
                            "from_fill_close_x": (ch / closes[pos] - 1.0) - (m_end / m_fill - 1.0)})
    post_report = {str(h): {"n": len(v), "from_fill_x": infer(v, "from_fill_x", ordinal, h),
                            "from_fill_close_x": infer(v, "from_fill_close_x", ordinal, h)} for h, v in sorted(post.items())}

    # 2. unconditioned multi-horizon selection on every detection, against matched benchmarks
    P = panel(frames)
    sectors = np.array([smap.get(s, "UNMAPPED") for s in P["syms"]])
    cache: dict[tuple[int, int], Any] = {}
    ew_arr = np.asarray([ew_by_day.get(x) or np.nan for x in P["dates"]], dtype=float)
    det = defaultdict(list)
    for e in collected["events"]:
        if e.get("fate") not in ("FILLED", "NO_FILL"):
            continue
        d, s = e.get("decision"), e.get("symbol")
        if d is None or d not in P["pos"] or s not in P["col"] or tiers.get(d) != "STRICT":
            continue
        if ED.is_member(member, s, d) is not True:
            continue
        t, j = P["pos"][d], P["col"][s]
        beta = None
        if t >= 252:
            sr = np.diff(np.log(P["close"][t - 252:t + 1, j]))
            mr = np.diff(np.log(ew_arr[t - 252:t + 1]))
            okb = np.isfinite(sr) & np.isfinite(mr)
            if okb.sum() >= 150 and np.var(mr[okb]) > 0:
                beta = float(np.cov(sr[okb], mr[okb])[0, 1] / np.var(mr[okb], ddof=1))
        for h in HORIZONS:
            if t + h >= len(P["dates"]) or P["dates"][t + h] >= HOLDOUT_START:
                continue
            c0, c1 = P["close"][t, j], P["close"][t + h, j]
            if not (math.isfinite(c0) and math.isfinite(c1)) or c0 <= 0:
                continue
            key = (t, h)
            if key not in cache:
                cache[key] = day_benchmarks(P, t, h, sectors)
            B = cache[key]
            if B is None:
                continue
            r = c1 / c0 - 1.0
            lb = int(B["liq_bucket"][j])
            beta_ex = (r - beta * B["ew"]) if beta is not None else None
            det[h].append({"decision": d, "fate": e["fate"], "ret": r, "x_ew": r - B["ew"],
                           "x_sector": r - B["sector"].get(sectors[j], np.nan),
                           "x_liq": (r - B["liq_mean"][lb]) if lb in B["liq_mean"] else None,
                           "x_mom": (r - B["mom_top"]) if B["mom_top"] is not None else None,
                           "x_beta": beta_ex})
    sel = {}
    for h, rs in det.items():
        sel[str(h)] = {"n": len(rs), **{k: infer(rs, k, ordinal, h) for k in ("ret", "x_ew", "x_sector", "x_liq", "x_mom", "x_beta")},
                       "filled_x_ew": infer([x for x in rs if x["fate"] == "FILLED"], "x_ew", ordinal, h),
                       "no_fill_x_ew": infer([x for x in rs if x["fate"] == "NO_FILL"], "x_ew", ordinal, h)}
    return {"method": __doc__.split("\n\n")[0], "holdout_start": HOLDOUT_START,
            "filled_trades": len(filled), "decomposition_R": comp_report, "selection_every_detection": sel,
            "post_breakout_continuation": post_report,
            "provenance": {**collected["provenance"], "sampled_symbols": len(collected["sampled_symbols"]),
                           "ca_coverage_binding": copy.get("coverage_binding")}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--symbols", type=int, default=800)
    ap.add_argument("--accept-unbound-coverage", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rep = run(a.root, symbols=a.symbols, accept_unbound_coverage=a.accept_unbound_coverage)
    tmp = Path(a.out + ".tmp")
    tmp.write_text(json.dumps(rep, indent=1, default=str))
    tmp.replace(a.out)
    print(json.dumps({"filled_trades": rep["filled_trades"],
                      "decomposition_means": {k: v.get("mean") for k, v in rep["decomposition_R"].items() if isinstance(v, dict) and "mean" in v}},
                     default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
