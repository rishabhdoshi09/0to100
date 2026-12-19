"""Entry and exit policy study: the fixes the economic diagnosis points at, measured before and after.

    PYTHONPATH=. python -m research.replay.policy_study

The diagnosis found the lane's loss in three places: the exits (the plan's target and breakeven move against a
plain hold), costs, and the entry trigger. This study changes only those, on the SAME candidates and the SAME
top-five ranking, with one vectorised simulator that reproduces core.evaluation_spec.simulate_trade exactly
for the production policy (checked on every row before anything else is measured).

  entries   stop   buy-stop at the plan's trigger (production)
            open   market order at the next open
            limit  resting limit at the signal close, next session only (executable with the evening scan)
            close  at the signal session's close (needs a scan before the close; not what the desk does today)
  exits     ten pre-declared policies: breakeven on/off/at 1R, target on/off, stop width, a trail, 10 or 20 sessions

The grid is chosen on the DESIGN window only. The chosen cells are then measured once on the TEST window as a
paired daily difference against production. Every other cell is descriptive. Sizing is the desk's: quantity =
risk budget / stop distance, capped at 10% of capital in a name; costs are the delivery round trip.
HISTORICAL SIMULATION on a survivorship-limited panel: a policy that wins here becomes a registered SHADOW
lead, never a validated one, and the frozen production rulebook is not edited.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from research.replay import dataset as DS
from research.replay import diagnosis as D
from research.replay.outcomes import NAME_CAP, RISK_BUDGET

BARS = 20
MIN_RISK = 0.005
START = "2018-01-01"
DESIGN_END = "2021-12-31"

ENTRIES = {"stop": "buy-stop at the plan's trigger (production)", "open": "market order at the next open",
           "limit": "resting limit at the signal close, next session only",
           "close": "at the signal session's close (needs a scan before the close)"}
EXECUTABLE_TODAY = ("stop", "open", "limit")
EXITS = {
    "X0_production": dict(be_pct=2.0, be_r=None, use_target=True, stop_mult=1.0, trail_r=None, horizon=10),
    "X1_no_breakeven": dict(be_pct=None, be_r=None, use_target=True, stop_mult=1.0, trail_r=None, horizon=10),
    "X2_breakeven_at_1R": dict(be_pct=None, be_r=1.0, use_target=True, stop_mult=1.0, trail_r=None, horizon=10),
    "X3_no_target": dict(be_pct=2.0, be_r=None, use_target=False, stop_mult=1.0, trail_r=None, horizon=10),
    "X4_stop_and_time": dict(be_pct=None, be_r=None, use_target=False, stop_mult=1.0, trail_r=None, horizon=10),
    "X5_stop_1.5x": dict(be_pct=None, be_r=None, use_target=True, stop_mult=1.5, trail_r=None, horizon=10),
    "X6_stop_2x_and_time": dict(be_pct=None, be_r=None, use_target=False, stop_mult=2.0, trail_r=None, horizon=10),
    "X7_trail_1.5R": dict(be_pct=None, be_r=None, use_target=False, stop_mult=1.0, trail_r=1.5, horizon=10),
    "X8_stop_and_time_20": dict(be_pct=None, be_r=None, use_target=False, stop_mult=1.0, trail_r=None, horizon=20),
    "X9_stop_2x_and_time_20": dict(be_pct=None, be_r=None, use_target=False, stop_mult=2.0, trail_r=None, horizon=20),
}


def bars(df: pd.DataFrame, n: int = BARS) -> dict:
    """The n sessions after each candidate's signal session, from the same raw panel the settlement used."""
    from research.alpha_lab import panel as P
    F = P.load()
    sym = P.symbols()["symbol"]
    by: dict[str, list[int]] = {}
    for j, k in enumerate(F["close"].columns):
        by.setdefault(str(sym.get(k) or k).upper(), []).append(j)
    idx = F["close"].index
    pos = pd.Series(np.arange(len(idx)), index=idx)
    ti = pos.reindex(pd.to_datetime(df["date"])).to_numpy().astype(int)
    A = {f: F[f].to_numpy(dtype=float) for f in ("open", "high", "low", "close")}
    C = A["close"]
    tj = np.array([next(j for j in reversed(by[s]) if np.isfinite(C[t, j])) for s, t in zip(df["symbol"], ti)])
    out = {f: np.full((len(df), n), np.nan) for f in A}
    last = len(idx) - 1
    for k in range(n):
        rows = ti + 1 + k
        ok = rows <= last
        for f in A:
            out[f][ok, k] = A[f][rows[ok], tj[ok]]
    out["c0"] = C[ti, tj]
    out["complete"] = ti + 1 + n <= len(idx)
    return out


def simulate(entry, stop, target, O, H, L, C, *, be_pct=2.0, be_r=None, use_target=True, trail_r=None, limit=None, horizon=10) -> dict:
    """core.evaluation_spec.simulate_trade over many candidates at once, plus the study's variations.

    With the defaults it is the production rulebook bar for bar. `limit` replaces the buy-stop by a resting limit
    that can fill on the first bar only; on a bar where it fills inside the range only the stop is checked,
    because the bar's high may have printed before the fill."""
    entry, stop, target = (np.asarray(x, dtype=float) for x in (entry, stop, target))
    n = len(entry)
    nb = min(horizon, O.shape[1])
    tgt = target if use_target else np.full(n, np.inf)
    fill_i = np.full(n, -1)
    exit_i = np.full(n, -1)
    last_i = np.full(n, -1)
    fill = np.zeros(n)
    exit_px = np.full(n, np.nan)
    cur = stop.copy()
    be_level = np.full(n, np.inf)
    run_high = np.full(n, -np.inf)
    done = np.zeros(n, dtype=bool)
    dead = ~((entry > 0) & (stop > 0) & (entry > stop))
    for i in range(nb):
        o, h, low, c = O[:, i], H[:, i], L[:, i], C[:, i]
        with np.errstate(invalid="ignore"):
            tol = 1e-9 * np.maximum(1.0, np.abs(h))
            ok = (np.isfinite(o) & np.isfinite(h) & np.isfinite(low) & np.isfinite(c) & ~(low > h + tol)
                  & (low - tol <= c) & (c <= h + tol) & (low - tol <= o) & (o <= h + tol))
            live = ok & ~done & ~dead
            before = live & (fill_i >= 0)                              # filled on an earlier bar: this open can gap
            unfilled = live & (fill_i < 0)
            if limit is None:
                trig = unfilled & (h >= entry)
                f = np.where(o > 0, np.maximum(entry, o), entry)
                inside = np.zeros(n, dtype=bool)
            else:
                if i == 0:
                    trig = unfilled & (low <= limit)
                    f = np.minimum(o, limit)
                    inside = trig & (o > limit)
                    dead |= unfilled & ~trig                           # the order rested for one session only
                else:
                    trig = np.zeros(n, dtype=bool)
                    f = fill
                    inside = trig
            bad = trig & (f <= stop)
            dead |= bad
            inst = trig & ~bad & (f >= tgt)                            # opened at or beyond the target: out at the fill
            new = trig & ~bad & ~inst
            fill_i[inst | new] = i
            fill = np.where(inst | new, f, fill)
            exit_px = np.where(inst, f, exit_px)
            exit_i[inst] = i
            done |= inst
            if be_pct:
                be_level = np.where(new, f * (1 + be_pct / 100), be_level)
            elif be_r:
                be_level = np.where(new, f + be_r * (f - stop), be_level)
            g_stop = before & (o <= cur)
            g_tgt = before & ~g_stop & (o >= tgt)
            gap = g_stop | g_tgt
            exit_px = np.where(gap, o, exit_px)
            exit_i[gap] = i
            done |= gap
            act = (before | new) & ~done
            s = act & (low <= cur)
            exit_px = np.where(s, cur, exit_px)
            t = act & ~s & (h >= tgt) & ~inside
            exit_px = np.where(t, tgt, exit_px)
            exit_i[s | t] = i
            done |= s | t
            rest = act & ~s & ~t
            cur = np.where(rest & ~inside & (cur < fill) & (h >= be_level), fill, cur)
            if trail_r:
                run_high = np.where(rest & ~inside, np.maximum(run_high, h), run_high)
                cur = np.where(rest, np.maximum(cur, run_high - trail_r * (fill - stop)), cur)
            last_i[rest] = i
    flat = (fill_i >= 0) & ~done & ~dead
    li = np.clip(last_i, 0, O.shape[1] - 1)
    exit_px = np.where(flat, C[np.arange(n), li], exit_px)
    exit_i = np.where(flat, last_i, exit_i)
    filled = (fill_i >= 0) & ~dead & np.isfinite(exit_px)
    return {"filled": filled, "fill": np.where(filled, fill, np.nan), "exit": np.where(filled, exit_px, np.nan),
            "fill_i": np.where(filled, fill_i, -1), "exit_i": np.where(filled, exit_i, -1)}


def settle(sim: dict, stop, cost_pct: float, *, min_risk: float = 0.0) -> dict:
    """The desk's sizing and delivery costs. y is rupees over the risk budget; a signal that does not trade earns 0."""
    with np.errstate(invalid="ignore", divide="ignore"):
        risk = sim["fill"] - stop
        take = sim["filled"] & (risk > 0) & (risk / sim["fill"] >= min_risk)
        qty = np.minimum(RISK_BUDGET / risk, NAME_CAP / sim["fill"])
        pnl = qty * (sim["exit"] - sim["fill"]) - qty * sim["fill"] * cost_pct / 100.0
        gross_r = (sim["exit"] - sim["fill"]) / risk
    return {"take": take, "y": np.where(take, pnl / RISK_BUDGET, 0.0), "gross_r": np.where(take, gross_r, np.nan),
            "capital": np.where(take, qty * sim["fill"], np.nan), "exit_i": sim["exit_i"], "fill_i": sim["fill_i"]}


def run_cell(df: pd.DataFrame, B: dict, entry_mode: str, exit_name: str, cost_pct: float) -> dict:
    spec = dict(EXITS[exit_name])
    mult = spec.pop("stop_mult")
    plan_entry, plan_stop, target = (df[c].to_numpy(dtype=float) for c in ("entry", "stop", "target"))
    stop = plan_entry - mult * (plan_entry - plan_stop)
    O, H, L, C = B["open"], B["high"], B["low"], B["close"]
    limit = None
    if entry_mode == "stop":
        entry = plan_entry
    elif entry_mode == "open":
        o1 = O[:, 0]
        entry = np.where(np.isfinite(o1) & (stop < o1) & (o1 < target), o1, np.nan)
    elif entry_mode == "limit":
        entry = np.where((stop < B["c0"]) & (B["c0"] < target), B["c0"], np.nan)
        limit = entry
    else:
        c0 = np.where((stop < B["c0"]) & (B["c0"] < target), B["c0"], np.nan)
        entry = c0
        pre = c0[:, None]
        O, H, L, C = (np.concatenate([pre, X], axis=1) for X in (O, H, L, C))
        spec["horizon"] += 1
    sim = simulate(np.nan_to_num(entry, nan=-1.0), stop, target, O, H, L, C, limit=limit, **spec)
    return settle(sim, stop, cost_pct, min_risk=0.0 if entry_mode == "stop" else MIN_RISK)


def _stats(y: np.ndarray, take: np.ndarray, dates: pd.Series) -> dict:
    daily = pd.Series(y).groupby(dates.to_numpy()).mean()
    m = D._mean_t(daily)
    won, lost = y[take & (y > 0)].sum(), -y[take & (y < 0)].sum()
    return {"r_per_slot": m["mean"], "t": m["t"], "days": m["days"], "fill_rate": float(take.mean()),
            "r_when_traded": float(y[take].mean()) if take.any() else 0.0, "win_rate": float((y[take] > 0).mean()) if take.any() else 0.0,
            "profit_factor": float(won / lost) if lost > 0 else None}


def _paired(y: np.ndarray, base: np.ndarray, dates: pd.Series) -> dict:
    return D._mean_t(pd.Series(y - base).groupby(dates.to_numpy()).mean())


def _portfolio(df: pd.DataFrame, cell: dict) -> dict:
    t = pd.DataFrame({"date": df["date"].to_numpy(), "symbol": df["symbol"].to_numpy(), "bs_filled": cell["take"].astype(float),
                      "bs_y": cell["y"], "bs_exit_off": np.maximum(cell["exit_i"], 0), "bs_capital": cell["capital"]})
    p = D.portfolio(t)
    return {k: p.get(k) for k in ("trades", "trades_per_year", "r_per_trade", "rupees_per_year", "max_drawdown_rupees", "profit_factor",
                                  "win_rate", "skipped_by_caps")}


def run(out: str | Path | None = None) -> dict:
    from core.costs import round_trip_cost_pct
    cost = round_trip_cost_pct("CNC")
    df = DS.build()
    df = df[df["date"] >= pd.Timestamp(START)].reset_index(drop=True)
    B = bars(df)
    keep = B["complete"]
    df = df[keep].reset_index(drop=True)
    B = {k: v[keep] for k, v in B.items()}
    base = run_cell(df, B, "stop", "X0_production", cost)
    exact = float(np.max(np.abs(base["y"] - df["bs_y"].to_numpy())))
    if exact > 1e-9:
        raise RuntimeError(f"the vectorised simulator does not reproduce the production settlement (max difference {exact:.3g}R)")
    top_idx = np.concatenate([DS.production_top(g).index.to_numpy() for _, g in df.groupby("date", sort=True)])
    is_top = np.zeros(len(df), dtype=bool)
    is_top[top_idx] = True
    design = (df["date"] <= pd.Timestamp(DESIGN_END)).to_numpy()
    cells, kept = {}, {}
    for e in ENTRIES:
        for x in EXITS:
            c = run_cell(df, B, e, x, cost)
            kept[(e, x)] = c
            row = {"entry": e, "exit": x}
            for pop, mask in (("top_five", is_top), ("all_candidates", np.ones(len(df), dtype=bool))):
                for win, wm in (("design", design), ("test", ~design)):
                    m = mask & wm
                    row[f"{pop}_{win}"] = dict(_stats(c["y"][m], c["take"][m], df["date"][m]),
                                               vs_production=_paired(c["y"][m], base["y"][m], df["date"][m]))
            cells[f"{e}|{x}"] = row
    def best(allowed) -> str:
        cand = [k for k, r in cells.items() if r["entry"] in allowed]
        return max(cand, key=lambda k: cells[k]["top_five_design"]["vs_production"]["t"])
    chosen = {"executable_today": best(EXECUTABLE_TODAY), "with_a_scan_before_the_close": best(tuple(ENTRIES))}
    verdicts = {}
    for label, key in chosen.items():
        e, x = key.split("|")
        test = cells[key]["top_five_test"]
        pv = test["vs_production"]
        held = pv["mean"] > 0 and pv["t"] >= 2.24                       # two confirmatory comparisons: Bonferroni at 5% one-sided
        verdicts[label] = {"cell": key, "entry": ENTRIES[e], "exit": EXITS[x], "design": cells[key]["top_five_design"],
                           "test": test, "improvement_held_on_test": bool(held),
                           "profitable_after_costs_on_test": bool(test["r_per_slot"] > 0 and test["t"] >= 2.0),
                           "portfolio_test": _portfolio(df[is_top & ~design], {k: v[is_top & ~design] for k, v in kept[(e, x)].items()}),
                           "portfolio_all_years": _portfolio(df[is_top], {k: v[is_top] for k, v in kept[(e, x)].items()})}
    rep = {"schema": "policy-study/1", "evidence_class": "HISTORICAL SIMULATION · survivorship-limited panel · NOT EVIDENCE OF AN EDGE",
           "run_utc": datetime.now(timezone.utc).isoformat(), "design_window": [START, DESIGN_END],
           "test_window": [str(df["date"][~design].min())[:10], str(df["date"].max())[:10]],
           "candidates": int(len(df)), "top_five_slots": int(is_top.sum()), "cells_tried": len(cells),
           "simulator_max_difference_from_production_r": exact,
           "production": {"design": cells["stop|X0_production"]["top_five_design"], "test": cells["stop|X0_production"]["top_five_test"],
                          "portfolio_test": _portfolio(df[is_top & ~design], {k: v[is_top & ~design] for k, v in base.items()}),
                          "portfolio_all_years": _portfolio(df[is_top], {k: v[is_top] for k, v in base.items()})},
           "chosen_on_design": verdicts, "cells": cells}
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(rep, indent=1, default=str))
    return rep


if __name__ == "__main__":
    r = run(out=str(DS.cache_path().parent / "policy_study.json"))
    print(json.dumps({k: r[k] for k in ("design_window", "test_window", "candidates", "top_five_slots", "cells_tried",
                                        "simulator_max_difference_from_production_r")}))
    for k, c in r["cells"].items():
        d, t = c["top_five_design"], c["top_five_test"]
        print(f"{k:34s} design {d['r_per_slot']:+.4f}R t={d['t']:+.2f} | test {t['r_per_slot']:+.4f}R t={t['t']:+.2f} "
              f"vs prod {t['vs_production']['mean']:+.4f} t={t['vs_production']['t']:+.2f} fill={t['fill_rate']:.2f} | "
              f"all-cand test {c['all_candidates_test']['r_per_slot']:+.4f} t={c['all_candidates_test']['t']:+.2f}")
    print(json.dumps({k: {a: v[a] for a in ("cell", "improvement_held_on_test", "profitable_after_costs_on_test", "portfolio_test")}
                      for k, v in r["chosen_on_design"].items()}, default=str)[:1800])
