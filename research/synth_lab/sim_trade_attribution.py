"""Why did each trade of the simulated month lose? (PR-2026-12-26-SIM-LOSS-ATTRIBUTION)

    PYTHONPATH=. python -m research.synth_lab.sim_trade_attribution run --seeds 1,2,3 --faults both --out <dir>/recon
    PYTHONPATH=. python -m research.synth_lab.sim_trade_attribution run --seeds 7301-7320 --faults clean --out <dir>/repl
    PYTHONPATH=. python -m research.synth_lab.sim_trade_attribution analyse --runs <dir>/recon --out <dir>/recon.json \
        [--registered sim_month_13e96838.json]

``run`` re-drives ``pipeline.run_one`` exactly as ``sim_month`` does (same scenarios, fault schedule, sessions) with the
opt-in read-only trade log, one JSON per run (resumable). ``analyse`` reconstructs every trade, decomposes its R with
an exact accounting identity and settles the same lane orders under one-component-at-a-time counterfactual arms on the
identical synthetic bars.

Ground truth (latent score, beta, market series, planted strength) is re-derived from ``market.make``'s draws for
ATTRIBUTION ONLY; ``latent`` asserts it reproduces the closes. No mechanism may consume it; the oracle arms are upper
bounds, not strategies. SYNTHETIC LABORATORY · NOT MARKET EVIDENCE.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from zlib import crc32

import numpy as np

PREREG = "PR-2026-12-26-SIM-LOSS-ATTRIBUTION"
EVIDENCE = "SYNTHETIC LABORATORY · NOT MARKET EVIDENCE"
CAPITAL = 10_000_000.0          # pipeline.CAPITAL
RISK_PCT = 0.5                  # pipeline.RISK_PCT
NAME_CAP = 0.10
SLIP_BPS = 3.0                  # pipeline PaperBook(slippage_bps=3.0)
BE_PCT = 2.0                    # core.evaluation_spec.BREAKEVEN_TRIGGER_PCT default
HOLD = 10                       # pipeline opens with max_holding_days=10
BOOT_SEED = 20261226
COMPONENTS = ("market", "selection", "regime_change", "idiosyncratic", "entry_premium", "exit_shortfall",
              "slippage", "costs")
# Exploratory view (added after the reconstruction was first read, NOT pre-registered): a buy-stop only fills on a
# session that rose to the trigger, so the fill session's own return is conditioned on the fill and the registered
# ENTRY_PREMIUM is offset by inflated fill-session market/idiosyncratic terms. This view starts the latent sums on the
# session AFTER the fill and keeps the fill session as one term: log(C_f / fill) = what the fill session did after
# the trigger (entry timing net of the selection-by-trigger bias).
COMPONENTS_POSTFILL = ("market", "selection", "regime_change", "idiosyncratic", "fill_session_after_trigger",
                       "exit_shortfall", "slippage", "costs")


# ----------------------------------------------------------------------------------------------- ground truth --
def latent(scenario, seed: int, *, names: int = 60, sessions: int = 110, signal_bp: float = 14.0, check: bool = True) -> dict:
    """Re-derive market.make's hidden draws (same RNG stream, same order, same float expressions).

    Returns score, beta, mkt, strength, k and the per-session log-return matrix split into market / signal / idio parts.
    With ``check`` the closes are rebuilt and must equal ``market.make``'s exactly."""
    from research.synth_lab import market as M
    sc = M.SCENARIOS[scenario] if isinstance(scenario, str) else scenario
    rng = np.random.default_rng([seed, M.STREAMS.get(sc.name, crc32(sc.name.encode()))])
    T = M.WARM + sessions
    score = rng.standard_normal(names)
    score = (score - score.mean()) / score.std()
    beta = np.clip(1.0 + 0.3 * rng.standard_normal(names), 0.4, 1.8)
    idio = np.clip(0.016 + 0.004 * rng.standard_normal(names), 0.009, 0.03)
    mkt = sc.market_drift + sc.market_vol * rng.standard_normal(T)
    vol_mult = np.ones(T)
    gap = np.zeros((T, names))
    extra = np.zeros((T, names))
    for kind, at, par in sc.events:
        t0 = M.WARM + at
        if t0 >= T:
            continue
        if kind == "crash":
            mkt[t0] = par
            vol_mult[t0 + 1: t0 + 15] = 2.2
        elif kind == "slide":
            mkt[t0: t0 + 5] = par
        elif kind == "vol":
            vol_mult[t0: t0 + 20] = par
        elif kind == "gaps":
            hit = rng.random((T, names)) < 0.08
            gap[hit] = par * rng.standard_normal(int(hit.sum()))
            gap[: M.WARM] = 0.0
        elif kind == "illiquid":
            rng.choice(names, names // 2, replace=False)
        elif kind == "pump":
            who = rng.choice(names, 3, replace=False)
            extra[t0: t0 + 5, who] += np.log1p(par) / 5
            extra[t0 + 5: t0 + 8, who] -= np.log1p(par) / 3
        elif kind == "fakeout":
            for t in range(M.WARM, T - 4, 6):
                who = rng.choice(names, 4, replace=False)
                extra[t, who] += par
                extra[t + 1: t + 4, who] -= par / 3 * 1.2
    strength = np.zeros(T)
    strength[: M.WARM] = 1.0
    for start, value in sc.signal:
        strength[M.WARM + start:] = value
    noise = rng.standard_normal((T, names))
    r = (beta[None, :] * mkt[:, None] + (signal_bp / 1e4 / 2.0) * strength[:, None] * score[None, :]
         + idio[None, :] * vol_mult[:, None] * noise + extra)
    close = 200.0 * np.exp(rng.uniform(-0.8, 1.2, names))[None, :] * np.exp(np.cumsum(r, axis=0))
    syms = [f"SYN{j:03d}" for j in range(names)]
    if check:
        mk = M.make(sc, seed, names=names, sessions=sessions, signal_bp=signal_bp)
        made = np.column_stack([mk.frames[s]["close"].to_numpy() for s in syms])
        if not np.array_equal(made, close):
            raise RuntimeError("latent re-derivation does not reproduce market.make closes")
    k = signal_bp / 1e4 / 2.0
    market_part = beta[None, :] * mkt[:, None]
    signal_part = k * strength[:, None] * score[None, :]
    return {"symbols": syms, "score": score, "beta": beta, "mkt": mkt, "strength": strength, "k": k, "r": r,
            "market_part": market_part, "signal_part": signal_part, "idio_part": r - market_part - signal_part,
            "close": close}


# ------------------------------------------------------------------------------------------------- the runs --
def month_jobs(seeds, faults: str):
    from research.synth_lab import sim_month as SM
    flags = {"clean": (False,), "faulty": (True,), "both": (False, True)}[faults]
    return [(sc, seed, f, SM.MONTH_SESSIONS, SM.FAULTS_MONTH, {"trade_log": True})
            for sc in SM.month_scenarios() for seed in seeds for f in flags]


def run_name(scenario_name: str, seed: int, faulty: bool) -> str:
    return f"{scenario_name}_{seed}_{'faulty' if faulty else 'clean'}.json"


def _write_json(path: Path, obj) -> None:
    from core.atomic_io import atomic_write_text
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(obj, default=str))


def _one(job):
    from research.synth_lab.pipeline import run_one
    return run_one(job)


def run_jobs(jobs, out: Path, workers: int = 1) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (out / run_name(j[0].name, j[1], j[2])).exists()]
    if workers <= 1:
        for j in todo:
            _write_json(out / run_name(j[0].name, j[1], j[2]), _one(j))
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for j, res in zip(todo, ex.map(_one, todo)):
                _write_json(out / run_name(j[0].name, j[1], j[2]), res)
    return [out / run_name(j[0].name, j[1], j[2]) for j in jobs]


# -------------------------------------------------------------------------------------- counterfactual engine --
BASE_ARM = {"entry": "buystop", "ideal": False, "stop": None, "exit": "base", "cost_mult": 1.0}


def atr14(H, L, C, i: int) -> float:
    lo = max(1, i - 13)
    tr = [max(H[t] - L[t], abs(H[t] - C[t - 1]), abs(L[t] - C[t - 1])) for t in range(lo, i + 1)]
    return float(np.mean(tr)) if tr else float("nan")


def simulate(plan, O, H, L, C, i_sig: int, arm: dict | None = None, *, atr: float | None = None,
             hold_cap: int | None = None) -> dict:
    """Settle one lane order stand-alone, mirroring the pipeline's PaperBook on daily bars (fill session marked,
    gap/stop/target/time order, breakeven trail armed after the exit checks), with ONE rule changed by ``arm``.

    Bars beyond the arrays do not exist: a hold that runs past them is OPEN_AT_END, marked at the last close."""
    a = {**BASE_ARM, **(arm or {})}
    entry, stop, target = (float(x) for x in plan)
    n = len(C)
    f = i_sig + 1
    if f >= n:
        return {"status": "NO_BARS", "filled": False}
    if a["stop"] is not None:
        if atr is None or not math.isfinite(atr) or atr <= 0:
            return {"status": "NO_ATR", "filled": False}
        stop = entry - float(a["stop"]) * atr
        if stop <= 0:
            return {"status": "INVALID_STOP", "filled": False}
    o, h, l = O[f], H[f], L[f]
    if a["entry"] == "buystop":
        if h < entry:
            return {"status": "NOT_TRIGGERED", "filled": False}
        raw = entry if a["ideal"] else max(o, entry)
    elif a["entry"] == "nextopen":
        raw = o
    elif a["entry"] == "limit":
        if l > entry:
            return {"status": "NOT_TRIGGERED", "filled": False}
        raw = min(o, entry)
    else:
        raise ValueError(a["entry"])
    if not (stop < raw < target):
        return {"status": "OUTSIDE_STOP_TARGET", "filled": False}
    slip = 0.0 if a["ideal"] else SLIP_BPS * a["cost_mult"] / 1e4
    fill = raw * (1 + slip)
    risk = fill - stop
    qty = int(min(CAPITAL * RISK_PCT / 100.0 / risk, CAPITAL * NAME_CAP / fill)) if risk > 0 else 0
    if qty < 1:
        return {"status": "QTY_ZERO", "filled": False}
    ex = a["exit"]
    hold = {"time3": 3, "time5": 5, "time10": 10}.get(ex, HOLD)
    use_target = not ex.startswith("time")
    use_trail = ex == "base"
    trail = 0.0
    last = min(f + hold - 1, n - 1) if hold_cap is None else min(f + hold - 1, n - 1, hold_cap)
    xi = exit_raw = reason = None
    for i in range(f, last + 1):
        op, hi, lo, cl = O[i], H[i], L[i], C[i]
        lvl = max(stop, trail)
        trailed = lvl > stop
        if op <= lvl:
            xi, exit_raw, reason = i, op, ("GAP_BREAKEVEN" if trailed else "GAP_STOP")
        elif use_target and op >= target:
            xi, exit_raw, reason = i, op, "GAP_TARGET"
        elif lo <= lvl:
            xi, exit_raw, reason = i, lvl, ("BREAKEVEN_STOP" if trailed else "STOP")
        elif use_target and hi >= target:
            xi, exit_raw, reason = i, target, "TARGET"
        elif i - f + 1 >= hold:
            xi, exit_raw, reason = i, cl, "MAX_HOLD"
        if xi is not None:
            break
        if use_trail and trail < fill and hi >= fill * (1 + BE_PCT / 100.0):
            trail = fill
    open_end = xi is None
    if open_end:
        xi, exit_raw, reason = last, C[last], "OPEN_AT_END"
    from research.auto_research.costs import india_cash_costs
    exit_net = exit_raw * (1 - slip)
    cost = 0.0 if open_end else float(india_cash_costs(fill, exit_net, qty)) * a["cost_mult"]
    pnl = (exit_net - fill) * qty - cost
    return {"status": reason, "filled": True, "open_at_end": open_end, "fill_i": f, "exit_i": xi, "raw_fill": raw,
            "fill": fill, "exit_raw": exit_raw, "exit_net": exit_net, "stop": stop, "qty": qty, "cost": cost,
            "pnl": pnl, "R": pnl / (qty * risk), "pct": 100.0 * pnl / CAPITAL, "notional": qty * fill / CAPITAL,
            "ret_net": ((exit_net - fill) * qty - cost) / (qty * fill)}


# ---------------------------------------------------------------------------------- reconstruction of trades --
def _arrays(mk):
    syms = sorted(mk.frames)
    get = lambda k: {s: mk.frames[s][k].to_numpy(dtype=float) for s in syms}   # noqa: E731
    return get("open"), get("high"), get("low"), get("close")


def decompose(trade: dict, opened: dict, lat: dict, idx: dict, close: dict) -> dict:
    """Exact accounting identity of one closed book trade (see the pre-registration, section 3.1)."""
    s, j = trade["symbol"], lat["symbols"].index(trade["symbol"])
    f, x = idx[trade["entry_date"]], idx[trade["exit_date"]]
    raw_fill = float(opened["raw_fill"])
    entry_eff = float(trade["entry_price"])
    exit_net = float(trade["exit_price"])
    exit_raw = exit_net / (1 - SLIP_BPS / 1e4)
    qty = int(trade["qty"])
    r_unit = max(1e-9, entry_eff - float(trade["stop_price"]))
    cost = (exit_net - entry_eff) * qty - float(trade["pnl"])
    C = close[s]
    sl = slice(f, x + 1)
    sig = lat["signal_part"][sl, j]
    terms = {"market": float(lat["market_part"][sl, j].sum()),
             "selection": float(lat["k"] * lat["score"][j] * lat["strength"][f] * (x - f + 1)),
             "regime_change": float(lat["k"] * lat["score"][j] * (lat["strength"][sl] - lat["strength"][f]).sum()),
             "idiosyncratic": float(lat["idio_part"][sl, j].sum()),
             "entry_premium": -math.log(raw_fill / C[f - 1]),
             "exit_shortfall": -math.log(C[x] / exit_raw)}
    assert abs(sum(terms[k] for k in ("selection", "regime_change")) - float(sig.sum())) < 1e-12
    g = math.log(exit_raw / raw_fill)
    scale = (exit_raw - raw_fill) / (r_unit * g) if abs(g) > 1e-12 else raw_fill / r_unit
    comp = {k: v * scale for k, v in terms.items()}
    comp["slippage"] = -((entry_eff - raw_fill) + (exit_raw - exit_net)) / r_unit
    comp["costs"] = -cost / (qty * r_unit)
    total = sum(comp.values())
    sp = slice(f + 1, x + 1)
    post = {"market": float(lat["market_part"][sp, j].sum()),
            "selection": float(lat["k"] * lat["score"][j] * lat["strength"][f] * (x - f)),
            "regime_change": float(lat["k"] * lat["score"][j] * (lat["strength"][sp] - lat["strength"][f]).sum()),
            "idiosyncratic": float(lat["idio_part"][sp, j].sum()),
            "fill_session_after_trigger": math.log(C[f] / raw_fill),
            "exit_shortfall": terms["exit_shortfall"]}
    comp2 = {k: v * scale for k, v in post.items()}
    comp2["slippage"], comp2["costs"] = comp["slippage"], comp["costs"]
    return {"components": comp, "identity_residual": total - float(trade["realized_R"]), "log_gap": sum(terms.values()) - g,
            "components_postfill": comp2, "postfill_residual": sum(comp2.values()) - float(trade["realized_R"])}


def loss_label(comp: dict) -> str:
    neg = {k: v for k, v in comp.items() if v < 0}
    if not neg:
        return "NONE"
    market_side = {k: v for k, v in neg.items() if k not in ("costs", "slippage")}
    if not market_side or all(v > -1e-9 for v in market_side.values()):
        return "costs"
    return min(neg, key=neg.get)


def analyse_run(res: dict, scenario, *, n_random: int = 20) -> dict:
    """Every trade of one run + its counterfactual arms. ``scenario`` is the Scenario object of the run."""
    from product import trade_contract as TC
    from research.synth_lab import market as M
    seed, sessions = int(res["seed"]), int(res["sessions"])
    mk = M.make(scenario, seed, sessions=sessions)
    lat = latent(scenario, seed, sessions=sessions)
    O, H, L, C = _arrays(mk)
    idx = {str(d.date()): i for i, d in enumerate(mk.days)}
    tl = res["trade_log"]
    z = dict(zip(lat["symbols"], lat["score"]))
    beta = dict(zip(lat["symbols"], lat["beta"]))
    univ_rank = {s: r + 1 for r, s in enumerate(sorted(z, key=lambda s: -z[s]))}
    cands_by = {ln["session"]: ln["candidates"] for ln in tl["lanes"]}
    opened = {(o["symbol"], o["fill_session"]): o for o in tl["opened"]}
    contract = TC.PAPER_NEXT_SESSION.derive(slippage_pct_per_side=SLIP_BPS / 100.0)

    trades = []
    for t in tl["closed"]:
        op = opened[(t["symbol"], t["entry_date"])]
        sig_i = idx[op["signal_session"]]
        f, x = idx[t["entry_date"]], idx[t["exit_date"]]
        d = decompose(t, op, lat, idx, C)
        n_after = len(C[t["symbol"]]) - (sig_i + 1)
        c = contract.derive(max_hold_sessions=max(1, min(HOLD, n_after)))
        sl = slice(sig_i + 1, sig_i + 1 + c.required_sessions)
        bars = {k: arr[t["symbol"]][sl] for k, arr in (("open", O), ("high", H), ("low", L), ("close", C))}
        out = TC.settle(c, op["plan"], bars)
        cands = cands_by.get(op["signal_session"]) or {}
        crank = sorted(cands, key=lambda s: -z[s])
        trades.append({
            "scenario": res["scenario"], "seed": seed, "faulty": bool(res["faults_injected"]), "symbol": t["symbol"],
            "signal_session": op["signal_session"], "fill_session": t["entry_date"], "exit_session": t["exit_date"],
            "plan": op["plan"], "raw_fill": op["raw_fill"], "entry_price": t["entry_price"], "exit_price": t["exit_price"],
            "exit_reason": t["exit_reason"], "holding_sessions": x - f + 1, "R": t["realized_R"], "pnl": t["pnl"],
            "qty": t["qty"], "costs_rs": (t["exit_price"] - t["entry_price"]) * t["qty"] - t["pnl"],
            "costs_R": d["components"]["costs"], "mae_r": out.mae_r, "mfe_r": out.mfe_r, "contract_status": out.status,
            "contract_exit_offset_match": bool(out.filled and out.exit_offset == x - (sig_i + 1)),
            "market_move_hold": float(lat["mkt"][f: x + 1].sum()), "beta": float(beta[t["symbol"]]),
            "latent_score": float(z[t["symbol"]]), "latent_rank_in_candidates": (crank.index(t["symbol"]) + 1) if t["symbol"] in crank else None,
            "candidates": len(cands), "latent_rank_in_universe": univ_rank[t["symbol"]],
            "strength_at_entry": float(lat["strength"][f]), "strength_mean_hold": float(lat["strength"][f: x + 1].mean()),
            "components": d["components"], "identity_residual": d["identity_residual"],
            "components_postfill": d["components_postfill"], "postfill_residual": d["postfill_residual"],
            "label_postfill": loss_label(d["components_postfill"]) if t["realized_R"] < 0 else "WIN" if t["realized_R"] > 0 else "ZERO",
            "label": loss_label(d["components"]) if t["realized_R"] < 0 else "WIN" if t["realized_R"] > 0 else "ZERO"})

    open_end = [{"symbol": p["symbol"], "fill_session": p["entry_date"], "mark_pct": 100.0 * (p["mark_close"] - p["entry_price"]) * p["qty"] / CAPITAL}
                for p in tl["open_at_end"]]

    # counterfactual arms over the logged lane orders (picks of each signal session)
    def orders_of(pick_fn):
        rows = []
        for ln in tl["lanes"]:
            sig_i = idx[ln["session"]]
            for s in pick_fn(ln):
                if s in ln["candidates"]:
                    rows.append((s, sig_i, ln["candidates"][s]))
        return rows

    def settle_all(rows, arm, **kw):
        out = []
        for s, sig_i, plan in rows:
            r = simulate(plan, O[s], H[s], L[s], C[s], sig_i, arm, atr=atr14(H[s], L[s], C[s], sig_i))
            r.update(symbol=s, sig_i=sig_i)
            out.append(r)
        return out

    lane_rows = orders_of(lambda ln: ln["picks"])
    arms = {}
    base = settle_all(lane_rows, BASE_ARM)
    arms["baseline"] = base
    for name, arm in (("entry_nextopen", {"entry": "nextopen"}), ("entry_limit", {"entry": "limit"}),
                      ("exec_ideal", {"ideal": True}), ("stop_atr1.0", {"stop": 1.0}), ("stop_atr1.5", {"stop": 1.5}),
                      ("stop_atr2.0", {"stop": 2.0}), ("exit_no_trail", {"exit": "no_trail"}), ("exit_time3", {"exit": "time3"}),
                      ("exit_time5", {"exit": "time5"}), ("exit_time10", {"exit": "time10"}),
                      ("cost_zero", {"cost_mult": 0.0}), ("cost_2x", {"cost_mult": 2.0})):
        arms[name] = settle_all(lane_rows, arm)
    # selection arms
    sgn = lambda i: 1.0 if lat["strength"][min(i, len(lat["strength"]) - 1)] >= 0 else -1.0   # noqa: E731
    arms["sel_oracle"] = settle_all(orders_of(lambda ln: sorted(ln["candidates"], key=lambda s: -z[s])[:5]), BASE_ARM)
    arms["sel_oracle_signed"] = settle_all(orders_of(
        lambda ln: sorted(ln["candidates"], key=lambda s: -z[s] * sgn(idx[ln["session"]] + 1))[:5]), BASE_ARM)
    arms["sel_equal_weight"] = settle_all(orders_of(lambda ln: list(ln["candidates"])), BASE_ARM)
    rnd = []
    for d in range(n_random):
        def pick(ln, d=d):
            names = sorted(ln["candidates"])
            g = np.random.default_rng([BOOT_SEED, seed, idx[ln["session"]], d])
            return list(g.choice(names, size=min(5, len(names)), replace=False)) if names else []
        rnd.append(settle_all(orders_of(pick), BASE_ARM))
    # regime oracle participation: baseline orders, kept only when planted strength on the fill session > 0
    arms["regime_oracle"] = [r if r.get("filled") and lat["strength"][r["fill_i"]] > 0 else {**r, "filled": False, "status": "SKIPPED_ORACLE"}
                             for r in base]
    for r in arms["regime_oracle"]:
        if not r.get("filled"):
            r.pop("pct", None)
    # exposure: beta-hedged baseline
    hedged = []
    for r in base:
        if r.get("filled"):
            hp = 100.0 * r["notional"] * beta[r["symbol"]] * float(lat["mkt"][r["fill_i"]: r["exit_i"] + 1].sum())
            hedged.append({**r, "pct": r["pct"] - hp, "hedge_pct": hp})
        else:
            hedged.append(r)
    arms["exposure_hedged"] = hedged

    def summ(rows):
        n = len(rows)
        filled = [r for r in rows if r.get("filled")]
        closed = [r for r in filled if not r.get("open_at_end")]
        return {"orders": n, "filled": len(filled), "closed": len(closed),
                "pct_sum": float(sum(r["pct"] for r in filled if "pct" in r)),
                "pct_per_order": (float(sum(r["pct"] for r in filled if "pct" in r)) / n) if n else None,
                "R_sum_closed": float(sum(r["R"] for r in closed)), "notional_sum": float(sum(r["notional"] for r in filled))}

    summary = {k: summ(v) for k, v in arms.items()}
    rs = [summ(v) for v in rnd]
    summary["sel_random"] = {"orders": float(np.mean([x["orders"] for x in rs])) if rs else 0,
                             "filled": float(np.mean([x["filled"] for x in rs])) if rs else 0,
                             "closed": float(np.mean([x["closed"] for x in rs])) if rs else 0,
                             "pct_sum": float(np.mean([x["pct_sum"] for x in rs])) if rs else 0.0,
                             "pct_per_order": float(np.mean([x["pct_per_order"] or 0.0 for x in rs])) if rs else None,
                             "R_sum_closed": float(np.mean([x["R_sum_closed"] for x in rs])) if rs else 0.0,
                             "notional_sum": float(np.mean([x["notional_sum"] for x in rs])) if rs else 0.0}

    # baseline engine vs the book's actual trades
    book_fills = {(t["symbol"], t["fill_session"]): t for t in trades}
    match = tried = 0
    for r in base:
        if not r.get("filled"):
            continue
        key = (r["symbol"], str(mk.days[r["fill_i"]].date()))
        if key in book_fills:
            tried += 1
            t = book_fills[key]
            match += int(str(mk.days[r["exit_i"]].date()) == t["exit_session"] and abs(r["R"] - t["R"]) < 0.01)
    base_filled_closed = [r for r in base if r.get("filled") and not r.get("open_at_end")]
    return {"scenario": res["scenario"], "seed": seed, "faulty": bool(res["faults_injected"]), "trades": trades,
            "open_at_end": open_end, "arms": summary,
            "base_notional_mean": float(np.mean([r["notional"] for r in base if r.get("filled")])) if any(r.get("filled") for r in base) else None,
            "base_fills": [{"ret_net": r["ret_net"], "notional": r["notional"], "fill": r["fill"], "exit_net": r["exit_net"],
                            "open_at_end": r["open_at_end"]} for r in base if r.get("filled")],
            "engine_vs_book": {"book_trades": len(trades), "engine_closed": len(base_filled_closed),
                               "compared": tried, "matched": match}}


def equal_notional(per_run: list[dict]) -> None:
    """Sizing arm: each filled baseline order gets the regime's mean baseline notional (gross exposure matched)."""
    from research.auto_research.costs import india_cash_costs
    by: dict[str, list[float]] = {}
    for a in per_run:
        by.setdefault(a["scenario"], []).extend(f["notional"] for f in a["base_fills"])
    for a in per_run:
        nbar = float(np.mean(by[a["scenario"]])) if by[a["scenario"]] else 0.0
        tot = 0.0
        for f in a["base_fills"]:
            qty = int(nbar * CAPITAL / f["fill"])
            if qty < 1:
                continue
            cost = 0.0 if f["open_at_end"] else float(india_cash_costs(f["fill"], f["exit_net"], qty))
            tot += 100.0 * ((f["exit_net"] - f["fill"]) * qty - cost) / CAPITAL
        b = a["arms"]["baseline"]
        a["arms"]["sizing_equal_notional"] = {**b, "pct_sum": tot, "pct_per_order": tot / b["orders"] if b["orders"] else None}


# --------------------------------------------------------------------------------------------- statistics --
def cluster_stats(values_by_seed: dict, *, boot: int = 2000) -> dict:
    """Mean over seed clusters, cluster SE, t interval and a seed-cluster bootstrap 95% interval."""
    seeds = sorted(values_by_seed)
    x = np.asarray([values_by_seed[s] for s in seeds], dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return {"n_seeds": 0, "mean": None}
    m = float(x.mean())
    if n < 2:
        return {"n_seeds": n, "mean": m, "se": None}
    se = float(x.std(ddof=1) / math.sqrt(n))
    from scipy import stats
    t = float(stats.t.ppf(0.975, n - 1))
    g = np.random.default_rng(BOOT_SEED)
    bs = x[g.integers(0, n, size=(boot, n))].mean(axis=1)
    return {"n_seeds": n, "mean": m, "se": se, "t95": [m - t * se, m + t * se],
            "boot95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]}


def regime_report(per_run: list[dict], scenario: str) -> dict:
    runs = [a for a in per_run if a["scenario"] == scenario]
    trades = [t for a in runs for t in a["trades"]]
    seeds = sorted({a["seed"] for a in runs})
    n = len(trades)
    out = {"runs": len(runs), "seeds": seeds, "closed_trades": n,
           "mean_R": float(np.mean([t["R"] for t in trades])) if n else None,
           "win_rate": float(np.mean([t["R"] > 0 for t in trades])) if n else None,
           "near_scratch_losses": sum(1 for t in trades if -0.1 < t["R"] < 0),
           "losses": sum(1 for t in trades if t["R"] < 0),
           "exit_reasons": {}, "loss_labels": {}, "max_identity_residual": max((abs(t["identity_residual"]) for t in trades), default=0.0)}
    for t in trades:
        out["exit_reasons"][t["exit_reason"]] = out["exit_reasons"].get(t["exit_reason"], 0) + 1
        if t["R"] < 0:
            out["loss_labels"][t["label"]] = out["loss_labels"].get(t["label"], 0) + 1
    # per-trade identity components: per-seed mean (trades of clean+faulty runs of one seed share a market)
    comp = {}
    for c in COMPONENTS:
        by = {s: float(np.mean([t["components"][c] for t in trades if t["seed"] == s]))
              for s in seeds if any(t["seed"] == s for t in trades)}
        comp[c] = {**cluster_stats(by), "pooled_mean": float(np.mean([t["components"][c] for t in trades])) if n else None}
    out["components_R_per_trade"] = comp
    out["components_postfill_R_per_trade"] = {
        c: {**cluster_stats({s: float(np.mean([t["components_postfill"][c] for t in trades if t["seed"] == s]))
                             for s in seeds if any(t["seed"] == s for t in trades)}),
            "pooled_mean": float(np.mean([t["components_postfill"][c] for t in trades])) if n else None}
        for c in COMPONENTS_POSTFILL}
    losers = [t for t in trades if t["R"] < 0]
    out["losers_components_R"] = {c: float(np.mean([t["components"][c] for t in losers])) if losers else None for c in COMPONENTS}
    out["losers_components_postfill_R"] = {c: float(np.mean([t["components_postfill"][c] for t in losers])) if losers else None
                                           for c in COMPONENTS_POSTFILL}
    out["loss_labels_postfill"] = {}
    for t in losers:
        out["loss_labels_postfill"][t["label_postfill"]] = out["loss_labels_postfill"].get(t["label_postfill"], 0) + 1
    out["max_postfill_residual"] = max((abs(t["postfill_residual"]) for t in trades), default=0.0)
    out["loss_size"] = {"full_stop_R_le_-0.9": sum(1 for t in losers if t["R"] <= -0.9),
                        "partial_-0.9_to_-0.1": sum(1 for t in losers if -0.9 < t["R"] <= -0.1),
                        "scratch_-0.1_to_0": sum(1 for t in losers if t["R"] > -0.1),
                        "loss_R_sum": float(sum(t["R"] for t in losers)),
                        "full_stop_R_sum": float(sum(t["R"] for t in losers if t["R"] <= -0.9)),
                        "scratch_R_sum": float(sum(t["R"] for t in losers if t["R"] > -0.1))}
    for k in ("mae_r", "mfe_r", "latent_rank_in_candidates", "strength_at_entry", "strength_mean_hold", "holding_sessions",
              "market_move_hold", "costs_R"):
        xs = [t[k] for t in trades if t.get(k) is not None and math.isfinite(float(t[k]))]
        out[f"mean_{k}"] = float(np.mean(xs)) if xs else None
    out["losers_mean_mfe_r"] = float(np.mean([t["mfe_r"] for t in losers if math.isfinite(t["mfe_r"])])) if losers else None
    out["losers_reaching_1R_mfe"] = sum(1 for t in losers if math.isfinite(t["mfe_r"]) and t["mfe_r"] >= 1.0)
    out["open_at_end_positions"] = sum(len(a["open_at_end"]) for a in runs)
    # arms: per-seed mean % per order and per-seed paired difference vs baseline
    arm_names = sorted(runs[0]["arms"]) if runs else []
    arms = {}
    for name in arm_names:
        def per_seed(key, name=name):
            vals = {}
            for s in seeds:
                rs = [a["arms"][name] for a in runs if a["seed"] == s]
                o = sum(r["orders"] for r in rs)
                vals[s] = (sum(r[key] for r in rs) / o) if (key == "pct_sum" and o) else (
                    sum(r["R_sum_closed"] for r in rs) / max(1e-9, sum(r["closed"] for r in rs)) if key == "R" and sum(r["closed"] for r in rs) else float("nan"))
            return vals
        pct, R = per_seed("pct_sum"), per_seed("R")
        base_pct = {s: (sum(a["arms"]["baseline"]["pct_sum"] for a in runs if a["seed"] == s) /
                        max(1, sum(a["arms"]["baseline"]["orders"] for a in runs if a["seed"] == s))) for s in seeds}
        diff = {s: pct[s] - base_pct[s] for s in seeds}
        arms[name] = {"pct_per_order": cluster_stats(pct), "R_per_closed_trade": cluster_stats(R),
                      "minus_baseline_pct_per_order": cluster_stats(diff),
                      "orders": sum(a["arms"][name]["orders"] for a in runs),
                      "filled": sum(a["arms"][name]["filled"] for a in runs),
                      "closed": sum(a["arms"][name]["closed"] for a in runs)}
    out["arms"] = arms
    ev = [a["engine_vs_book"] for a in runs]
    out["engine_vs_book"] = {k: sum(e[k] for e in ev) for k in ("book_trades", "engine_closed", "compared", "matched")}
    return out


def check_registered(results: list[dict], registered: dict) -> dict:
    """Do the reconstructed runs equal the registered sim_month runs?"""
    reg = {(r["scenario"], r["seed"], r["faults_injected"]): r for r in registered.get("per_run") or []}
    rows, ok = [], True
    for res in results:
        key = (res["scenario"], res["seed"], res["faults_injected"])
        r = reg.get(key)
        if r is None:
            continue
        same = {k: res.get(k) == r.get(k) for k in ("paper_pnl_pct", "unrealized_pnl_pct", "costs_pct", "entries", "closed_trades")}
        ok &= all(same.values())
        rows.append({"run": list(key), "same": same, "all_same": all(same.values())})
    scen = {}
    for name, v in (registered.get("scenarios") or {}).items():
        rr = [x for res in results if res["scenario"] == name for x in res["closed_r"]]
        if rr:
            scen[name] = {"registered_mean_r": v.get("mean_r"), "reconstructed_mean_r": float(np.mean(rr)),
                          "registered_n": v.get("closed_trades"), "reconstructed_n": len(rr),
                          "same": v.get("closed_trades") == len(rr) and abs(float(np.mean(rr)) - float(v.get("mean_r"))) < 1e-9}
            ok &= scen[name]["same"]
    return {"all_reproduced": bool(ok and rows), "runs_compared": len(rows), "runs": rows, "scenarios": scen}


def analyse(run_dir: Path, registered: Path | None = None) -> dict:
    from research.synth_lab import sim_month as SM
    scen = {s.name: s for s in SM.month_scenarios()}
    results = [json.loads(p.read_text()) for p in sorted(run_dir.glob("*.json"))]
    per_run = [analyse_run(r, scen[r["scenario"]]) for r in results]
    equal_notional(per_run)
    report = {"prereg": PREREG, "evidence_class": EVIDENCE, "runs": len(results),
              "regimes": {name: regime_report(per_run, name) for name in sorted({a["scenario"] for a in per_run})}}
    if registered is not None and registered.exists():
        report["reproduction"] = check_registered(results, json.loads(registered.read_text()))
    report["trades"] = [{k: v for k, v in t.items()} for a in per_run for t in a["trades"]]
    report["open_at_end"] = [{**o, "scenario": a["scenario"], "seed": a["seed"], "faulty": a["faulty"]}
                             for a in per_run for o in a["open_at_end"]]
    return report


def _seeds(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seeds", required=True)
    r.add_argument("--faults", choices=("clean", "faulty", "both"), default="both")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--out", required=True)
    an = sub.add_parser("analyse")
    an.add_argument("--runs", required=True)
    an.add_argument("--out", required=True)
    an.add_argument("--registered", default="")
    a = ap.parse_args()
    os.environ.setdefault("QT_RUNTIME_ROOT", tempfile.mkdtemp(prefix="qt_lossattr_rt_"))
    from data import egress_guard
    egress_guard.install()
    if a.cmd == "run":
        paths = run_jobs(month_jobs(_seeds(a.seeds), a.faults), Path(a.out), a.workers)
        print(json.dumps({"runs": len(paths), "out": a.out}))
        return 0
    rep = analyse(Path(a.runs), Path(a.registered) if a.registered else None)
    _write_json(Path(a.out), rep)
    print(json.dumps({"runs": rep["runs"], "reproduced": (rep.get("reproduction") or {}).get("all_reproduced")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
