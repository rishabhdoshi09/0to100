"""Does QuantTerm have genuine stock-selection alpha? Controlled factorial (PR-2026-12-26-SELECTION-FACTORIAL).

    PYTHONPATH=. python -m research.synth_lab.selection_factorial run --seeds 61001-61008 --out <dir>/runs
    PYTHONPATH=. python -m research.synth_lab.selection_factorial analyse --runs <dir>/runs --out <dir>/factorial.json

Controlled markets that vary market drift, crashes, signal sign and signal STRENGTH independently (cells S1..S7 x
signal levels). ``run`` drives the PRODUCTION ranking (scanner -> adaptive service freeze/settle/lane, exactly as
``pipeline.run_one``) over each market and logs QuantTerm's cohort ranking, lane picks and scanner plans per session
(resumable, one JSON per run). ``analyse`` measures information (rank IC raw / beta / beta+sector adjusted), executable
long-only economics after costs, the SIGNAL and HINDSIGHT oracle ceilings (diagnostic, kept apart), and separates
SELECTION, PARTICIPATION and EXECUTION.

Own generator: market.py (SCENARIOS/STREAMS/seeds) and participation_scenarios.py are not touched. Truth is used for
the oracles and the attribution only; the ranking under test never sees it. SYNTHETIC LABORATORY · NOT MARKET EVIDENCE.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd

PREREG = "PR-2026-12-26-SELECTION-FACTORIAL"
EVIDENCE = "SYNTHETIC LABORATORY · NOT MARKET EVIDENCE"
WARM = 290
NAMES = 60
SECTORS = 10
SESSIONS = 40
START = "2041-01-01"                 # dates no real session uses
H = 5                                # primary horizon
TOPK = 5
LEVELS = (14.0, 60.0, 150.0)
CAPITAL = 10_000_000.0
SLIP_BPS = 3.0
SWITCH_COST = 0.00125                # participation: one-way cost per unit change of exposure
BOOT_SEED = 20261226


@dataclass(frozen=True)
class Cell:
    name: str
    drift_bp: float = 0.0
    mkt_vol: float = 0.009
    signal_bp: float = 0.0
    schedule: tuple = ((0, 1.0),)    # (eval session, strength)
    crash: tuple | None = None       # (eval session, log return)
    sessions: int = SESSIONS
    family: str = ""
    constant_signal: bool = True


def cells() -> list[Cell]:
    out = [Cell("S1_drift_nosignal", drift_bp=10.0, signal_bp=0.0, family="S1"),
           Cell("S7_noise", signal_bp=0.0, family="S7")]
    for L in LEVELS:
        t = f"L{int(L)}"
        out += [Cell(f"S2_flat_predictable_{t}", signal_bp=L, family="S2"),
                Cell(f"S3_falling_outperformers_{t}", drift_bp=-15.0, signal_bp=L, family="S3"),
                Cell(f"S4_signal_no_market_{t}", mkt_vol=0.0, signal_bp=L, family="S4"),
                Cell(f"S5_crash_no_reversal_{t}", drift_bp=4.0, signal_bp=L, crash=(20, -0.06), family="S5"),
                Cell(f"S6_reversal_no_crash_{t}", drift_bp=4.0, signal_bp=L, schedule=((0, 1.0), (20, -1.0)), family="S6",
                     constant_signal=False)]
    return out


CELLS = {c.name: c for c in cells()}


def make(cell: Cell, seed: int, *, names: int = NAMES) -> dict:
    """r = beta*m + sector factor + k*s_t*z + idio*eps; OHLCV built as in market.py. Returns frames + truth."""
    rng = np.random.default_rng([int(seed), crc32(cell.name.encode())])
    T = WARM + cell.sessions
    days = pd.bdate_range(START, periods=T)
    z = rng.standard_normal(names)
    z = (z - z.mean()) / z.std()
    beta = np.clip(1.0 + 0.3 * rng.standard_normal(names), 0.4, 1.8)
    idio = np.clip(0.016 + 0.004 * rng.standard_normal(names), 0.009, 0.03)
    sector = np.arange(names) % SECTORS
    m = cell.drift_bp / 1e4 + cell.mkt_vol * rng.standard_normal(T)
    f = 0.005 * rng.standard_normal((T, SECTORS))
    vol_mult = np.ones(T)
    if cell.crash is not None:
        t0 = WARM + cell.crash[0]
        m[t0] = cell.crash[1]
        vol_mult[t0 + 1: t0 + 15] = 2.2
        m[t0 + 1: t0 + 15] = cell.drift_bp / 1e4 + 2.2 * max(cell.mkt_vol, 0.009) * rng.standard_normal(len(m[t0 + 1: t0 + 15]))
    s = np.zeros(T)
    if cell.signal_bp > 0:
        s[:WARM] = 1.0
        for start, v in cell.schedule:
            s[WARM + start:] = v
    k = cell.signal_bp / 1e4 / 2.0
    eps = rng.standard_normal((T, names))
    r = beta[None, :] * m[:, None] + f[:, sector] + k * s[:, None] * z[None, :] + idio[None, :] * vol_mult[:, None] * eps
    close = 200.0 * np.exp(rng.uniform(-0.8, 1.2, names))[None, :] * np.exp(np.cumsum(r, axis=0))
    prev = np.vstack([close[:1], close[:-1]])
    open_ = prev * np.exp(0.25 * idio[None, :] * rng.standard_normal((T, names)))
    spread = np.abs(idio[None, :] * vol_mult[:, None] * rng.standard_normal((T, names))) * 0.6
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread)
    base_turnover = 4e7 * np.exp(rng.uniform(0.0, 2.5, names))
    volume = base_turnover[None, :] / close * np.exp(0.35 * rng.standard_normal((T, names))) * (1.0 + 18.0 * np.abs(r))
    syms = [f"SYN{j:03d}" for j in range(names)]
    frames = {syms[j]: pd.DataFrame({"date": days, "open": open_[:, j], "high": high[:, j], "low": low[:, j],
                                     "close": close[:, j], "volume": np.maximum(1.0, np.round(volume[:, j])),
                                     "deliv_per": np.nan}) for j in range(names)}
    return {"cell": cell, "seed": int(seed), "frames": frames, "days": list(days), "first_eval": WARM, "symbols": syms,
            "O": open_, "H": high, "L": low, "C": close, "truth": {"z": z, "beta": beta, "sector": sector, "m": m, "f": f,
                                                                    "s": s, "k": k, "idio": idio}}


# ------------------------------------------------------------------------------------- the production ranking --
def rank_run(cell: Cell, seed: int, *, sessions: int | None = None) -> dict:
    """QuantTerm's ranking per evaluation session: scanner -> Service.freeze -> settle -> lane (as pipeline.run_one)."""
    import logging
    logging.disable(logging.WARNING)
    from product.adaptive import service as SV
    from research.synth_lab.pipeline import _scan
    mk = make(cell, seed)
    n = cell.sessions if sessions is None else min(int(sessions), cell.sessions)
    base = Path(tempfile.mkdtemp(prefix=f"selfact_{cell.name}_{seed}_"))
    names = mk["symbols"]
    sector = {s: f"SECTOR{j % SECTORS}" for j, s in enumerate(names)}
    indexed = {s: f.set_index("date") for s, f in mk["frames"].items()}
    lanes = []
    for e in range(n):
        i = mk["first_eval"] + e
        session = str(mk["days"][i].date())
        cut = {s: fr.iloc[: i + 1] for s, fr in indexed.items()}
        hist = lambda s, cut=cut: cut.get(s)                                    # noqa: E731
        store = {s: mk["frames"][s].iloc[max(0, i - 299): i + 1].reset_index(drop=True) for s in names}
        scan = _scan(store)
        for r in scan.get("records") or []:
            r["sector"] = sector.get(str(r.get("symbol")), "")
        SV.Service(base).freeze(scan, history=hist)
        SV.Service(base).settle(history=hist, calendar=[str(d.date()) for d in mk["days"][: i + 1]])
        lane = SV.Service(base).lane(session)
        plans = {r["symbol"]: r for r in scan.get("records") or []}
        cands = {}
        for s in lane.get("order") or []:
            p = plans.get(s) or {}
            if p.get("entry") and p.get("stop") and p.get("target"):
                cands[s] = [float(p["entry"]), float(p["stop"]), float(p["target"])]
        lanes.append({"i": i, "e": e, "session": session, "available": bool(lane.get("available")),
                      "suspended": bool(lane.get("lane_suspended")), "state": lane.get("state"),
                      "order": list(lane.get("order") or []), "picks": list(lane.get("lane") or []), "candidates": cands})
    return {"prereg": PREREG, "cell": cell.name, "seed": int(seed), "sessions": n, "lanes": lanes}


def run_name(cell: str, seed: int) -> str:
    return f"{cell}_{seed}.json"


def run_jobs(cell_names, seeds, out: Path) -> list[Path]:
    from core.atomic_io import atomic_write_text
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for c in cell_names:
        for s in seeds:
            p = out / run_name(c, s)
            if not p.exists():
                atomic_write_text(p, json.dumps(rank_run(CELLS[c], s), default=str))
            paths.append(p)
    return paths


# ------------------------------------------------------------------------------------------------ measures --
def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    ra = pd.Series(a[ok]).rank().to_numpy()
    rb = pd.Series(b[ok]).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def simple_trade(mk: dict, j: int, i: int, h: int = H, notional: float = 0.10, cost_mult: float = 1.0) -> dict | None:
    """Long at the open of i+1, exit at the close of i+h; equal notional; India costs + 3 bp per side."""
    from research.auto_research.costs import india_cash_costs
    T = mk["C"].shape[0]
    if i + h >= T:
        return None
    slip = SLIP_BPS * cost_mult / 1e4
    entry = mk["O"][i + 1, j] * (1 + slip)
    exit_ = mk["C"][i + h, j] * (1 - slip)
    qty = int(notional * CAPITAL / entry)
    if qty < 1:
        return None
    cost = float(india_cash_costs(entry, exit_, qty)) * cost_mult
    pnl = (exit_ - entry) * qty - cost
    tr = mk["truth"]
    mret = float(np.expm1(tr["m"][i + 1: i + h + 1].sum()))
    return {"ret": pnl / (qty * entry), "pct": 100.0 * pnl / CAPITAL, "beta_adj": pnl / (qty * entry) - tr["beta"][j] * mret,
            "gross": mk["C"][i + h, j] / mk["O"][i + 1, j] - 1.0}


def decide(rule: str, C: np.ndarray, t: int) -> float:
    """Exposure for session t+1 decided at the close of t from bars 0..t only (HINDSIGHT is handled by the caller)."""
    C = C[: t + 1]
    if rule == "always":
        return 1.0
    if rule == "trend20":
        basket = np.r_[0.0, (C[1:] / C[:-1] - 1.0).mean(axis=1)]
        idx = np.cumprod(1.0 + basket)
        return 1.0 if idx[t] > idx[t - 19: t + 1].mean() else 0.0
    if rule == "breadth50":
        return 1.0 if (C[t] > C[t - 49: t + 1].mean(axis=0)).mean() > 0.5 else 0.0
    raise ValueError(rule)


def participation(mk: dict, sessions: int) -> dict:
    """EW universe basket close-to-close; exposure decided at close t earns t+1 (no look-ahead except HINDSIGHT)."""
    C = mk["C"]
    basket = np.r_[0.0, (C[1:] / C[:-1] - 1.0).mean(axis=1)]          # basket[t] = EW return on session t
    i0, i1 = mk["first_eval"], mk["first_eval"] + sessions - 1
    rules = {}
    for name in ("always", "trend20", "breadth50", "hindsight"):
        e_prev, tot = 0.0, 0.0
        for t in range(i0 - 1, i1):
            e = (1.0 if basket[t + 1] > 0 else 0.0) if name == "hindsight" else decide(name, C, t)
            tot += e * basket[t + 1] - SWITCH_COST * abs(e - e_prev)
            e_prev = e
        rules[name] = 100.0 * tot
    return rules


def replay_book(mk: dict, orders_by_i: dict, sessions: int) -> dict:
    """Executable long-only book: pipeline.run_one steps 1-2 (daily cap 8, concentration gate, PaperBook, India costs)."""
    from product import book_risk as BR
    from research.auto_research.costs import india_cash_costs
    from research.auto_research.paper_book import PaperBook
    book = PaperBook(CAPITAL, slippage_bps=SLIP_BPS, cost_model=india_cash_costs, max_positions=20)
    syms = mk["symbols"]
    col = {s: j for j, s in enumerate(syms)}
    sector = {s: f"SECTOR{j % SECTORS}" for j, s in enumerate(syms)}
    opened = notional = 0.0
    i0 = mk["first_eval"]
    for i in range(i0, i0 + sessions):
        session = str(mk["days"][i].date())
        bars = {s: (mk["O"][i, j], mk["H"][i, j], mk["L"][i, j], mk["C"][i, j]) for s, j in col.items()}
        today = 0
        for s, (entry, stop, target) in orders_by_i.get(i - 1, []):
            op, hi, _lo, _cl = bars[s]
            if today >= 8 or hi < entry:
                continue
            fill = max(op, entry)
            if not (stop < fill < target):
                continue
            rc = book.risk_capital()
            qty = int(min(rc * 0.5 / 100.0 / (fill - stop), rc * 0.10 / fill))
            if qty < 1:
                continue
            card = {"symbol": s, "sector": sector[s], "approved_quantity": qty, "entry": fill,
                    "approved_risk_pct": qty * (fill - stop) / rc * 100.0}
            if not BR.concentration_gate(card, list(book.open.values()), capital=rc)["ok"]:
                continue
            pos = book.open_position("EXPLORATION", s, fill, stop, target, session, 10, risk_pct_of_capital=0.5)
            if pos is None:
                continue
            pos.sector = sector[s]
            today += 1
            opened += 1
            notional += pos.qty * pos.entry_price
        book.mark(bars, session)
    last = i0 + sessions - 1
    unreal = sum((mk["C"][last, col[p.symbol]] - p.entry_price) * p.qty for p in book.open.values())
    return {"month_pct": 100.0 * (book.realized_pnl + unreal) / CAPITAL, "realized_pct": 100.0 * book.realized_pnl / CAPITAL,
            "closed": len(book.closed), "opened_per_session": opened / sessions,
            "notional_pct_per_session": 100.0 * notional / CAPITAL / sessions}


def analyse_run(res: dict) -> dict:
    from research.synth_lab import sim_trade_attribution as A
    cell = CELLS[res["cell"]]
    mk = make(cell, res["seed"])
    tr = mk["truth"]
    syms = mk["symbols"]
    col = {s: j for j, s in enumerate(syms)}
    T = mk["C"].shape[0]
    C, O, Hh, L = mk["C"], mk["O"], mk["H"], mk["L"]
    sessions = int(res["sessions"])
    flip = mk["first_eval"] + 20
    acc: dict[str, list] = {}

    def add(k, v):
        if v is not None and math.isfinite(v):
            acc.setdefault(k, []).append(float(v))

    qt_orders, oracle_orders = {}, {}
    for ln in res["lanes"]:
        i, order = ln["i"], ln["order"]
        if len(order) < 3:
            continue
        sgn = 1.0 if tr["s"][min(i + 1, T - 1)] >= 0 else -1.0
        js = [col[s] for s in order]
        pos = -np.arange(len(order), dtype=float)                          # higher = ranked better
        for h in (H, 10):
            if i + h >= T:
                continue
            fwd = np.log(C[i + h, js] / C[i, js])
            msum = tr["m"][i + 1: i + h + 1].sum()
            resid_all = np.log(C[i + h] / C[i]) - tr["beta"] * msum
            sec_mean = np.array([resid_all[tr["sector"] == q].mean() for q in range(SECTORS)])
            bs = resid_all[js] - sec_mean[tr["sector"][js]]
            tag = "" if h == H else "_h10"
            add("ic_raw" + tag, spearman(pos, fwd))
            add("ic_beta" + tag, spearman(pos, fwd - tr["beta"][js] * msum))
            add("ic_bs" + tag, spearman(pos, bs))
            add("ic_oracle_bs" + tag, spearman(tr["z"][js] * sgn, bs))
            if h == H:
                if not cell.constant_signal and i >= flip:
                    add("ic_bs_postflip", spearman(pos, bs))
                if not cell.constant_signal and i + h < flip:
                    add("ic_bs_preflip", spearman(pos, bs))
                n3 = max(1, len(js) // 3)
                add("spread_top_bottom_pct", 100.0 * (np.expm1(fwd[:n3]).mean() - np.expm1(fwd[-n3:]).mean()))
        # simple contract portfolios
        univ_rank = np.argsort(-tr["z"] * sgn)
        sets = {"qt": [col[s] for s in ln["picks"]][:TOPK], "ew_set": js,
                "oracle_set": sorted(js, key=lambda j: -tr["z"][j] * sgn)[:TOPK], "oracle_univ": list(univ_rank[:TOPK]),
                "ew_univ": list(range(len(syms)))}
        if i + H < T:
            real = C[i + H] / O[i + 1]
            sets["hindsight_univ"] = list(np.argsort(-real)[:TOPK])
        for k, group in sets.items():
            for j in group:
                st = simple_trade(mk, j, i)
                if st:
                    add(f"simple_{k}_ret_pct", 100.0 * st["ret"])
                    add(f"simple_{k}_betaadj_pct", 100.0 * st["beta_adj"])
                    if k in ("oracle_univ", "qt", "ew_set"):
                        add(f"simple_{k}_gross_pct", 100.0 * st["gross"])
        # QT contract
        cands = ln["candidates"]
        groups = {"qt": [s for s in ln["picks"] if s in cands], "ew_set": list(cands),
                  "oracle_set": sorted(cands, key=lambda s: -tr["z"][col[s]] * sgn)[:TOPK]}
        for k, group in groups.items():
            for s in group:
                j = col[s]
                for arm, tag in ((None, ""), ({"cost_mult": 0.0}, "_cost0")):
                    if tag and k != "qt":
                        continue
                    out = A.simulate(cands[s], O[:, j], Hh[:, j], L[:, j], C[:, j], i, arm,
                                     atr=None)
                    if out.get("status") == "NO_BARS":
                        continue
                    add(f"qtc_{k}_pct_per_order{tag}", out.get("pct", 0.0) if out.get("filled") else 0.0)
                    if out.get("filled") and not tag:
                        add(f"qtc_{k}_notional", out["notional"])
                        if not out.get("open_at_end"):
                            add(f"qtc_{k}_R", out["R"])
        qt_orders[i] = [(s, cands[s]) for s in groups["qt"]]
        oracle_orders[i] = [(s, cands[s]) for s in groups["oracle_set"]]
    book_qt = replay_book(mk, qt_orders, sessions)
    book_or = replay_book(mk, oracle_orders, sessions)
    out = {k: float(np.mean(v)) for k, v in acc.items()}
    out.update({"book_qt_month_pct": book_qt["month_pct"], "book_oracle_set_month_pct": book_or["month_pct"],
                "turnover_opened_per_session": book_qt["opened_per_session"],
                "turnover_notional_pct_per_session": book_qt["notional_pct_per_session"],
                "book_qt_closed": book_qt["closed"]})
    part = participation(mk, sessions)
    for k, v in part.items():
        out[f"part_{k}_pct"] = v
        if k != "always":
            out[f"part_{k}_minus_always_pct"] = v - part["always"]
    # selection (simple contract, same eligible set, equal notional) and its beta-adjusted twin
    for a, b, name in (("simple_qt_ret_pct", "simple_ew_set_ret_pct", "selection_simple_pct"),
                       ("simple_qt_betaadj_pct", "simple_ew_set_betaadj_pct", "selection_simple_betaadj_pct"),
                       ("qtc_qt_pct_per_order", "qtc_ew_set_pct_per_order", "selection_qtc_pct_per_order"),
                       ("simple_oracle_set_ret_pct", "simple_ew_set_ret_pct", "oracle_set_minus_ew_simple_pct")):
        if a in out and b in out:
            out[name] = out[a] - out[b]
    out["n_sessions_ranked"] = sum(1 for ln in res["lanes"] if len(ln["order"]) >= 3)
    out["mean_cohort"] = float(np.mean([len(ln["order"]) for ln in res["lanes"]])) if res["lanes"] else 0.0
    return {"cell": res["cell"], "seed": res["seed"], "m": out}


def classify(stat: dict) -> str:
    if not stat or stat.get("mean") is None:
        return "UNKNOWN"
    if stat["mean"] <= 0:
        return "ECONOMICALLY_IMPOSSIBLE"
    if stat.get("t95") and stat["t95"][0] > 0:
        return "POSSIBLE"
    return "MARGINAL"


def lb_pos(stat: dict | None) -> bool:
    return bool(stat and stat.get("t95") and stat["t95"][0] > 0)


def aggregate(per_run: list[dict]) -> dict:
    from research.synth_lab.sim_trade_attribution import cluster_stats
    out = {}
    for c in sorted({r["cell"] for r in per_run}):
        rs = [r for r in per_run if r["cell"] == c]
        keys = sorted({k for r in rs for k in r["m"]})
        st = {k: cluster_stats({r["seed"]: r["m"].get(k, float("nan")) for r in rs}) for k in keys}
        nbar = st.get("qtc_qt_notional", {}).get("mean")
        if nbar:
            # execution: QT contract vs simple contract on the same names at the cell's mean QT notional
            st["execution_qtc_minus_simple_pct_per_order"] = cluster_stats(
                {r["seed"]: r["m"].get("qtc_qt_pct_per_order", float("nan")) - nbar * r["m"].get("simple_qt_ret_pct", float("nan"))
                 for r in rs})
            st["execution_cost0_minus_actual_pct_per_order"] = cluster_stats(
                {r["seed"]: r["m"].get("qtc_qt_pct_per_order_cost0", float("nan")) - r["m"].get("qtc_qt_pct_per_order", float("nan"))
                 for r in rs})
        cell = CELLS[c]
        econ = classify(st.get("simple_oracle_univ_ret_pct"))
        econ_qtc = classify(st.get("qtc_oracle_set_pct_per_order"))
        signal = cell.signal_bp > 0
        alpha = lb_pos(st.get("ic_bs")) and lb_pos(st.get("selection_simple_pct"))
        any_hit = lb_pos(st.get("ic_bs")) or lb_pos(st.get("selection_simple_pct"))
        denom = st.get("oracle_set_minus_ew_simple_pct")
        cap = None
        if lb_pos(denom) and st.get("selection_simple_pct", {}).get("mean") is not None:
            cap = st["selection_simple_pct"]["mean"] / denom["mean"]
        tot = None
        o = st.get("simple_oracle_univ_ret_pct", {}).get("mean")
        q = st.get("simple_qt_ret_pct", {}).get("mean")
        if o and o > 0 and q is not None:
            tot = q / o
        out[c] = {"family": cell.family, "signal_bp": cell.signal_bp, "seeds": len(rs), "economic_class": econ,
                  "economic_class_qt_contract": econ_qtc,
                  "selection_verdict": ("SELECTION_ALPHA" if alpha else "NO_SELECTION_ALPHA") if signal else
                  ("FALSE_POSITIVE" if any_hit else "CORRECTLY_NULL"),
                  "selection_capture": cap, "total_capture": tot, "stats": st}
    qual = [c for c, v in out.items() if v["family"] in ("S2", "S3", "S4", "S5") and v["signal_bp"] >= 60
            and v["economic_class"] == "POSSIBLE"]
    hits = [c for c in qual if out[c]["selection_verdict"] == "SELECTION_ALPHA"]
    fp = [c for c, v in out.items() if v["family"] in ("S1", "S7") and v["selection_verdict"] == "FALSE_POSITIVE"]
    if qual and len(hits) == len(qual) and not fp:
        verdict = "GENUINE_SELECTION_ALPHA"
    elif hits:
        verdict = "PARTIAL"
    else:
        verdict = "NONE"
    return {"cells": out, "qualifying_cells": qual, "alpha_cells": hits, "false_positive_cells": fp, "verdict": verdict}


def analyse(run_dir: Path) -> dict:
    per_run = [analyse_run(json.loads(p.read_text())) for p in sorted(run_dir.glob("*.json"))]
    rep = {"prereg": PREREG, "evidence_class": EVIDENCE, "runs": len(per_run), **aggregate(per_run), "per_run": per_run}
    return rep


def _seeds(text: str) -> list[int]:
    from research.synth_lab.sim_trade_attribution import _seeds as s
    return s(text)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seeds", required=True)
    r.add_argument("--cells", default="")
    r.add_argument("--out", required=True)
    an = sub.add_parser("analyse")
    an.add_argument("--runs", required=True)
    an.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ.setdefault("QT_RUNTIME_ROOT", tempfile.mkdtemp(prefix="qt_selfact_rt_"))
    from data import egress_guard
    egress_guard.install()
    if a.cmd == "run":
        names = [c for c in a.cells.split(",") if c] or list(CELLS)
        paths = run_jobs(names, _seeds(a.seeds), Path(a.out))
        print(json.dumps({"runs": len(paths)}))
        return 0
    from core.atomic_io import atomic_write_text
    rep = analyse(Path(a.runs))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(Path(a.out), json.dumps(rep, default=str))
    print(json.dumps({"runs": rep["runs"], "verdict": rep["verdict"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
