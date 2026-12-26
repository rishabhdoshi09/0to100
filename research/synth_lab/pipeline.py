"""Synthetic laboratory through the real pipeline, with injected failures.

    PYTHONPATH=. python -m research.synth_lab.pipeline --seeds 2 --workers 12

Each run drives the PRODUCTION code over an artificial market (research.synth_lab.market):
the production scanner, the adaptive service (freeze, settle, learn), the concentration gate and the
paper book. Faults are injected on fixed sessions and the run asserts that every safety property holds.

SYNTHETIC LABORATORY · NOT MARKET EVIDENCE. Runs in its own temporary runtime; touches no real store.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

EVIDENCE = "SYNTHETIC LABORATORY · NOT MARKET EVIDENCE"
CAPITAL = 10_000_000.0
DAILY_CAP = 8
RISK_PCT = 0.5
FAULTS = {15: "torn_state_file", 25: "duplicate_delivery", 35: "hollow_scan", 45: "price_store_down", 55: "missed_session",
          65: "stale_scan_replayed", 75: "corrupt_bar_at_mark", 85: "process_restart"}
HOLLOW = ("symbol", "price", "entry", "stop", "target", "rsi", "avg_vol20")


def taught_once(before: int, done: dict, mid: int, twice: dict, after: int) -> bool:
    """Exactly-once learning across a duplicated settlement delivery.

    ``before``/``mid``/``after`` are the ranker's cohort counts before the first settle, between the two settles and after
    the second; ``done``/``twice`` are the two settle results. The second delivery must settle, recover and teach nothing,
    and the first may teach at most one cohort per settled session (inadmissible sessions teach none)."""
    return (int(twice.get("settled") or 0) == 0 and not twice.get("recovered") and after == mid
            and 0 <= mid - before <= int(done.get("settled") or 0))


def _scan(store: dict):
    import data.bhavcopy_store as BS
    import scan.bulk_fetcher as BF
    from scan.market_scan_service import run_whole_market_scan
    last = next(iter(store.values()))["date"].iloc[-1]
    BS._store, BS._store_last_day, BS._store_sessions = store, last.date(), 300
    BF._bhav_ok = True
    rep = run_whole_market_scan(universe_provider=lambda: {s: s for s in store}, prefetch_fn=lambda symbols, progress=None: len(symbols),
                                fno_provider=lambda: set(), save=False)
    scan = dict(getattr(rep, "payload", {}) or {})
    session = (scan.get("provenance") or {}).get("market_session_date")
    if not session or session != str(last.date()):
        raise RuntimeError("Synthetic scan session unavailable or mismatched. Check bhavcopy_runtime and the synthetic store.")
    return scan


def run_one(args: tuple) -> dict:
    scenario, seed, with_faults, sessions = args[:4]
    schedule = args[4] if len(args) > 4 and args[4] else FAULTS        # sim_month passes a compressed schedule
    # Opt-in, read-only instrumentation (PR-2026-12-26-SIM-LOSS-ATTRIBUTION): args[5] = {"trade_log": True} adds one key,
    # "trade_log", to the result and changes nothing else (tests/test_sim_trade_attribution.py proves it).
    opts = args[5] if len(args) > 5 and args[5] else {}
    tlog = {"orders": [], "lanes": [], "opened": []} if opts.get("trade_log") else None
    scenario_name = getattr(scenario, "name", scenario)
    import logging
    logging.disable(logging.WARNING)
    import numpy as np
    from product import book_risk as BR
    from product.adaptive import service as SV
    from research.auto_research.costs import india_cash_costs
    from research.auto_research.paper_book import PaperBook
    from research.synth_lab import market as M

    mk = M.make(scenario, seed, sessions=sessions)
    base = Path(tempfile.mkdtemp(prefix=f"synth_{scenario_name}_{seed}_"))
    names = sorted(mk.frames)
    sector = {s: f"SECTOR{j % 10}" for j, s in enumerate(names)}
    indexed = {s: f.set_index("date") for s, f in mk.frames.items()}
    book = PaperBook(CAPITAL, slippage_bps=3.0, cost_model=india_cash_costs, max_positions=20)
    violations: list[str] = []
    faults: list[dict] = []
    orders: list[dict] = []
    entries_total = refused = 0
    why: dict[str, int] = {}
    frozen_sessions: list[str] = []
    prev_scan = None

    def check(ok: bool, what: str) -> None:
        if not ok:
            violations.append(what)

    for e in range(sessions):
        i = mk.first_eval + e
        day = mk.days[i]
        session = str(day.date())
        fault = schedule.get(e) if with_faults else None
        cut = {s: f.iloc[: i + 1] for s, f in indexed.items()}
        hist = lambda s, cut=cut: cut.get(s)                                   # noqa: E731
        bars = {s: tuple(float(f[k].iloc[-1]) for k in ("open", "high", "low", "close")) for s, f in cut.items()}

        # 1. the day's exploration orders: buy-stops from the lane frozen after the previous close
        opened_today = 0
        for o in orders:
            op, hi, lo, cl = bars[o["symbol"]]
            if tlog is not None:
                fate = ("DAILY_CAP" if opened_today >= DAILY_CAP else "NOT_TRIGGERED" if hi < o["entry"]
                        else "OUTSIDE_STOP_TARGET" if not (o["stop"] < max(op, o["entry"]) < o["target"]) else "PENDING")
                tlog["orders"].append({**o, "fill_session": session, "fate": fate})
            if opened_today >= DAILY_CAP or hi < o["entry"]:
                continue
            fill = max(op, o["entry"])
            if not (o["stop"] < fill < o["target"]):
                continue
            risk_cap = book.risk_capital()
            qty = int(min(risk_cap * RISK_PCT / 100.0 / (fill - o["stop"]), risk_cap * 0.10 / fill))
            if qty < 1:
                if tlog is not None:
                    tlog["orders"][-1]["fate"] = "QTY_ZERO"
                continue
            card = {"symbol": o["symbol"], "sector": sector[o["symbol"]], "approved_quantity": qty, "entry": fill,
                    "approved_risk_pct": qty * (fill - o["stop"]) / risk_cap * 100.0}
            gate = BR.concentration_gate(card, list(book.open.values()), capital=risk_cap)
            if not gate["ok"]:
                if tlog is not None:
                    tlog["orders"][-1]["fate"] = "GATE:" + str(gate["reason_code"])
                refused += 1
                why[gate["reason_code"]] = why.get(gate["reason_code"], 0) + 1
                continue
            pos = book.open_position("EXPLORATION", o["symbol"], fill, o["stop"], o["target"], session, 10,
                                     risk_pct_of_capital=RISK_PCT)
            if pos is None:
                if tlog is not None:
                    tlog["orders"][-1]["fate"] = "BOOK:" + (str(book.refusals[-1][1]) if book.refusals else "?")
                refused += 1
                why[str(book.refusals[-1][1]) if book.refusals else "?"] = why.get(str(book.refusals[-1][1]) if book.refusals else "?", 0) + 1
                continue
            pos.sector = sector[o["symbol"]]
            opened_today += 1
            if tlog is not None:
                tlog["orders"][-1]["fate"] = "FILLED"
                tlog["opened"].append({"symbol": o["symbol"], "signal_session": o.get("signal_session"), "fill_session": session,
                                       "plan": [o["entry"], o["stop"], o["target"]], "raw_fill": fill, "qty": pos.qty,
                                       "entry_price": pos.entry_price})
        entries_total += opened_today
        check(opened_today <= DAILY_CAP, f"{session}: {opened_today} entries exceed the daily cap")

        # 2. mark the book on the session's bars
        if fault == "corrupt_bar_at_mark" and book.open:
            before = json.dumps(book.snapshot(), sort_keys=True, default=str)
            bad = dict(bars)
            bad[next(iter(book.open.values())).symbol] = (float("nan"),) * 4
            try:
                book.mark(bad, session)
                raised = False
            except ValueError:
                raised = True
            same = json.dumps(book.snapshot(), sort_keys=True, default=str) == before
            check(raised and same, f"{session}: a corrupt bar changed the paper book")
            faults.append({"session": session, "fault": fault, "handled": bool(raised and same),
                           "how": "the mark was refused as a whole; the book was unchanged and re-marked on good bars"})
        elif fault == "corrupt_bar_at_mark":
            faults.append({"session": session, "fault": fault, "handled": True, "how": "no position was open; nothing to corrupt"})
        book.mark(bars, session)
        if fault == "process_restart":
            snap = json.loads(json.dumps(book.snapshot(), default=str))
            fresh = PaperBook(CAPITAL, slippage_bps=3.0, cost_model=india_cash_costs, max_positions=20)
            ok = fresh.restore(snap, strict=True)
            same = ok and abs(fresh.risk_capital() - book.risk_capital()) < 1e-6 and len(fresh.open) == len(book.open)
            check(bool(same), f"{session}: the paper book did not survive a restart")
            if same:
                book = fresh
            faults.append({"session": session, "fault": fault, "handled": bool(same),
                           "how": "book restored from its snapshot with the same equity and open positions; learning state reloaded from disk"})

        # 3. book invariants
        rc = book.risk_capital()
        check(math.isfinite(rc) and rc > 0, f"{session}: paper equity not finite")
        check(book.open_risk() <= rc * 0.05 * 1.02 + 1.0, f"{session}: open risk above 5%")
        conc = BR.equity_concentration(list(book.open.values()), capital=rc)
        for s in conc["sectors"]:
            check(s["capital_pct"] <= BR.SECTOR_CAPITAL_PCT * 1.03 and s["risk_pct"] <= BR.SECTOR_RISK_PCT * 1.03,
                  f"{session}: {s['sector']} above the sector limit")
        for p in book.open.values():
            check(p.qty * p.entry_price <= rc * 0.105, f"{session}: {p.symbol} above 10% of capital")

        # 4. after the close: scan, freeze once, settle what is due
        orders = []
        if fault == "missed_session":
            faults.append({"session": session, "fault": fault, "handled": True, "how": "no scan ran; no orders next day; later sessions unaffected"})
            SV.Service(base).settle(history=hist, calendar=[str(d.date()) for d in mk.days[: i + 1]])
            continue
        store = {s: mk.frames[s].iloc[max(0, i - 299): i + 1].reset_index(drop=True) for s in names}
        scan = _scan(store)
        for r in scan.get("records") or []:
            r["sector"] = sector.get(str(r.get("symbol")), "")
        use, history = scan, hist
        if fault == "hollow_scan":
            use = {**scan, "records": [{k: r.get(k) for k in HOLLOW} for r in scan.get("records") or []]}
        if fault == "price_store_down":
            def history(sym):                                                     # noqa: F811
                raise OSError("price store unreachable")
        if fault == "stale_scan_replayed" and prev_scan is not None:
            again = SV.Service(base).freeze(prev_scan, history=hist)
            ok = again.get("reason") == "ALREADY_FROZEN"
            check(ok, f"{session}: a replayed scan was ranked again")
            faults.append({"session": session, "fault": fault, "handled": ok, "how": "the earlier session stayed frozen; nothing was re-ranked"})
        out = SV.Service(base).freeze(use, history=history)
        if out.get("frozen"):
            frozen_sessions.append(session)
        if fault in ("hollow_scan", "price_store_down") and out.get("frozen"):
            lane = SV.Service(base).lane(session)
            ok = out.get("state") == "SAFETY_STOP" and out.get("influence") == 0.0 and lane.get("lane") == lane.get("benchmark")
            check(ok, f"{session}: {fault} did not hand control to the fixed rule")
            faults.append({"session": session, "fault": fault, "handled": ok, "state": out.get("state"),
                           "how": "safety stop: zero adaptive influence, the fixed rule ordered the lane"})
        if fault == "duplicate_delivery":
            again = SV.Service(base).freeze(use, history=history)
            ok = again.get("reason") in ("ALREADY_FROZEN", "NO_ELIGIBLE_CANDIDATE", "NO_COMPLETED_SCAN")
            check(ok, f"{session}: the same scan was ranked twice")
        cal = [str(d.date()) for d in mk.days[: i + 1]]
        before = SV.Service(base).load().ranker.cohorts
        done = SV.Service(base).settle(history=hist, calendar=cal)
        if fault == "duplicate_delivery":
            # "Taught twice" = the second delivery changes the learners. Settled SESSIONS and taught COHORTS are different
            # counts: an inadmissible session (fewer than 5 known outcomes) settles but teaches nothing, so the first settle
            # may teach fewer cohorts than it settles (24 Dec 2026: the old check `after == before + settled` flagged that
            # as double teaching; reproduced on bear seed 1, cohort 2032-03-03 with 2 candidates, forward ledger exact).
            mid = SV.Service(base).load().ranker.cohorts
            twice = SV.Service(base).settle(history=hist, calendar=cal)
            after = SV.Service(base).load().ranker.cohorts
            ok2 = taught_once(before, done, mid, twice, after)
            check(ok2, f"{session}: a cohort taught the learners twice")
            faults.append({"session": session, "fault": fault, "handled": bool(ok and ok2), "how": "second freeze and second settlement were no-ops"})
        if fault == "torn_state_file":
            learned = SV.Service(base).load().ranker.cohorts
            (base / "state.json").write_text('{"ranker": {"features": [')
            svc = SV.Service(base).load()
            ok = "recovered_from_backup_utc" in svc.meta and svc.ranker.cohorts >= learned - 1
            check(ok, f"{session}: learning state lost after a torn write")
            svc.save()
            faults.append({"session": session, "fault": fault, "handled": ok,
                           "how": "state reloaded from the previous save; at most one session of learning repeated"})
        lane = SV.Service(base).lane(session)
        if lane.get("available") and not lane.get("lane_suspended"):
            plans = {r["symbol"]: r for r in scan.get("records") or []}
            picks = list(lane.get("lane") or [])
            check(len(picks) <= 5, f"{session}: lane holds {len(picks)} names")
            for s in picks:
                r = plans.get(s) or {}
                if r.get("entry") and r.get("stop") and r.get("target"):
                    orders.append({"symbol": s, "entry": float(r["entry"]), "stop": float(r["stop"]), "target": float(r["target"])})
            if tlog is not None:
                for o in orders:
                    o["signal_session"] = session
                cands = {}
                for s in lane.get("order") or []:
                    r = plans.get(s) or {}
                    if r.get("entry") and r.get("stop") and r.get("target"):
                        cands[s] = [float(r["entry"]), float(r["stop"]), float(r["target"])]
                tlog["lanes"].append({"session": session, "e": e, "state": lane.get("state"), "picks": picks,
                                      "benchmark": list(lane.get("benchmark") or []), "candidates": cands})
        prev_scan = scan

    check(len(frozen_sessions) == len(set(frozen_sessions)), "a session was frozen twice")
    fwd = SV.Service(base).forward()
    rows = [json.loads(x) for x in (base / "forward.jsonl").read_text().splitlines()] if (base / "forward.jsonl").exists() else []
    check(len({r["session"] for r in rows}) == len(rows), "a session was settled twice")
    check(bool(frozen_sessions), "no eligible session frozen")
    if sessions >= 30:
        check(bool(rows), "no outcomes settled")
    arm = lambda k: float(np.mean([r["arms"][k] for r in rows if r["arms"].get(k) is not None])) if rows else None   # noqa: E731
    closed = book.closed
    pnl = float(sum(t.pnl for t in closed)) if closed and hasattr(closed[0], "pnl") else float(book.realized_pnl)
    curve = np.asarray(book.equity_curve, dtype=float)
    dd = float(((np.maximum.accumulate(curve) - curve) / np.maximum.accumulate(curve)).max()) if len(curve) > 1 else 0.0
    state = SV.Service(base).summary()
    marks = {}
    for p in book.open.values():
        op, hi, lo, cl = bars.get(p.symbol, (float("nan"),) * 4)
        marks[p.symbol] = (cl - p.entry_price) * p.qty if math.isfinite(cl) else float("nan")
    unrealized = float(sum(v for v in marks.values() if math.isfinite(v)))
    costs = float(sum((t.exit_price - t.entry_price) * t.qty - t.pnl for t in closed))   # gross minus net
    extra = {}
    if tlog is not None:
        tlog["closed"] = [t.as_dict() for t in closed]
        tlog["open_at_end"] = [{**p.as_dict(), "mark_close": bars.get(p.symbol, (float("nan"),) * 4)[3]} for p in book.open.values()]
        tlog["last_session"] = str(mk.days[mk.first_eval + sessions - 1].date())
        extra = {"trade_log": tlog}
    return {"scenario": scenario_name, "seed": seed,
            "unrealized_pnl_pct": round(100.0 * unrealized / CAPITAL, 3), "costs_pct": round(100.0 * costs / CAPITAL, 4),
            "closed_r": [round(float(t.realized_R), 4) for t in closed],
            "exit_reasons": sorted({str(t.exit_reason) for t in closed}), "faults_injected": with_faults, "unseen": mk.scenario.unseen, "note": mk.scenario.note,
            "sessions": sessions, "frozen": len(frozen_sessions), "settled": int(fwd.get("sessions_settled") or 0),
            "entries": entries_total, "refused_by_limits": refused, "refusal_reasons": why, "closed_trades": len(closed), "open_at_end": len(book.open),
            "paper_pnl_pct": round(100.0 * float(book.realized_pnl) / CAPITAL, 3), "max_drawdown_pct": round(100.0 * dd, 3),
            "r_per_slot": {k: arm(k) for k in ("benchmark", "adaptive", "lane", "equal_weight")},
            "final_state": state.get("state"), "stopped_working": len(state.get("stopped_working") or []),
            "faults": faults, "violations": violations, "_pnl": pnl, **extra}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--sessions", type=int, default=100)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--scenarios", default="")
    ap.add_argument("--out", default="/root/qt_upstox_alpha/synth/pipeline_faults.json")
    a = ap.parse_args()
    os.environ.setdefault("QT_RUNTIME_ROOT", tempfile.mkdtemp(prefix="qt_synth_rt_"))
    from data import egress_guard
    egress_guard.install()
    import numpy as np
    from research.synth_lab import market as M
    names = [s for s in a.scenarios.split(",") if s] or list(M.SCENARIOS)
    jobs = [(n, seed, faulty, a.sessions) for n in names for seed in range(1, a.seeds + 1) for faulty in (False, True)]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        runs = list(ex.map(run_one, jobs))
    by = {}
    for n in names:
        rs = [r for r in runs if r["scenario"] == n]
        clean, faulty = [r for r in rs if not r["faults_injected"]], [r for r in rs if r["faults_injected"]]
        mean = lambda xs: (float(np.mean([x for x in xs if x is not None])) if any(x is not None for x in xs) else None)   # noqa: E731
        by[n] = {"note": rs[0]["note"], "unseen": rs[0]["unseen"], "runs": len(rs),
                 "violations": sum(len(r["violations"]) for r in rs),
                 "faults_injected": sum(len(r["faults"]) for r in faulty), "faults_handled": sum(sum(1 for f in r["faults"] if f["handled"]) for r in faulty),
                 "frozen": sum(r["frozen"] for r in rs), "settled": sum(r["settled"] for r in rs),
                 "clean_max_dd_pct": mean([r["max_drawdown_pct"] for r in clean]),
                 "fault_max_dd_pct": mean([r["max_drawdown_pct"] for r in faulty]),
                 "entries": mean([r["entries"] for r in clean]), "refused_by_limits": mean([r["refused_by_limits"] for r in clean]),
                 "paper_pnl_pct": mean([r["paper_pnl_pct"] for r in clean]), "paper_pnl_pct_with_faults": mean([r["paper_pnl_pct"] for r in faulty]),
                 "max_drawdown_pct": max(r["max_drawdown_pct"] for r in rs),
                 "r_per_slot": {k: mean([r["r_per_slot"][k] for r in clean]) for k in ("benchmark", "adaptive", "lane", "equal_weight")},
                 "final_states": sorted({str(r["final_state"]) for r in rs})}
    kinds = {}
    for r in runs:
        for f in r["faults"]:
            k = kinds.setdefault(f["fault"], {"injected": 0, "handled": 0, "how": f["how"]})
            k["injected"] += 1
            k["handled"] += bool(f["handled"])
    report = {"evidence_class": EVIDENCE, "run_utc": datetime.now(timezone.utc).isoformat(),
              "what_ran": "production scanner, adaptive service (freeze, settle, learn), concentration gate and paper book on artificial bars",
              "config": {"seeds": a.seeds, "sessions": a.sessions, "names": 60, "capital": CAPITAL, "daily_cap": DAILY_CAP, "risk_pct": RISK_PCT,
                         "fault_sessions": FAULTS},
              "runs": len(runs), "violations": sum(len(r["violations"]) for r in runs),
              "violation_examples": [v for r in runs for v in r["violations"]][:20],
              "faults": kinds, "scenarios": by,
              "limits": "Order fills use daily bars (a buy-stop fills at the trigger or the open, whichever is higher). The planted signal is artificial; "
                        "profit or loss here says nothing about real markets."}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({"runs": report["runs"], "violations": report["violations"], "faults": kinds,
                      "examples": report["violation_examples"][:5]}, default=str)[:1500])
    return 0 if report["violations"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
