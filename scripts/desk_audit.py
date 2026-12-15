"""Read-only desk audit: why no equity paper trades, the best equity candidates,
one F&O trade in full, and separate equity / F&O scorecards.

Run it ON THE HOST, against the running desk's runtime root::

    python scripts/desk_audit.py --session 2026-12-15 --fo-symbol DELHIVERY26DEC460CE
    python scripts/desk_audit.py --logs-dir /path/to/runtime/logs --json out.json

Rules:

* Read-only. SQLite is opened ``mode=ro`` and is never created; no file under
  the logs directory is written. Output goes to stdout, or to ``--json`` /
  ``--md`` paths, which are refused inside the logs directory.
* Nothing is computed that the desk did not record. A missing or unreadable
  source is reported as ``UNAVAILABLE`` with the reason, never filled in. A
  candidate with no decision recorded this session says so. Derived numbers
  (planned risk, slippage past the stop) name their formula.
* Validated recommendations (an auto-enter tier with no evidence gate) and
  experimental candidates (evidence-gated or watch tier) are listed apart.
* It touches no broker, no network and no live order path.

Sources (relative to the logs directory), as written by the deployed build:
``autonomy/jobs.db`` (PAPER_CYCLE / market_scan job ledger),
``product/decision_simulation_gate.json``, ``product/latest_recommendations.json``,
``product/latest_momentum_scan.json``, ``product/counterfactuals.jsonl`` (every
frozen candidate decision), ``product/paper_exploration.json``,
``intelligence/intel_book.json`` (modern equity paper book), ``trades.db``
(legacy equity book), ``product/fo_paper.sqlite3`` (F&O paper book) and
``product/fo_entry_suspension.json``.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

SCHEMA = "quantterm.desk-audit/1"
UNAVAILABLE = "UNAVAILABLE"
IST = timezone(timedelta(hours=5, minutes=30))
TIER_RANK = {"high_conviction": 0, "good_setup": 1, "watch": 2, "avoid": 3}
AUTO_ENTER_TIERS = {"high_conviction", "good_setup"}
HOUSE_MAX_POSITIONS = 5
ACCOUNT_RISK_CEILING = 0.05
ENTRY_PASS_PREFIXES = ("snapshot_paper:", "snapshot_slot_paper:")
MANAGE_PREFIX = "snapshot_manage:"
_REASONS = re.compile(r"reasons ([^·]+)")
_LEGACY_OPEN = ("PAPER_OPEN", "PLACED", "PLACED_NO_GTT", "PENDING_GTT")


# ── read-only inputs ────────────────────────────────────────────────────────

def _unavailable(reason: str, **extra: Any) -> dict[str, Any]:
    return {"status": UNAVAILABLE, "reason": reason, **extra}


def _read_json(path: Path) -> tuple[Any, str]:
    if not path.exists():
        return None, f"{path.name} not found"
    try:
        return json.loads(path.read_text(encoding="utf-8")), ""
    except Exception as exc:
        return None, f"{path.name} could not be read ({type(exc).__name__})"


def _ro_query(path: Path, sql: str, params: Iterable[Any] = ()) -> tuple[list[dict], str]:
    if not path.exists():
        return [], f"{path.name} not found"
    try:
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            conn.row_factory = sqlite3.Row
            return [dict(r) for r in conn.execute(sql, tuple(params)).fetchall()], ""
        finally:
            conn.close()
    except Exception as exc:
        return [], f"{path.name} could not be read ({type(exc).__name__}: {str(exc)[:80]})"


def _f(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and out not in (float("inf"), float("-inf")) else None


def _ist_date(epoch: Any) -> str:
    v = _f(epoch)
    return datetime.fromtimestamp(v, IST).date().isoformat() if v is not None else ""


def account_settings(capital: float | None = None) -> dict[str, Any]:
    """Capital and the slot limit the shared account gate uses."""
    out: dict[str, Any] = {"capital": capital, "capital_source": "--capital" if capital else "",
                           "max_positions": HOUSE_MAX_POSITIONS}
    try:
        from config import settings
        if capital is None:
            out["capital"] = float(settings.trading_capital)
            out["capital_source"] = "config.settings.trading_capital"
        out["max_positions"] = max(0, min(HOUSE_MAX_POSITIONS, int(settings.max_open_positions)))
    except Exception as exc:
        if capital is None:
            out["capital_source"] = f"{UNAVAILABLE}: config unreadable ({type(exc).__name__})"
    return out


# ── 1. equity entry pipeline ────────────────────────────────────────────────

def _job_kind(key: str) -> str:
    if key.startswith(ENTRY_PASS_PREFIXES):
        return "ENTRY_PASS"
    if key.startswith(MANAGE_PREFIX):
        return "MANAGEMENT_ONLY"
    return "OTHER"


def paper_cycle_jobs(logs: Path, session: str) -> dict[str, Any]:
    rows, err = _ro_query(
        logs / "autonomy" / "jobs.db",
        "SELECT job_type, status, idempotency_key, result_summary, error_code, error_message, "
        "scheduled_for, started_at, finished_at FROM jobs WHERE job_type IN ('paper_cycle','market_scan') "
        "ORDER BY scheduled_for")
    if err:
        return _unavailable(err)
    rows = [r for r in rows if _ist_date(r.get("scheduled_for")) == session]
    paper = [r for r in rows if r["job_type"] == "paper_cycle"]
    scans = [r for r in rows if r["job_type"] == "market_scan"]
    by_kind: dict[str, Counter] = defaultdict(Counter)
    reasons: Counter = Counter()
    errors: Counter = Counter()
    for r in paper:
        by_kind[_job_kind(str(r.get("idempotency_key") or ""))][str(r.get("status") or "")] += 1
        if r.get("error_code"):
            errors[str(r["error_code"])] += 1
        m = _REASONS.search(str(r.get("result_summary") or ""))
        if m:
            for part in m.group(1).split(","):
                code, _, n = part.strip().partition("=")
                if code and n.strip().isdigit():
                    reasons[code] += int(n)
    def _dur(r: dict) -> float | None:
        a, b = _f(r.get("started_at")), _f(r.get("finished_at"))
        return round(b - a, 1) if a is not None and b is not None and b >= a else None

    durations = [d for d in (_dur(r) for r in paper) if d is not None]
    return {
        "status": "OK",
        "paper_cycle_jobs": len(paper),
        "paper_cycle_seconds": ({"max": max(durations), "median": sorted(durations)[len(durations) // 2],
                                 "over_900s": sum(1 for d in durations if d > 900)}
                                if durations else _unavailable("no started/finished times recorded")),
        "by_kind": {k: dict(v) for k, v in sorted(by_kind.items())},
        "entry_passes": sum(by_kind["ENTRY_PASS"].values()),
        "management_only_passes": sum(by_kind["MANAGEMENT_ONLY"].values()),
        "error_codes": dict(errors.most_common()),
        "reason_counts_from_summaries": dict(reasons.most_common()),
        "last_summaries": [
            {"key_kind": _job_kind(str(r.get("idempotency_key") or "")), "status": r.get("status"),
             "summary": str(r.get("result_summary") or "")[:400], "seconds": _dur(r),
             "error": str(r.get("error_code") or "")} for r in paper[-6:]],
        "market_scans": dict(Counter(str(r.get("status") or "") for r in scans)),
    }


def _cards(reco: dict) -> list[dict]:
    best: dict[str, dict] = {}
    for cat in reco.get("categories") or []:
        for card in (cat or {}).get("cards") or []:
            if not isinstance(card, dict) or not card.get("symbol"):
                continue
            sym = str(card["symbol"]).upper()
            key = (TIER_RANK.get(str(card.get("reco_tier") or "watch"), 9), -(_f(card.get("score")) or 0.0))
            if sym not in best or key < best[sym]["_key"]:
                best[sym] = {**card, "symbol": sym, "_key": key,
                             "_category": str((cat or {}).get("id") or (cat or {}).get("label") or "")}
    return sorted(best.values(), key=lambda c: (c["_key"], c["symbol"]))


def session_decisions(logs: Path, session: str) -> tuple[dict[str, dict], Counter, str]:
    path = logs / "product" / "counterfactuals.jsonl"
    if not path.exists():
        return {}, Counter(), "counterfactuals.jsonl not found"
    latest: dict[str, dict] = {}
    counts: Counter = Counter()
    bad = 0
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except Exception:
                    bad += 1
                    continue
                if not isinstance(row, dict) or str(row.get("as_of") or "") != session:
                    continue
                sym = str(row.get("symbol") or "").upper()
                counts[str(row.get("reason_code") or "UNKNOWN")] += 1
                if sym and str(row.get("recorded_at") or "") >= str(latest.get(sym, {}).get("recorded_at") or ""):
                    latest[sym] = row
    except Exception as exc:
        return {}, Counter(), f"counterfactuals.jsonl could not be read ({type(exc).__name__})"
    return latest, counts, (f"{bad} unreadable line(s) skipped" if bad else "")


def _decision_view(row: dict | None) -> dict[str, Any]:
    if not row:
        return {"decision": "NO_DECISION_RECORDED_THIS_SESSION"}
    ev = row.get("evidence") if isinstance(row.get("evidence"), dict) else {}
    return {"decision": row.get("decision"), "reason_code": row.get("reason_code"),
            "detail": ev.get("detail") or "", "group": row.get("group") or ev.get("group") or "",
            "selection_score": ev.get("selection_score"), "recorded_at": row.get("recorded_at")}


def candidate_row(card: dict, decision: dict | None) -> dict[str, Any]:
    tier = str(card.get("reco_tier") or "watch")
    validated = tier in AUTO_ENTER_TIERS and not bool(card.get("edge_gated"))
    return {
        "symbol": card["symbol"], "lane": "VALIDATED" if validated else "EXPERIMENTAL",
        "reco_tier": tier, "published_score": _f(card.get("score")),
        "entry_state": card.get("entry_state"), "chase_risk": bool(card.get("chase_risk")),
        "edge_gated": bool(card.get("edge_gated")), "edge_r": card.get("edge_r"),
        "edge_lower_r": card.get("edge_lower_r"), "edge_source": card.get("edge_source") or "",
        "setup": card.get("setup_label") or card.get("primary_thesis") or "",
        "sector": card.get("sector") or "", "category": card.get("_category") or "",
        "entry": _f(card.get("entry") or card.get("entry_price")),
        "stop": _f(card.get("stop") or card.get("stop_price")),
        "target": _f(card.get("target") or card.get("target_price")),
        "recorded": _decision_view(decision),
    }


def _book_open_rows(logs: Path) -> tuple[list[dict], list[str]]:
    rows, notes = [], []
    book, err = _read_json(logs / "intelligence" / "intel_book.json")
    if err:
        notes.append(f"modern equity book: {err}")
    else:
        for p in (book or {}).get("open") or []:
            rows.append({"book": "EQUITY_MODERN", "symbol": str(p.get("symbol") or "").upper(),
                         "qty": int(p.get("qty") or 0), "entry": _f(p.get("entry_price")) or 0.0,
                         "stop": _f(p.get("stop_price")) or 0.0, "opened": p.get("entry_date")})
    legacy, err = _ro_query(logs / "trades.db",
                            f"SELECT * FROM trades WHERE status IN ({','.join('?' * len(_LEGACY_OPEN))})",
                            _LEGACY_OPEN)
    if err:
        notes.append(f"legacy equity book: {err}")
    for t in legacy:
        if "US_AUTOPILOT" in str(t.get("note") or ""):
            continue
        rows.append({"book": "EQUITY_LEGACY", "symbol": str(t.get("symbol") or "").upper(),
                     "qty": int(t.get("qty") or 0), "entry": _f(t.get("entry_price")) or 0.0,
                     "stop": _f(t.get("stop_price")) or 0.0, "opened": t.get("created_at") or t.get("ts")})
    fo, err = _ro_query(logs / "product" / "fo_paper.sqlite3",
                        "SELECT payload_json FROM fo_open_positions")
    if err:
        notes.append(f"F&O book: {err}")
    for r in fo:
        try:
            p = json.loads(r["payload_json"])
        except Exception:
            notes.append("F&O book: an open position payload is unreadable")
            continue
        rows.append({"book": "FNO", "symbol": str(p.get("underlying") or "").upper(),
                     "option_symbol": p.get("option_symbol"), "qty": int(p.get("quantity") or 0),
                     "entry": _f(p.get("entry_price")) or 0.0, "stop": _f(p.get("stop_price")) or 0.0,
                     "premium_loss_exposure": _f(p.get("premium_loss_exposure")) or 0.0,
                     "opened": p.get("opened_at")})
    return rows, notes


def _row_risk(row: dict) -> float:
    # Same rule as risk.portfolio_risk._row_risk: F&O counts its full premium.
    if row["book"] == "FNO":
        return max(row["qty"] * row["entry"], row.get("premium_loss_exposure") or 0.0)
    return row["qty"] * max(0.0, row["entry"] - row["stop"])


def account_capacity(logs: Path, settings: dict) -> dict[str, Any]:
    rows, notes = _book_open_rows(logs)
    cap = settings.get("capital")
    risk = {b: round(sum(_row_risk(r) for r in rows if r["book"] == b), 2)
            for b in ("EQUITY_MODERN", "EQUITY_LEGACY", "FNO")}
    total = sum(risk.values())
    out: dict[str, Any] = {
        "open_positions": [{k: v for k, v in r.items()} for r in rows],
        "slots_used": {b: sum(1 for r in rows if r["book"] == b) for b in risk},
        "slots_limit": settings.get("max_positions"),
        "slots_free_for_equity": max(0, int(settings.get("max_positions") or 0) - len(rows)),
        "open_risk_rupees": risk, "notes": notes,
        "rule": "account_exposure_gate: every open position of every book (F&O included) uses one of the "
                "account slots; F&O open risk counts its full premium against the 5% ceiling",
    }
    if cap:
        out["risk_ceiling_rupees"] = round(ACCOUNT_RISK_CEILING * cap, 2)
        out["risk_free_rupees"] = round(ACCOUNT_RISK_CEILING * cap - total, 2)
        out["fno_share_of_ceiling_pct"] = round(100.0 * risk["FNO"] / (ACCOUNT_RISK_CEILING * cap), 1)
    else:
        out["risk_ceiling_rupees"] = _unavailable("capital unknown")
    return out


def equity_pipeline(logs: Path, session: str, settings: dict, top: int = 10) -> dict[str, Any]:
    jobs = paper_cycle_jobs(logs, session)
    gate, gate_err = _read_json(logs / "product" / "decision_simulation_gate.json")
    reco, reco_err = _read_json(logs / "product" / "latest_recommendations.json")
    scan, scan_err = _read_json(logs / "product" / "latest_momentum_scan.json")
    quota, quota_err = _read_json(logs / "product" / "paper_exploration.json")
    book, book_err = _read_json(logs / "intelligence" / "intel_book.json")
    decisions, reason_counts, dec_note = session_decisions(logs, session)
    capacity = account_capacity(logs, settings)

    cards = _cards(reco) if isinstance(reco, dict) else []
    rows = [candidate_row(c, decisions.get(c["symbol"])) for c in cards]
    validated = [r for r in rows if r["lane"] == "VALIDATED"]
    experimental = [r for r in rows if r["lane"] == "EXPERIMENTAL"]
    opened_today = [p for p in ((book or {}).get("open") or []) + ((book or {}).get("closed") or [])
                    if str(p.get("entry_date") or "")[:10] == session] if isinstance(book, dict) else []
    reco_scan = str((reco or {}).get("scan_scanned_at") or "") if isinstance(reco, dict) else ""
    scan_at = str((scan or {}).get("scanned_at") or "") if isinstance(scan, dict) else ""

    findings: list[dict[str, str]] = []

    def find(layer: str, code: str, text: str, source: str) -> None:
        findings.append({"layer": layer, "code": code, "finding": text, "source": source})

    if jobs.get("status") == "OK":
        if jobs["paper_cycle_jobs"] == 0:
            find("scheduler", "NO_PAPER_CYCLE_JOBS", "no paper_cycle job ran this session", "autonomy/jobs.db")
        elif jobs["entry_passes"] == 0 and jobs["management_only_passes"]:
            find("scheduler", "SIMULATION_APPROVAL_REQUIRED",
                 f"{jobs['management_only_passes']} management-only pass(es) and no entry pass: the decision "
                 "simulation authority was not granted for the current scan, so no new entry could be attempted",
                 "autonomy/jobs.db, product/decision_simulation_gate.json")
        slow = jobs.get("paper_cycle_seconds") or {}
        if isinstance(slow.get("over_900s"), int) and slow["over_900s"]:
            find("job", "PAPER_CYCLE_OVERRUN",
                 f"{slow['over_900s']} paper_cycle job(s) ran longer than the 15-minute slot (max {slow['max']} s)",
                 "autonomy/jobs.db")
        for code, n in jobs["error_codes"].items():
            find("job", code, f"{n} paper_cycle job(s) failed with {code}", "autonomy/jobs.db")
    if isinstance(gate, dict) and not gate.get("approved"):
        find("scheduler", "SIMULATION_NOT_APPROVED", "decision simulation approval is not recorded",
             "product/decision_simulation_gate.json")
    if reco_scan and scan_at and reco_scan != scan_at:
        find("job", "STALE_SCAN_SNAPSHOT",
             f"recommendations were built from scan {reco_scan}, the saved scan is {scan_at}",
             "product/latest_recommendations.json, product/latest_momentum_scan.json")
    if cards and not validated:
        find("candidate", "NO_VALIDATED_RECOMMENDATION",
             f"0 of {len(cards)} published cards are an auto-enter tier without an evidence gate",
             "product/latest_recommendations.json")
    if capacity.get("slots_free_for_equity") == 0:
        find("account", "MAX_POSITIONS",
             f"all {capacity['slots_limit']} account slots are used ({capacity['slots_used']})",
             "intel_book.json, trades.db, fo_paper.sqlite3")
    free, cap = capacity.get("risk_free_rupees"), settings.get("capital")
    if isinstance(free, float) and cap and free < 0.01 * cap:
        find("account", "MAX_PORTFOLIO_RISK",
             f"only {_money(free)} of the 5% account ceiling is free, less than one full-size (1%) equity "
             f"trade; F&O holds {capacity.get('fno_share_of_ceiling_pct')}% of the ceiling",
             "intel_book.json, trades.db, fo_paper.sqlite3")
    for code, n in reason_counts.most_common(5):
        find("candidate", code, f"{n} frozen candidate decision(s) this session", "product/counterfactuals.jsonl")

    return {
        "session": session,
        "equity_paper_entries_this_session": len(opened_today) if isinstance(book, dict) else _unavailable(book_err),
        "findings": findings,
        "paper_cycle_jobs": jobs,
        "decision_simulation_gate": (
            {k: gate.get(k) for k in ("approved", "approved_at", "startup_id", "approved_scan_id",
                                      "approval_source")}
            if isinstance(gate, dict) else _unavailable(gate_err)),
        "recommendations": (
            {"scan_scanned_at": reco_scan, "generated_at": (reco or {}).get("generated_at"),
             "cards": len(cards), "tiers": dict(Counter(r["reco_tier"] for r in rows)),
             "entry_states": dict(Counter(str(r["entry_state"]) for r in rows)),
             "edge_gated": sum(1 for r in rows if r["edge_gated"])}
            if isinstance(reco, dict) else _unavailable(reco_err)),
        "saved_scan_scanned_at": scan_at or _unavailable(scan_err),
        "frozen_decisions_this_session": dict(reason_counts.most_common()),
        "frozen_decisions_note": dec_note,
        "exploration_quota_today": (
            list((quota or {}).get(session) or []) if isinstance(quota, dict) else _unavailable(quota_err)),
        "account_capacity": capacity,
        "top_validated": validated[:top],
        "top_experimental": experimental[:top],
        "ranking_rule": "tier (high_conviction, good_setup, watch, avoid), then the card's published score; "
                        "selection_score is shown only where the paper cycle recorded one (eligible names)",
    }


# ── 2. one F&O trade ────────────────────────────────────────────────────────

def fo_trade_audit(logs: Path, option_symbol: str, settings: dict) -> dict[str, Any]:
    db = logs / "product" / "fo_paper.sqlite3"
    closed, err = _ro_query(db, "SELECT payload_json, settled_at, net_pnl FROM fo_closed_trades "
                                "WHERE option_symbol = ? ORDER BY settled_at", (option_symbol,))
    if err:
        return _unavailable(err, option_symbol=option_symbol)
    still_open, _ = _ro_query(db, "SELECT payload_json FROM fo_open_positions WHERE option_symbol = ?",
                              (option_symbol,))
    cap = settings.get("capital")
    trades = []
    for r in closed:
        try:
            t = json.loads(r["payload_json"])
        except Exception:
            trades.append(_unavailable("closed-trade payload unreadable"))
            continue
        qty = int(t.get("quantity") or 0)
        entry, stop, exitp = _f(t.get("entry_price")), _f(t.get("stop_price")), _f(t.get("exit_price"))
        net, costs = _f(t.get("net_pnl")), _f(t.get("costs"))
        derived: dict[str, Any] = {}
        if qty and entry is not None and stop is not None:
            derived["planned_stop_risk_rupees"] = round(qty * (entry - stop), 2)
            derived["premium_paid_rupees"] = round(qty * entry, 2)
            if exitp is not None:
                derived["fill_past_stop_per_unit"] = round(max(0.0, stop - exitp), 4)
                derived["fill_past_stop_rupees"] = round(qty * max(0.0, stop - exitp), 2)
            if net is not None and qty * (entry - stop) > 0:
                derived["loss_vs_planned_risk_x"] = round(-net / (qty * (entry - stop)), 2)
        if cap and net is not None:
            derived["net_pnl_pct_of_capital"] = round(100.0 * net / cap, 3)
        if costs is not None and net is not None and net < 0:
            derived["costs_share_of_loss_pct"] = round(100.0 * costs / -net, 1)
        trades.append({"recorded": t, "derived": derived,
                       "derived_formulas": {
                           "planned_stop_risk_rupees": "quantity × (entry − stop)",
                           "premium_paid_rupees": "quantity × entry",
                           "fill_past_stop_per_unit": "max(0, stop − exit)",
                           "fill_past_stop_rupees": "quantity × max(0, stop − exit)",
                           "net_pnl_pct_of_capital": "net_pnl ÷ account capital",
                           "loss_vs_planned_risk_x": "−net_pnl ÷ planned_stop_risk",
                           "costs_share_of_loss_pct": "costs ÷ −net_pnl"}})
    open_rows = []
    for r in still_open:
        try:
            open_rows.append(json.loads(r["payload_json"]))
        except Exception:
            open_rows.append(_unavailable("open-position payload unreadable"))
    status = "OK" if trades or open_rows else "NOT_FOUND"
    return {"status": status, "option_symbol": option_symbol, "closed": trades, "open": open_rows,
            "note": "entry rationale is the contract and context recorded on the position at entry "
                    "(context keys, delta, IV percentile, DTE, spread, OI); the F&O scan file is "
                    "overwritten every cycle and is not used as entry-time evidence"}


# ── 3. scorecards ───────────────────────────────────────────────────────────

def _day_rows(rows: list[tuple[str, float, float | None, float | None]]) -> dict[str, dict]:
    days: dict[str, dict] = {}
    for day, net, gross, costs in rows:
        d = days.setdefault(day, {"trades": 0, "wins": 0, "losses": 0, "net_pnl": 0.0,
                                  "gross_pnl": 0.0, "costs": 0.0, "costs_known": True})
        d["trades"] += 1
        d["wins"] += net > 0
        d["losses"] += net < 0
        d["net_pnl"] = round(d["net_pnl"] + net, 2)
        if gross is not None:
            d["gross_pnl"] = round(d["gross_pnl"] + gross, 2)
        if costs is None:
            d["costs_known"] = False
        else:
            d["costs"] = round(d["costs"] + costs, 2)
    return dict(sorted(days.items()))


def _total(days: dict[str, dict]) -> dict[str, Any]:
    t = {"trades": 0, "wins": 0, "losses": 0, "net_pnl": 0.0}
    for d in days.values():
        for k in t:
            t[k] = round(t[k] + d[k], 2) if k == "net_pnl" else t[k] + d[k]
    t["win_rate_pct"] = round(100.0 * t["wins"] / t["trades"], 1) if t["trades"] else None
    return t


def scorecards(logs: Path, session: str, days_back: int = 10) -> dict[str, Any]:
    out: dict[str, Any] = {}
    book, err = _read_json(logs / "intelligence" / "intel_book.json")
    if err:
        out["equity"] = _unavailable(err)
    else:
        rows = [(str(t.get("exit_date") or "")[:10], _f(t.get("pnl")) or 0.0, None, None)
                for t in (book or {}).get("closed") or []]
        days = _day_rows([r for r in rows if r[0]])
        recent = dict(list(days.items())[-days_back:])
        out["equity"] = {"book": "modern equity paper (intel_book.json)",
                         "pnl_basis": "pnl as recorded by the paper book",
                         "session": days.get(session, {"trades": 0}), "recent_days": recent,
                         "all_time": _total(days), "open_now": len((book or {}).get("open") or []),
                         "opened_this_session": sum(1 for p in ((book or {}).get("open") or [])
                                                    + ((book or {}).get("closed") or [])
                                                    if str(p.get("entry_date") or "")[:10] == session)}
    fo, err = _ro_query(logs / "product" / "fo_paper.sqlite3",
                        "SELECT payload_json, settled_at, net_pnl FROM fo_closed_trades")
    if err:
        out["fno"] = _unavailable(err)
    else:
        rows = []
        for r in fo:
            try:
                p = json.loads(r["payload_json"])
            except Exception:
                p = {}
            rows.append((str(r.get("settled_at") or p.get("settled_at") or "")[:10],
                         _f(r.get("net_pnl")) or 0.0, _f(p.get("gross_pnl")), _f(p.get("costs"))))
        days = _day_rows([r for r in rows if r[0]])
        open_n, _ = _ro_query(logs / "product" / "fo_paper.sqlite3",
                              "SELECT COUNT(*) AS n FROM fo_open_positions")
        out["fno"] = {"book": "F&O paper (fo_paper.sqlite3)", "pnl_basis": "net of recorded costs",
                      "session": days.get(session, {"trades": 0}),
                      "recent_days": dict(list(days.items())[-days_back:]), "all_time": _total(days),
                      "open_now": int(open_n[0]["n"]) if open_n else None}
    out["fno_new_entries"] = fno_entry_switch(logs)
    return out


def fno_entry_switch(logs: Path) -> str:
    # The switch's own reader (an unreadable file counts as suspended); it only reads.
    path = logs / "product" / "fo_entry_suspension.json"
    try:
        from product.fo_entry_suspension import read_state
        st = read_state(path)
    except Exception as exc:
        return f"{UNAVAILABLE}: switch reader not importable ({type(exc).__name__})"
    if not st.get("suspended"):
        return "ALLOWED (the deployed build may predate the switch)" if not path.exists() else "ALLOWED"
    return f"SUSPENDED ({st.get('source')}: {st.get('reason') or st.get('detail')})"


# ── compose / render ────────────────────────────────────────────────────────

def compose(logs: Path, session: str, fo_symbol: str = "", capital: float | None = None,
            top: int = 10) -> dict[str, Any]:
    settings = account_settings(capital)
    return {
        "schema": SCHEMA, "session": session, "logs_dir": str(logs),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "read_only": True, "live_trading": "not touched",
        "account": settings,
        "equity": equity_pipeline(logs, session, settings, top=top),
        "fo_trade": fo_trade_audit(logs, fo_symbol, settings) if fo_symbol else None,
        "scorecards": scorecards(logs, session),
    }


def _money(v: Any) -> str:
    x = _f(v)
    return "—" if x is None else f"₹{x:,.2f}"


def render_markdown(a: dict[str, Any]) -> str:
    L = [f"# Desk audit · {a['session']}", "",
         f"Read-only. Logs: `{a['logs_dir']}`. Capital: {_money(a['account'].get('capital'))} "
         f"({a['account'].get('capital_source')}). Live trading not touched.", ""]
    eq = a["equity"]
    L += ["## 1. Why no equity paper trades", "",
          f"Equity paper entries this session: {eq['equity_paper_entries_this_session']}", ""]
    if eq["findings"]:
        L += ["| Layer | Code | Finding | Source |", "|---|---|---|---|"]
        L += [f"| {f['layer']} | {f['code']} | {f['finding']} | {f['source']} |" for f in eq["findings"]]
    else:
        L.append("No blocking finding was recorded by any source.")
    jobs = eq["paper_cycle_jobs"]
    L += ["", f"paper_cycle jobs: {json.dumps({k: jobs.get(k) for k in ('paper_cycle_jobs', 'by_kind', 'error_codes', 'paper_cycle_seconds')}, default=str)}"]
    for s in jobs.get("last_summaries") or []:
        L.append(f"- [{s['key_kind']}/{s['status']}] {s['summary']}")
    cap = eq["account_capacity"]
    L += ["", f"Account slots used {cap['slots_used']} of {cap['slots_limit']}; open risk "
              f"{ {k: _money(v) for k, v in cap['open_risk_rupees'].items()} }; ceiling "
              f"{_money(cap.get('risk_ceiling_rupees')) if not isinstance(cap.get('risk_ceiling_rupees'), dict) else 'unknown'}; "
              f"free {_money(cap.get('risk_free_rupees'))}."]
    for title, key in (("## 2a. Top validated recommendations", "top_validated"),
                       ("## 2b. Top experimental candidates (evaluated separately)", "top_experimental")):
        L += ["", title, "", f"Ranking: {eq['ranking_rule']}.", ""]
        rows = eq[key]
        if not rows:
            L.append("None published.")
            continue
        L += ["| # | Symbol | Tier | Score | Entry state | Edge (R, lower) | Recorded decision | Reason | Detail |",
              "|---|---|---|---|---|---|---|---|---|"]
        for i, r in enumerate(rows, 1):
            d = r["recorded"]
            L.append(f"| {i} | {r['symbol']} | {r['reco_tier']} | {r['published_score']} | {r['entry_state']} | "
                     f"{r['edge_r']}, {r['edge_lower_r']} | {d.get('decision')} | {d.get('reason_code', '')} | "
                     f"{str(d.get('detail') or '')[:90]} |")
    fo = a.get("fo_trade")
    if fo:
        L += ["", f"## 3. F&O trade {fo['option_symbol']}", "", f"Status: {fo['status']}"]
        for t in fo.get("closed") or []:
            if t.get("status") == UNAVAILABLE:
                L.append(f"- {t['reason']}")
                continue
            rec, der = t["recorded"], t["derived"]
            L += ["", "| Field | Value |", "|---|---|"]
            for k in ("underlying", "option_type", "opened_at", "settled_at", "quantity", "entry_price",
                      "stop_price", "target_price", "exit_price", "exit_reason", "gross_pnl", "costs",
                      "net_pnl", "net_option_return_pct", "mfe_pct", "mae_pct", "cost_model_status",
                      "entry_minute_status", "path_observation_complete", "entry_delta",
                      "entry_iv_percentile", "entry_dte", "entry_spread_pct", "entry_oi",
                      "context_key", "ranking_context_key", "contract_context_key"):
                L.append(f"| {k} | {rec.get(k)} |")
            for k, v in der.items():
                L.append(f"| {k} (derived: {t['derived_formulas'].get(k, '')}) | {v} |")
        L += ["", fo["note"]]
    sc = a["scorecards"]
    L += ["", "## 4. Scorecards (separate books)", "", f"F&O new entries: {sc['fno_new_entries']}", ""]
    for name in ("equity", "fno"):
        s = sc[name]
        if s.get("status") == UNAVAILABLE:
            L.append(f"- {name}: {UNAVAILABLE} ({s['reason']})")
            continue
        L += [f"### {name.upper()} · {s['book']} · {s['pnl_basis']}",
              f"Session: {s['session']} · open now: {s['open_now']} · all time: {s['all_time']}", "",
              "| Day | Trades | Wins | Losses | Net P&L |", "|---|---|---|---|---|"]
        L += [f"| {d} | {v['trades']} | {v['wins']} | {v['losses']} | {_money(v['net_pnl'])} |"
              for d, v in s["recent_days"].items()]
        L.append("")
    return "\n".join(L) + "\n"


def _refuse_inside(path: Path, logs: Path) -> None:
    p, l = path.resolve(), logs.resolve()
    if p == l or l in p.parents:
        raise SystemExit(f"refused: {path} is inside the logs directory; the audit never writes there")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--session", default=datetime.now(IST).date().isoformat())
    ap.add_argument("--logs-dir", default="")
    ap.add_argument("--fo-symbol", default="")
    ap.add_argument("--capital", type=float, default=None)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--json", default="")
    ap.add_argument("--md", default="")
    args = ap.parse_args(argv)
    if args.logs_dir:
        logs = Path(args.logs_dir)
    else:
        from core.runtime_paths import logs_dir
        logs = logs_dir()
    for out in (args.json, args.md):
        if out:
            _refuse_inside(Path(out), logs)
    audit = compose(logs, args.session, args.fo_symbol.strip().upper(), args.capital, args.top)
    md = render_markdown(audit)
    if args.json:
        Path(args.json).write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    if args.md:
        Path(args.md).write_text(md, encoding="utf-8")
    if not args.md:
        sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from data import egress_guard  # the audit needs no network; keep the process guarded anyway

    egress_guard.install()
    raise SystemExit(main())
