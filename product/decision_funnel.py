"""The day's decision funnel: from the requested universe to final eligible trades, every name counted once.

Built from the saved whole-market scan (``product.scan_store.load_scan``, which re-verifies BUY rows against the
evidence authority) and, when present, the paper engine's latest decision. Pure function: no I/O except the optional
matured-rejection summary, which reads ``signal_outcomes.db`` read-only.

Statuses a trader sees (never mixed):
- ENTER NOW: a verified BUY whose entry is ready now (paper-executable);
- WAIT FOR TRIGGER: a verified BUY waiting for its entry trigger;
- RESEARCH ONLY: technically ready but without a proven after-cost edge (the evidence gate withheld it);
- AVOID: blow-off momentum (RSI >= 82) among the setups, or names excluded by the falling-knife rule;
- WATCH: a setup that is not ready (extended, not at its trigger); listed in the Scanner, not on Home.
A day with no ENTER NOW and no WAIT FOR TRIGGER row is NO TRADE, with the binding constraint and what would change.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Mapping, Sequence

DATA_REASONS = ("NO_OHLCV", "INSUFFICIENT_HISTORY")
POLICY_REASONS = ("LOW_LIQUIDITY", "PRICE_BELOW_20", "FALLING_KNIFE")
ROUND_TRIP_COST_PCT = 0.456            # the research cost model (Rs 10k slot, statutory charges, 4 bp slippage/side)


def _f(x) -> float | None:
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def status_of(row: Mapping[str, Any]) -> str:
    verdict = str(row.get("verdict") or "").upper()
    text = str(row.get("status") or "").lower()
    if verdict in {"BUY", "STRONG BUY"}:
        ready = not row.get("chase_risk") and any(w in text for w in ("buy now", "ready", "enter"))
        return "ENTER NOW" if ready else "WAIT FOR TRIGGER"
    if (_f(row.get("rsi")) or 0.0) >= 82.0:
        return "AVOID"
    if row.get("edge_gated"):
        return "RESEARCH ONLY"
    return "WATCH"


def _candidate(row: Mapping[str, Any], status: str) -> dict[str, Any]:
    keys = ("symbol", "company", "price", "entry", "stop", "target", "reward_risk", "risk_per_share", "upside_pct",
            "downside_pct", "edge_r", "edge_lower_r", "edge_source", "signals", "why", "status", "fno_available", "rsi")
    out = {k: row.get(k) for k in keys}
    out["decision_status"] = status
    out["signals"] = list(row.get("signals") or [])[:5]
    return out


def matured_rejections(db_path: str | Path, *, signal_type: str = "EDGE_GATED_SHADOW", since: str = "2026-11-01") -> dict:
    """What happened to setups the evidence gate rejected (shadow-tracked; 10-session simulated exits)."""
    p = Path(db_path)
    if not p.exists():
        return {"available": False}
    try:
        con = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=2)
        rows = con.execute("SELECT substr(logged_at,1,10), outcome_pct FROM signal_log WHERE signal_type=? AND "
                           "outcome_pct IS NOT NULL AND logged_at>=?", (signal_type, since)).fetchall()
        con.close()
    except sqlite3.Error:
        return {"available": False}
    if not rows:
        return {"available": True, "n": 0}
    x = [float(r[1]) for r in rows]
    mean = sum(x) / len(x)
    return {"available": True, "n": len(x), "signal_days": len({r[0] for r in rows}),
            "mean_gross_pct": round(mean, 3), "mean_net_pct": round(mean - ROUND_TRIP_COST_PCT, 3),
            "share_positive": round(sum(1 for v in x if v > 0) / len(x), 3), "cost_pct": ROUND_TRIP_COST_PCT,
            "note": "outcomes cluster by signal day, so the effective sample is closer to the day count than to n"}


def build_funnel(scan: Mapping[str, Any], *, paper: Mapping[str, Any] | None = None, min_edge_r: float = 0.05,
                 history_current: bool = True, rejected: Mapping[str, Any] | None = None, top: int = 5) -> dict:
    cov = dict(scan.get("coverage") or {})
    reasons = dict(cov.get("reason_counts") or {})
    records = [r for r in scan.get("records") or [] if isinstance(r, Mapping) and r.get("symbol")]
    seen, rows = set(), []
    for r in records:                                        # one row per security
        s = str(r["symbol"]).upper()
        if s not in seen:
            seen.add(s)
            rows.append(r)
    statuses = {r["symbol"]: status_of(r) for r in rows}
    count = lambda st: sum(1 for v in statuses.values() if v == st)
    ready = [r for r in rows if r.get("edge_gated") or str(r.get("verdict") or "").upper() in {"BUY", "STRONG BUY"}]
    ready_syms = {r["symbol"] for r in ready}
    not_ready = [r for r in rows if r["symbol"] not in ready_syms]
    eligible = [r for r in rows if statuses[r["symbol"]] in {"ENTER NOW", "WAIT FOR TRIGGER"}]
    gated = [r for r in ready if r.get("edge_gated")]
    requested = int(cov.get("requested") or 0)
    data_q = sum(int(reasons.get(k) or 0) for k in DATA_REASONS) + int(cov.get("analysis_errors") or 0)
    policy = {k: int(reasons.get(k) or 0) for k in POLICY_REASONS}
    no_setup = int(reasons.get("NO_SETUP") or 0)
    stages = [
        {"stage": "universe", "label": "Stocks checked", "count": requested},
        {"stage": "data_quality", "label": "Missing or too-short price history", "count": data_q,
         "detail": {k: int(reasons.get(k) or 0) for k in DATA_REASONS}},
        {"stage": "policy", "label": "Too illiquid, under Rs 20, or falling knife", "count": sum(policy.values()),
         "detail": policy},
        {"stage": "no_setup", "label": "No setup today", "count": no_setup},
        {"stage": "setups", "label": "Setups found", "count": len(rows)},
        {"stage": "technical", "label": "Setup not ready (extended or not at its trigger)", "count": len(not_ready),
         "detail": {"extended": sum(1 for r in not_ready if r.get("chase_risk")),
                    "blow_off_rsi_82": sum(1 for r in not_ready if not r.get("chase_risk") and (_f(r.get("rsi")) or 0) >= 82),
                    "not_at_trigger": sum(1 for r in not_ready if not r.get("chase_risk") and (_f(r.get("rsi")) or 0) < 82)}},
        {"stage": "evidence", "label": "Ready, but no proven after-cost edge", "count": len(gated)},
    ]
    p_rej = [x for x in ((paper or {}).get("rejections") or []) if isinstance(x, Mapping)]
    elig_syms = {r["symbol"] for r in eligible}
    risk = [x for x in p_rej if x.get("symbol") in elig_syms and str(x.get("reason_code") or "").startswith(
        ("RISK", "PORTFOLIO", "SECTOR", "CORRELATION", "EXPOSURE", "CONCENTRATION", "MAX_"))]
    execu = [x for x in p_rej if x.get("symbol") in elig_syms and x not in risk]
    stages += [
        {"stage": "risk", "label": "Blocked by risk or portfolio limits", "count": len(risk)},
        {"stage": "execution", "label": "Not executable (entry, fill or session)", "count": len(execu)},
        {"stage": "eligible", "label": "Eligible trades", "count": max(0, len(eligible) - len(risk) - len(execu))},
    ]
    accounted = data_q + sum(policy.values()) + no_setup + len(rows)
    edges = [(_f(r.get("edge_r")), _f(r.get("edge_lower_r")), r) for r in ready]
    best = max(edges, key=lambda t: (t[0] is not None, t[0] or -9.0), default=(None, None, None))
    best_lower = max((t[1] for t in edges if t[1] is not None), default=None)
    final = stages[-1]["count"]
    if not history_current:
        state, binding = "DATA_STALE", "DATA"
        why = "The latest market session is not loaded yet; nothing from an old scan is ever shown as a trade."
        change = "Today's official prices must load and the scan must rerun."
    elif final > 0:
        state, binding = "TRADES", None
        why = f"{final} trade(s) passed every check."
        change = ""
    elif gated:
        state, binding = "NO_TRADE", "EVIDENCE"
        b = best[2] or {}
        why = (f"{len(gated)} setup(s) were technically ready, but none has a proven edge after costs. "
               f"Best estimate {b.get('symbol')}: {best[0]:+.3f}R per trade, yet the cautious lower bound of every "
               f"ready setup is below zero (best {best_lower:+.3f}R).") if best[0] is not None and best_lower is not None \
            else f"{len(gated)} setup(s) were technically ready, but none has a proven edge after costs."
        change = (f"A setup family must earn a lower bound above zero and an estimate of at least {min_edge_r:+.2f}R per "
                  "trade, after costs, in the walk-forward test. More forward outcomes or a stronger signal would do it; "
                  "the bar itself is not lowered.")
    elif rows:
        state, binding = "NO_TRADE", "TECHNICAL"
        why = f"{len(rows)} setup(s) found, but none was ready to enter (extended or not at its trigger)."
        change = "A setup must reach its trigger without being extended."
    else:
        state, binding = "NO_TRADE", "NO_SETUP"
        why = "No stock showed a setup today."
        change = "Market conditions must produce setups."
    research = sorted((r for r in rows if statuses[r["symbol"]] == "RESEARCH ONLY"),
                      key=lambda r: (-(_f(r.get("edge_r")) or -9.0), -(_f(r.get("score")) or 0.0)))
    out = {
        "schema": "decision-funnel/1",
        "session": str((scan.get("provenance") or {}).get("market_session_date") or scan.get("as_of_session") or ""),
        "scanned_at": str(scan.get("scanned_at") or ""),
        "state": state, "binding_constraint": binding, "why": why, "what_would_change": change,
        "stages": stages,
        "statuses": {st: count(st) for st in ("ENTER NOW", "WAIT FOR TRIGGER", "RESEARCH ONLY", "AVOID", "WATCH")},
        "reconciled": accounted == requested and len(rows) == len(not_ready) + len(ready),
        "unaccounted": requested - accounted,
        "evidence": {"bar_edge_r": min_edge_r, "best_edge_r": best[0], "best_symbol": (best[2] or {}).get("symbol"),
                     "best_lower_r": best_lower, "authority": (scan.get("evidence_binding") or {}).get("authority_id")},
        "eligible": [_candidate(r, statuses[r["symbol"]]) for r in eligible][:top],
        "research_only": [_candidate(r, "RESEARCH ONLY") for r in research][:top],
        "matured_rejections": dict(rejected or {"available": False}),
        "labels": {"edge_r": "measured average result per trade in R (risk units), after costs",
                   "edge_lower_r": "cautious lower bound of that average (must be above zero to qualify)",
                   "policy_agreement": "share of strategy policies selecting a stock; NOT a probability"},
    }
    return out
