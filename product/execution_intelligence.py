"""Execution intelligence from OBSERVED paper trades only (22 Dec 2026).

Market intelligence (product.market_intelligence) learns from what the desk did not take; this learns from what it
did take: how fills, exits, holding and costs actually behaved. Only closed paper trades that really happened are
read (F&O paper book and the equity paper book); counterfactual, replay and synthetic outcomes never enter.

Decomposition of the realised result (rupees, and R where a planned risk exists):
    by exit type      planned exits (STOP / TARGET / MAX_HOLD / EOD) against gap exits (GAP_*): overnight risk
    stop slippage     how far beyond the planned stop the stops actually filled (gaps, slippage)
    entry timing      first 15 minutes of the session against later entries
    direction / type  CE against PE (or long equity)
    costs             statutory charges and brokerage as a share of gross
With fewer than 30 trades every number is descriptive: ``claim`` stays NONE.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Mapping

EVIDENCE = "OBSERVED · closed paper trades only · no counterfactual, replay or synthetic outcome"
MIN_TRADES = 30
#: Exits at the ORIGINAL stop (trailing stops sit above it and are judged with the planned exits).
_INITIAL_STOPS = ("STOP", "GAP_STOP", "AMBIGUOUS_BAR_STOP_FIRST")


def _f(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None


def _planned_risk(t: Mapping[str, Any]) -> float | None:
    entry, stop, qty = _f(t.get("entry_price")), _f(t.get("stop_price")), _f(t.get("quantity"))
    if entry is None or stop is None or not qty or entry <= stop:
        return None
    return (entry - stop) * qty


def _bucket(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    pnl = [float(r.get("net_pnl") or 0.0) for r in rows]
    rs = [r["_R"] for r in rows if r.get("_R") is not None]
    return {"trades": len(rows), "net_rupees": round(sum(pnl), 2),
            "mean_net_rupees": round(sum(pnl) / len(pnl), 2) if pnl else None,
            "mean_R": round(sum(rs) / len(rs), 3) if rs else None,
            "win_rate": round(sum(1 for p in pnl if p > 0) / len(pnl), 3) if pnl else None}


def decompose(trades: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = []
    for t in trades:
        if not isinstance(t, Mapping) or t.get("net_pnl") is None:
            continue
        r = dict(t)
        risk = _planned_risk(r)
        r["_R"] = (float(r["net_pnl"]) / risk) if risk else None
        rows.append(r)
    if not rows:
        return {"evidence": EVIDENCE, "available": False, "text": "No observed paper trade has closed."}
    groups: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    stop_slip = []
    for r in rows:
        reason = str(r.get("exit_reason") or "UNKNOWN").upper()
        kind = "GAP_EXIT" if reason.startswith("GAP") else "PLANNED_EXIT"
        groups["exit_kind"][kind].append(r)
        groups["exit_reason"][reason].append(r)
        groups["direction"][str(r.get("option_type") or "LONG_EQUITY")].append(r)
        opened = str(r.get("opened_at") or "")
        hhmm = opened[11:16]
        groups["entry_timing"]["FIRST_15_MIN" if hhmm and hhmm < "09:30" else "09:30-09:45" if hhmm and hhmm < "09:46"
                               else "LATER" if hhmm else "UNKNOWN"].append(r)
        if reason in _INITIAL_STOPS and _f(r.get("stop_price")) and _f(r.get("exit_price")) is not None:
            stop, ex = float(r["stop_price"]), float(r["exit_price"])
            stop_slip.append({"symbol": r.get("option_symbol") or r.get("symbol"), "reason": reason,
                              "beyond_stop_pct": round((stop - ex) / stop * 100.0, 2)})
    gross = sum(float(r.get("gross_pnl") or r.get("net_pnl") or 0.0) for r in rows)
    costs = sum(float(r.get("costs") or 0.0) for r in rows)
    initial = [r for r in rows if str(r.get("exit_reason") or "").upper() in _INITIAL_STOPS]
    planned_loss = sum(_planned_risk(r) or 0.0 for r in initial)
    actual_stop_loss = -sum(float(r.get("net_pnl") or 0.0) for r in initial)
    total = _bucket(rows)
    return {
        "evidence": EVIDENCE, "available": True, "claim": "NONE" if len(rows) < MIN_TRADES else "DESCRIPTIVE",
        "total": total,
        "by_exit_kind": {k: _bucket(v) for k, v in groups["exit_kind"].items()},
        "by_exit_reason": {k: _bucket(v) for k, v in sorted(groups["exit_reason"].items())},
        "by_direction": {k: _bucket(v) for k, v in groups["direction"].items()},
        "by_entry_timing": {k: _bucket(v) for k, v in groups["entry_timing"].items()},
        "stops": {"count": len(stop_slip), "planned_loss_rupees": round(planned_loss, 2),
                  "actual_loss_rupees": round(actual_stop_loss, 2),
                  "loss_beyond_plan_rupees": round(actual_stop_loss - planned_loss, 2),
                  "mean_beyond_stop_pct": round(sum(s["beyond_stop_pct"] for s in stop_slip) / len(stop_slip), 2) if stop_slip else None,
                  "rows": stop_slip},
        "costs": {"gross_rupees": round(gross, 2), "costs_rupees": round(costs, 2),
                  "costs_share_of_gross_abs": round(costs / abs(gross), 4) if gross else None},
        "text": (f"{total['trades']} observed trades, net Rs {total['net_rupees']:,.0f}"
                 + (f", mean {total['mean_R']:+.2f}R" if total.get("mean_R") is not None else "")
                 + (". Fewer than 30: descriptive only, no claim." if len(rows) < MIN_TRADES else ".")),
    }
