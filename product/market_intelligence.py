"""Market intelligence from what the desk did NOT take (22 Dec 2026).

Every paper cycle freezes its rejections in the forward evidence ledger and the counterfactual settler later judges
each one as if it had been taken (same rulebook, stop/target path and costs: ``later_outcome.counterfactual_R``).
This turns those settled rows into answers a zero-trade day can still give:

    which filters helped (the rejected names lost)        -> FILTER_HELPED
    which filters hurt   (the rejected names won)         -> FILTER_HURT
    neither, given the evidence                           -> UNDETERMINED
    the biggest missed winners and avoided losses of the latest settled session

Statistics count independent decisions (one per session, symbol, group and reason; cycle copies are collapsed by
``forward_evidence.independent_decisions``) and are clustered by decision session: rejected names on one day share the
same market, so the standard error uses one mean per session. Fewer than 5 sessions or 30 decisions make no claim.
Only REAL_FORWARD_MARKET rows with a rulebook outcome are read; simulated, test and legacy close-to-close rows never.
This is COUNTERFACTUAL evidence: nothing here was traded.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

from product import forward_evidence as FE
from product.restriction_taxonomy import classify

EVIDENCE = "COUNTERFACTUAL · rejected candidates judged as if taken under the production rulebook · not traded"
MIN_SESSIONS = 5
MIN_DECISIONS = 30


def _r(row: Mapping[str, Any]) -> float | None:
    out = row.get("later_outcome") or {}
    if not out.get("eval_spec"):
        return None                                   # legacy close-to-close rows never enter rulebook statistics
    try:
        v = float(out.get("counterfactual_R"))
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def settled_decisions(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in FE.independent_decisions(FE.real_forward_only(rows)):
        r = _r(row)
        if r is None:
            continue
        out.append({**row, "_r": r, "_day": str(row.get("market_timestamp") or "")[:10]})
    return out


def clustered(values_by_day: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    days = [sum(v) / len(v) for v in values_by_day.values() if v]
    n = sum(len(v) for v in values_by_day.values())
    if not days:
        return {"sessions": 0, "decisions": 0, "mean_r": None, "se": None, "low_95": None, "high_95": None}
    m = sum(days) / len(days)
    se = (math.sqrt(sum((d - m) ** 2 for d in days) / (len(days) - 1)) / math.sqrt(len(days))) if len(days) > 1 else None
    t = 2.571 if len(days) <= 6 else 2.262 if len(days) <= 10 else 2.093 if len(days) <= 20 else 1.96
    pooled = sum(x for v in values_by_day.values() for x in v) / n
    return {"sessions": len(days), "decisions": n, "mean_r": round(m, 4), "pooled_mean_r": round(pooled, 4),
            "se": None if se is None else round(se, 4),
            "low_95": None if se is None else round(m - t * se, 4), "high_95": None if se is None else round(m + t * se, 4),
            "win_rate": round(sum(1 for v in values_by_day.values() for x in v if x > 0) / n, 4)}


def verdict(stats: Mapping[str, Any]) -> str:
    if stats["sessions"] < MIN_SESSIONS or stats["decisions"] < MIN_DECISIONS or stats.get("se") is None:
        return "INSUFFICIENT_EVIDENCE"
    if stats["high_95"] < 0:
        return "FILTER_HELPED"
    if stats["low_95"] > 0:
        return "FILTER_HURT"
    return "UNDETERMINED"


def filter_attribution(rows: Sequence[Mapping[str, Any]], *, by: str = "reason_code") -> dict[str, Any]:
    """Per filter (reason code, restriction class or entry state): what the rejected names did afterwards."""
    groups: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in settled_decisions(rows):
        if by == "restriction_class":
            key = classify(row.get("reason_code"))
        else:
            key = str(row.get(by) or "UNKNOWN")
        groups[key][row["_day"]].append(row["_r"])
    out = {}
    for key, days in sorted(groups.items()):
        stats = clustered(days)
        out[key] = {**stats, "verdict": verdict(stats)}
    return out


def missed_and_avoided(rows: Sequence[Mapping[str, Any]], *, top: int = 5) -> dict[str, Any]:
    settled = settled_decisions(rows)
    if not settled:
        return {"session": None, "missed_winners": [], "avoided_losses": []}
    day = max(r["_day"] for r in settled)
    today = [r for r in settled if r["_day"] == day]

    def brief(r):
        return {"symbol": r.get("symbol"), "reason_code": r.get("reason_code"), "restriction_class": classify(r.get("reason_code")),
                "entry": r.get("entry"), "stop": r.get("stop"), "target": r.get("target"), "counterfactual_R": round(r["_r"], 3),
                "classification": r.get("counterfactual_classification")}
    return {"session": day, "decisions": len(today),
            "missed_winners": [brief(r) for r in sorted(today, key=lambda r: -r["_r"]) if r["_r"] > 0][:top],
            "avoided_losses": [brief(r) for r in sorted(today, key=lambda r: r["_r"]) if r["_r"] < 0][:top]}


def report(rows: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any]:
    rows = FE.load_ledger() if rows is None else rows
    settled = settled_decisions(rows)
    by_day: dict[str, list[float]] = defaultdict(list)
    for r in settled:
        by_day[r["_day"]].append(r["_r"])
    overall = clustered(by_day)
    return {"evidence": EVIDENCE, "all_rejections": {**overall, "verdict": verdict(overall)},
            "by_reason_code": filter_attribution(rows, by="reason_code"),
            "by_restriction_class": filter_attribution(rows, by="restriction_class"),
            "by_entry_state": filter_attribution(rows, by="entry_state"),
            "latest_session": missed_and_avoided(rows),
            "rules": {"min_sessions": MIN_SESSIONS, "min_decisions": MIN_DECISIONS,
                      "clustering": "one mean per decision session; t critical value by session count"}}


_CACHE: dict[str, Any] = {}


def report_cached() -> dict[str, Any]:
    """``report()`` over the production ledger, recomputed only when the ledger file changed (the desk polls often and
    the ledger lives on the USB HDD: never a full re-read per poll)."""
    import os
    path = FE.ledger_path()
    try:
        st = os.stat(path)
        ident = (str(path), st.st_ino, st.st_size, st.st_mtime_ns)
    except OSError:
        return {"evidence": EVIDENCE, "available": False, "text": "Forward evidence ledger not found."}
    if _CACHE.get("ident") != ident:
        _CACHE.update(ident=ident, report={**report(FE.load_ledger(path)), "available": True})
    return _CACHE["report"]
