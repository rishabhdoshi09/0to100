"""The daily desk: one decision view for the trading day, with every number carrying its evidence quality.

Composes what QuantTerm already holds (the saved scan, the decision funnel, the paper books, the research register)
and adds three things: a transparent exploration ranking for days without a validated edge, three separate trade
lanes, and the frozen top-five-versus-universe scorecard. Read-only except ``on_scan`` / ``on_close``, which freeze
and settle the scorecard and send each Telegram alert once. Nothing here can reach a broker order API.

Honesty rules enforced in code:
- a probability or expectancy is shown only with enough settled evidence, else "insufficient evidence";
- scanner scores and strategy agreement are never returned as probabilities;
- exploration candidates never carry a probability or an expectancy figure and are never labelled validated;
- simulated results are reported apart from observed paper trades.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA = "daily-desk/1"
STATES = ("ENTER NOW", "WAIT FOR TRIGGER", "RESEARCH ONLY", "AVOID", "NO TRADE")
VALIDATED, EXPLORATION, SHADOW = "VALIDATED", "EXPLORATION", "SHADOW"
INSUFFICIENT = "insufficient evidence"
MIN_EFFECTIVE_N = 20.0               # below this no probability is shown
CALIBRATED_FORWARD_N = 30            # settled forward trades needed to call a probability calibrated
INDEX_FNO = ("NIFTY", "BANKNIFTY")
SWING_MAX_UPSIDE_PCT = 5.0
VALIDATED_STRATEGIES: tuple[str, ...] = ()        # nothing has passed its registered test

EXPLORATION_RULE = (
    "Exploration rank, 0-100: reward-to-risk (25), liquidity (20), trend above the 50- and 200-session averages "
    "(20), volume against its 20-session average (15), RSI between 50 and 70 (15), stop 2-8% away (5). "
    "A fixed, unproven ordering rule. It is not a probability and not an expected return."
)

STRATEGY_REGISTER: tuple[dict[str, str], ...] = (
    {"id": "SCANNER-SETUPS", "name": "Scanner setups behind the evidence gate", "lane": EXPLORATION,
     "proof": "NOT PROVEN", "note": "No setup family clears the after-cost walk-forward bar."},
    {"id": "INDEX-FNO-DIRECTIONAL", "name": "Nifty / Bank Nifty directional options", "lane": EXPLORATION,
     "proof": "NOT PROVEN", "note": "Fewer than 30 settled forward trades per context."},
    {"id": "H-TOM-01", "name": "Turn of the month (Nifty 50)", "lane": SHADOW,
     "proof": "NOT PROVEN", "note": "Passed development, weak holdout; forward shadow ledger only."},
    {"id": "V4-R2c", "name": "Information-diffusion momentum (v4)", "lane": SHADOW,
     "proof": "NOT PROVEN", "note": "Prospective lane; verdict only at registered checkpoints."},
    {"id": "V5-N1/N2/N4", "name": "Native-discovery leads: MAX, overnight, 5-day reversal (v5)", "lane": SHADOW,
     "proof": "NOT PROVEN", "note": "Prospective lanes; N3 delivery records DATA_UNAVAILABLE."},
    {"id": "V6", "name": "Delivery and NSE momentum-score lanes (v6)", "lane": SHADOW,
     "proof": "NOT PROVEN", "note": "Prospective lanes frozen 18 Dec; no checkpoint reached."},
    {"id": "ALR-L1", "name": "Momentum-ranked scanner candidates with a wide stop (Alpha Discovery lead)", "lane": SHADOW,
     "proof": "NOT PROVEN", "software": "FORWARD TEST REGISTERED",
     "note": "Lead from the historical replay (+0.034R a slot, t 2.9, 2025 negative). Forward test frozen; verdict at 60 and 120 sessions."},
    {"id": "ALPHA-LAB-V1", "name": "Alpha lab v1: 1,039 daily and 46 intraday trials", "lane": "REJECTED", "proof": "FAILED",
     "note": "Six daily candidates tested once on 2022-2024: none survived. No intraday candidate passed its design window."},
    {"id": "REV-1M", "name": "1-month reversal", "lane": "REJECTED", "proof": "FAILED",
     "software": "SCREENED, NOT REGISTERED",
     "note": "Not registered: negative after costs and rejected by the economic screen (18 Dec)."},
    {"id": "H-TS-01", "name": "Index trend exposure", "lane": "REJECTED", "proof": "FAILED", "note": "Failed its registered test."},
    {"id": "H-SR-01", "name": "Sector rotation", "lane": "REJECTED", "proof": "FAILED", "note": "Failed 3-, 6- and 12-month variants."},
    {"id": "H-XS-E3-01/02", "name": "Cross-sectional stock ranking", "lane": "REJECTED", "proof": "FAILED",
     "note": "Failed after multiple-testing correction."},
    {"id": "PR-REV5-LEGACY", "name": "5-day reversal on 2014-2017", "lane": "REJECTED", "proof": "FAILED",
     "note": "Not confirmed: one-sided p 0.035 against a 0.025 bar."},
)

RELEASE_REPORTS = Path(__file__).resolve().parents[1] / "docs" / "research" / "alpha_release_2026-12"

LEARNING_ON_OFF = {
    "status": "FAIL", "on_minus_off_r": 0.011, "ci95": [-0.007, 0.029], "evidence": "HISTORICAL SIMULATION",
    "source": "docs/research/decision_report_2026-12-13.md",
    "text": "Learning ON minus OFF on identical inputs: +0.011R per trade, 95% range -0.007 to +0.029. "
            "Not distinguishable from zero, so learning has not been shown to improve decisions.",
}


def _f(x) -> float | None:
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def exploration_rank(row: Mapping[str, Any]) -> dict[str, Any]:
    """The deterministic exploration ordering, with every component shown."""
    entry, stop, target = _f(row.get("entry")), _f(row.get("stop")), _f(row.get("target"))
    price, rsi = _f(row.get("price")), _f(row.get("rsi")) or 0.0
    if not (entry and stop and target and 0 < stop < entry < target):
        return {"eligible": False, "reason": "No complete plan (entry, stop and target)."}
    if row.get("chase_risk"):
        return {"eligible": False, "reason": "Extended beyond its entry; chasing is not allowed."}
    if rsi >= 82.0:
        return {"eligible": False, "reason": "Blow-off momentum (RSI at or above 82)."}
    if price is not None and price < 20.0:
        return {"eligible": False, "reason": "Price below Rs 20."}
    rr = (target - entry) / (entry - stop)
    turnover = (_f(row.get("avg_vol20")) or 0.0) * (price or entry)
    liq = min(1.0, max(0.0, (math.log10(turnover) - 7.0) / 2.0)) if turnover > 0 else 0.0
    vr = min(3.0, max(0.0, _f(row.get("volume_ratio")) or 0.0))
    down = (entry - stop) / entry * 100.0
    parts = [
        ("Reward to risk", f"{rr:.2f}", 25.0 * min(rr, 3.0) / 3.0, 25),
        ("Liquidity", f"Rs {turnover / 1e7:.1f} cr a day" if turnover else "not recorded", 20.0 * liq, 20),
        ("Trend", f"above 50-session: {bool(row.get('above_sma50'))}, above 200-session: {bool(row.get('above_sma200'))}",
         10.0 * bool(row.get("above_sma50")) + 10.0 * bool(row.get("above_sma200")), 20),
        ("Volume", f"{vr:.2f}x its 20-session average", 15.0 * vr / 3.0, 15),
        ("RSI", f"{rsi:.0f}", 15.0 if 50 <= rsi <= 70 else 8.0 if 40 <= rsi < 50 or 70 < rsi <= 75 else 0.0, 15),
        ("Stop distance", f"{down:.1f}%", 5.0 if 2.0 <= down <= 8.0 else 0.0, 5),
    ]
    return {"eligible": True, "score": round(sum(p[2] for p in parts), 2),
            "components": [{"name": n, "value": v, "points": round(p, 2), "max": m} for n, v, p, m in parts]}


def probability_view(estimate: Mapping[str, Any] | None) -> dict[str, Any]:
    """A probability only with enough settled evidence; never a score."""
    est = dict(estimate or {})
    p, n = _f(est.get("p_win")), _f(est.get("effective_n")) or 0.0
    if p is None or n < MIN_EFFECTIVE_N:
        return {"available": False, "text": INSUFFICIENT, "effective_n": round(n, 1), "needed_n": MIN_EFFECTIVE_N}
    forward = next((s for s in est.get("sources") or [] if s.get("source") == "FORWARD_PAPER"), {})
    calibrated = (_f(forward.get("n")) or 0.0) >= CALIBRATED_FORWARD_N
    return {"available": True, "p_win": p, "low_80": _f(est.get("low_80")), "high_80": _f(est.get("high_80")),
            "effective_n": round(n, 1), "calibrated": calibrated,
            "quality": "CALIBRATED ON FORWARD PAPER" if calibrated else "DESCRIPTIVE, NOT CALIBRATED",
            "text": f"{p:.0%} (80% range {(_f(est.get('low_80')) or 0):.0%}-{(_f(est.get('high_80')) or 0):.0%}, "
                    f"effective n {n:.0f})"}


def expectancy_view(row: Mapping[str, Any], *, validated: bool) -> dict[str, Any]:
    edge, lower = _f(row.get("edge_r")), _f(row.get("edge_lower_r"))
    if not validated or edge is None or lower is None:
        return {"available": False, "text": INSUFFICIENT}
    return {"available": True, "net_r": edge, "lower_95_r": lower, "source": str(row.get("edge_source") or ""),
            "text": f"{edge:+.3f}R per trade after costs (cautious bound {lower:+.3f}R)"}


def _state(row: Mapping[str, Any]) -> tuple[str, str]:
    from product.decision_funnel import status_of
    raw = status_of(row)
    if raw == "WATCH":
        why = "Extended beyond its entry; wait for a pullback." if row.get("chase_risk") else "Not at its trigger yet."
        return "WAIT FOR TRIGGER", why
    if raw == "RESEARCH ONLY":
        return raw, "Technically ready, but its setup has no proven edge after costs."
    if raw == "AVOID":
        return raw, "Blow-off momentum (RSI at or above 82)."
    return raw, "Passed the evidence gate." if raw == "ENTER NOW" else "Passed the evidence gate; waiting for its trigger."


def _horizon(row: Mapping[str, Any]) -> tuple[str, str]:
    up = _f(row.get("upside_pct"))
    if up is not None and up <= SWING_MAX_UPSIDE_PCT:
        return "SWING", "1-5 sessions"
    return "POSITIONAL", "5-20 sessions"


def _sizing(row: Mapping[str, Any], *, capital: float, risk_pct: float) -> dict[str, Any]:
    entry, stop = _f(row.get("entry")), _f(row.get("stop"))
    if (not entry or not stop or not 0 < stop < entry or not _f(capital) or capital <= 0
            or not _f(risk_pct) or not 0 < risk_pct <= 1):
        return {"quantity": None, "capital": None, "rupee_risk": None}
    qty = int(min(capital * risk_pct / 100.0 / (entry - stop), capital * 0.10 / entry))
    return {"quantity": qty, "capital": round(qty * entry, 2), "rupee_risk": round(qty * (entry - stop), 2),
            "risk_pct": risk_pct, "rule": "1% risk a trade at most, 10% of capital a name at most"}


def fill_view(p: Any) -> dict[str, Any]:
    """The chance the buy-stop fills within ten sessions: a historical-replay estimate, labelled as one."""
    v = _f(p)
    if v is None:
        return {"available": False, "text": INSUFFICIENT}
    return {"available": True, "p_fill": v, "text": f"{v:.0%}", "quality": "HISTORICAL REPLAY ESTIMATE · NOT FORWARD-CALIBRATED",
            "note": "Chance the entry order fills within ten sessions. It says nothing about profit."}


def _candidate(row: Mapping[str, Any], *, lane: str, capital: float, risk_pct: float, fill_p: Any = None) -> dict[str, Any]:
    state, reason = _state(row)
    horizon, holding = _horizon(row)
    validated = lane == VALIDATED
    card = {k: row.get(k) for k in ("symbol", "company", "price", "entry", "stop", "target", "reward_risk",
                                    "upside_pct", "downside_pct", "fno_available")}
    card.update({
        "lane": lane, "decision_state": state, "state_reason": reason, "horizon": horizon, "holding_period": holding,
        "asset": "EQUITY", **_sizing(row, capital=capital, risk_pct=risk_pct),
        "probability": probability_view(row.get("win_probability") if validated else None),
        "expectancy": expectancy_view(row, validated=validated),
        "fill_probability": fill_view(fill_p),
        "rationale": str(row.get("why") or ""), "signals": list(row.get("signals") or [])[:5],
        "invalidation": f"Closes below the stop at ₹{_f(row.get('stop')):,.2f}." if _f(row.get("stop")) else "",
        "label": "VALIDATED" if validated else "EXPLORATION · experimental paper trade, not a validated signal",
    })
    if not card["quantity"] and state == "ENTER NOW":
        card.update(decision_state="NO TRADE", state_reason="No whole share fits the verified sizing limits.")
    if not validated:
        card["exploration_rank"] = exploration_rank(row)
    return card


ADAPTIVE_RULE = (
    "Adaptive exploration ranking: the fixed exploration rule blended with the champion learner, which is trained on "
    "settled outcomes and watched by a governor. It is not a probability and not an expected return."
)


def build_top_five(records: Sequence[Mapping[str, Any]], *, capital: float, exploration_risk_pct: float,
                   top: int = 5, lane: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validated trades first; otherwise the labelled exploration ordering. Never mixes the two labels.

    ``lane`` is the adaptive service's frozen decision for this session. Without one (or if anything in it is
    unusable) the fixed exploration rule orders the lane, exactly as before."""
    from product.decision_funnel import status_of
    rows = list({str(r.get("symbol") or "").upper(): r for r in records if r.get("symbol")}.values())
    validated = [r for r in rows if VALIDATED_STRATEGIES and status_of(r) in ("ENTER NOW", "WAIT FOR TRIGGER")]
    cards = [_candidate(r, lane=VALIDATED, capital=capital, risk_pct=1.0) for r in validated][:top]
    rejected: list[dict[str, Any]] = []
    explore = []
    chosen = {c["symbol"] for c in cards}
    adaptive = bool(lane and lane.get("available") and lane.get("order"))
    position = {str(sym): i for i, sym in enumerate(lane.get("order") or [])} if adaptive else {}
    blocked = dict(lane.get("blocked") or {}) if adaptive else {}
    suspended = bool(adaptive and lane.get("lane_suspended"))
    fill_p = dict(lane.get("fill_p") or {}) if adaptive else {}
    shadow: list[dict[str, Any]] = []
    for r in rows:
        if r.get("symbol") in chosen:
            continue
        rank = exploration_rank(r)
        state, reason = _state(r)
        if not rank["eligible"] or state == "AVOID":
            rejected.append({"symbol": r.get("symbol"), "decision_state": "AVOID" if state == "AVOID" else "NO TRADE",
                             "reason": rank.get("reason") or reason})
            continue
        sym = str(r.get("symbol") or "").upper()
        if suspended or sym in blocked:
            shadow.append({"symbol": r.get("symbol"), "decision_state": "NO TRADE", "lane": SHADOW,
                           "reason": "The exploration lane is suspended after conclusive forward losses; tracked in shadow."
                           if suspended else str(blocked[sym])})
            continue
        fixed = (-(1 if state in ("ENTER NOW", "RESEARCH ONLY") else 0), -rank["score"], str(r.get("symbol")))
        explore.append(((0, position[sym]) if sym in position else (1, 0), *fixed, r))
    explore.sort(key=lambda t: t[:4])
    for *_, r in explore[: max(0, top - len(cards))]:
        cards.append(_candidate(r, lane=EXPLORATION, capital=capital, risk_pct=exploration_risk_pct,
                                fill_p=fill_p.get(str(r.get("symbol") or "").upper())))
    for i, c in enumerate(cards):
        c["rank"] = i + 1
    mode = "VALIDATED" if cards and all(c["lane"] == VALIDATED for c in cards) else "EXPLORATION" if cards else "NO TRADE"
    rule = "Net expectancy after costs, execution and portfolio risk." if mode == "VALIDATED" else ADAPTIVE_RULE if adaptive else EXPLORATION_RULE
    return {"mode": mode, "cards": cards, "ranking_rule": rule, "rejected": rejected + shadow,
            "ranking": "ADAPTIVE" if adaptive and mode == "EXPLORATION" else "FIXED RULE" if mode == "EXPLORATION" else mode,
            "shadow_only": len(shadow), "lane_suspended": suspended,
            "eligible_for_ranking": len(explore) + len(validated),
            "text": {"VALIDATED": "Ranked by net expectancy after costs.",
                     "EXPLORATION": "No strategy is validated. These are the best unproven candidates, ordered by "
                                    + ("the adaptive exploration ranking" if adaptive else "a fixed exploration rule")
                                    + ". No win probability or expectancy is shown because none is earned.",
                     "NO TRADE": "The exploration lane is suspended after conclusive forward losses. Candidates are tracked in "
                                 "shadow until fresh evidence restores it." if suspended else
                                 "Nothing qualifies today, not even for exploration."}[mode]}


def _stats(rs: Sequence[float], pnl: Sequence[float]) -> dict[str, Any]:
    n = len(rs)
    if not n:
        return {"settled": 0, "text": "No settled trade yet."}
    return {"settled": n, "wins": sum(1 for r in rs if r > 0), "mean_r": round(sum(rs) / n, 3),
            "net_pnl": round(sum(pnl), 2), "text": f"{n} settled, mean {sum(rs) / n:+.2f}R"
            + ("" if n >= CALIBRATED_FORWARD_N else f" · {INSUFFICIENT} below {CALIBRATED_FORWARD_N} trades")}


def lane_performance(*, equity_closed: Sequence[Mapping[str, Any]] = (), lane_by_decision: Mapping[str, str] | None = None,
                     fno_closed: Sequence[Mapping[str, Any]] = (), shadow: Mapping[str, Any] | None = None,
                     gated_shadow: Mapping[str, Any] | None = None,
                     futures_shadow: Sequence[Mapping[str, Any]] = ()) -> list[dict[str, Any]]:
    lanes = dict(lane_by_decision or {})
    buckets: dict[str, tuple[list[float], list[float]]] = {VALIDATED: ([], []), EXPLORATION: ([], [])}
    for t in equity_closed:
        recorded = lanes.get(str(t.get("decision_id") or ""), "")
        strategy = str(t.get("strategy_id") or "")
        lane = VALIDATED if strategy in VALIDATED_STRATEGIES and recorded != EXPLORATION else EXPLORATION
        r, pnl = _f(t.get("realized_R")), _f(t.get("pnl"))
        if r is not None:
            buckets[lane][0].append(r)
            buckets[lane][1].append(pnl or 0.0)
    fno_r = [(_f(t.get("realized_R")) or 0.0) if "realized_R" in t else (_f(t.get("net_option_return_pct")) or 0.0) / 100.0
             for t in fno_closed]
    fno_pnl = [_f(t.get("net_pnl")) or 0.0 for t in fno_closed]
    sh = dict(shadow or {})
    gs = dict(gated_shadow or {})
    return [
        {"lane": VALIDATED, "evidence": "OBSERVED PAPER", "strategies": len(VALIDATED_STRATEGIES),
         **_stats(*buckets[VALIDATED]), **({"text": "Empty: no strategy has passed its registered test."}
                                           if not VALIDATED_STRATEGIES else {})},
        {"lane": EXPLORATION, "evidence": "OBSERVED PAPER", "equity": _stats(*buckets[EXPLORATION]),
         "index_fno": {**_stats(fno_r, fno_pnl), "unit": "options: return on premium; futures: R"},
         **_stats(buckets[EXPLORATION][0], buckets[EXPLORATION][1] + fno_pnl)},
        {"lane": SHADOW, "evidence": "TRACKED, NO CAPITAL",
         "turn_of_month": {"settled": int(sh.get("n_settled") or 0), "mean_net": sh.get("mean_net"), "claim": sh.get("claim")},
         "gate_rejections": {"settled": int(gs.get("n") or 0), "mean_net_pct": gs.get("mean_net_pct"),
                             "signal_days": gs.get("signal_days")},
         "index_futures_simulation": {**_stats([_f(t.get("realized_R")) or 0.0 for t in futures_shadow],
                                               [_f(t.get("net_pnl")) or 0.0 for t in futures_shadow]),
                                      "evidence": "SHADOW SIMULATION · margin unverified, 13% assumption"},
         "settled": int(sh.get("n_settled") or 0) + int(gs.get("n") or 0) + len(futures_shadow),
         "text": "Tracked without capital; never pooled with paper trades."},
    ]


def fno_view(directional: Mapping[str, Any] | None, *, session_ready: bool) -> dict[str, Any]:
    """Index F&O is paper-tradable; stock F&O is analysis only. No quote, no trade."""
    d = dict(directional or {})
    index_rows, stock_rows = [], []
    try:                                       # stock F&O paper is opt-in (QT_FNO_PAPER_UNDERLYINGS="*")
        from product.fo_paper_runtime import fno_paper_underlyings
        stock_paper = fno_paper_underlyings() is None
    except Exception:
        stock_paper = False
    for c in d.get("candidates") or []:
        if not isinstance(c, Mapping):
            continue
        sym = str(c.get("symbol") or "").upper()
        contract = dict(c.get("selected_contract") or {})
        plan = dict(contract.get("trade_plan") or {})
        setup = dict(c.get("setup") or {})
        fe = dict(c.get("forward_evidence") or {})
        bid, ask = _f(contract.get("bid")), _f(contract.get("ask"))
        quote_ok = bool(bid and ask and ask >= bid > 0)
        win = _f(fe.get("win_probability_pct"))
        claim = (fe.get("probability_claim_available") is True and win is not None and 0 <= win <= 100
                 and type(fe.get("n")) is int and fe["n"] > 0 and type(fe.get("win_probability_pct")) is not bool)
        row = {"symbol": sym, "contract": contract.get("symbol"), "option_type": contract.get("option_type"),
               "expiry": contract.get("expiry"), "lot_size": contract.get("lot_size"), "bid": bid, "ask": ask,
               "spread_pct": contract.get("spread_pct"), "oi": contract.get("oi"), "volume": contract.get("volume"),
               "entry": plan.get("entry"), "stop": plan.get("stop"), "target": plan.get("target"),
               "horizon": (setup.get("expected_move") or {}).get("horizon"), "asset": "INDEX F&O" if sym in INDEX_FNO else "STOCK F&O",
               "probability": ({"available": True, "p_win": win / 100.0,
                                "effective_n": fe.get("n"), "quality": "FORWARD PAPER"}
                               if claim else {"available": False, "text": INSUFFICIENT}),
               "lane": EXPLORATION}
        if sym in INDEX_FNO or (sym and stock_paper):
            if session_ready is not True:
                row.update(decision_state="NO TRADE", state_reason="Zerodha session and snapshot are unverified.")
            elif not quote_ok:
                row.update(decision_state="NO TRADE", state_reason="No executable bid and ask for this contract.")
            elif contract.get("eligible") is not True or c.get("decision") != "PAPER_OPTION_CANDIDATE":
                row.update(decision_state="RESEARCH ONLY",
                           state_reason=str(contract.get("reject_reason") or c.get("reason") or "Contract failed the liquidity or plan check."))
            else:
                row.update(decision_state="ENTER NOW", state_reason="Executable quote and liquidity check passed (paper).")
            index_rows.append(row)
        else:
            row.update(decision_state="RESEARCH ONLY", state_reason="Stock F&O is analysis only in this release.")
            stock_rows.append(row)
    return {"session_ready": bool(session_ready), "paper_underlyings": list(INDEX_FNO), "index": index_rows,
            "stock_analysis_only": stock_rows[:10], "stock_count": len(stock_rows),
            "futures_limits": {"margin_per_underlying_pct": 10, "notional_per_underlying_pct": 25,
                               "gross_fno_notional_pct": 50, "risk_per_trade_pct": 1, "open_risk_pct": 5,
                               "margin_source": "Broker margin calculator. If it cannot be read, the trade is a shadow "
                                                "simulation on an assumed 13% of notional and commits no capital."},
            "text": ("Index F&O paper trades need a logged-in Zerodha session with live bid and ask. None is active, so "
                     "no F&O paper trade can open.") if not session_ready else
                    (f"{len(index_rows)} index contract(s) evaluated." if index_rows else "No index F&O candidate right now.")}


def build_daily_desk(*, scan: Mapping[str, Any] | None, funnel: Mapping[str, Any] | None = None,
                     directional: Mapping[str, Any] | None = None, capital: float, exploration_cap: int,
                     exploration_used: Sequence[str] = (), exploration_risk_pct: float = 0.5,
                     session_ready: bool = False, performance: Sequence[Mapping[str, Any]] = (),
                     scorecard: Mapping[str, Any] | None = None, lifecycle: Mapping[str, Any] | None = None,
                     research: Mapping[str, Any] | None = None, lane: Mapping[str, Any] | None = None,
                     adaptive: Mapping[str, Any] | None = None, intelligence: Mapping[str, Any] | None = None,
                     book_risk: Mapping[str, Any] | None = None,
                     sufficiency: Mapping[str, Any] | None = None, allocator: Mapping[str, Any] | None = None) -> dict[str, Any]:
    scan = dict(scan or {})
    records = [r for r in scan.get("records") or [] if isinstance(r, Mapping)]
    session = str((scan.get("provenance") or {}).get("market_session_date") or scan.get("as_of_session") or "")[:10]
    lane = lane if lane and str(lane.get("session") or "") == session else None      # never yesterday's order on today's scan
    top = build_top_five(records, capital=capital, exploration_risk_pct=exploration_risk_pct, lane=lane)
    fno = fno_view(directional, session_ready=session_ready)
    cards = top["cards"]
    used = len(list(exploration_used))
    verified = dict(lifecycle or {})
    return {
        "schema": SCHEMA, "session": session, "scanned_at": str(scan.get("scanned_at") or ""),
        "scan_available": bool(records) or bool(scan.get("coverage")),
        "live_trading": "LOCKED", "capital": capital,
        "day_state": "NOT READY" if not (records or scan.get("coverage")) else "NO TRADE" if not cards else top["mode"],
        "top_five": top if (records or scan.get("coverage")) else {
            **top, "mode": "NOT READY", "text": "No completed market scan yet. The desk fills in after today's data "
                                                "loads and the scan runs."},
        "horizons": {
            "INTRADAY": {"label": "Intraday", "cards": [r for r in fno["index"] if str(r.get("horizon") or "").upper() == "INTRADAY"],
                         "note": "Intraday candidates come from index F&O only; the equity scanner works on daily bars."},
            "SWING": {"label": "Swing · 1-5 sessions", "cards": [c for c in cards if c["horizon"] == "SWING"]},
            "POSITIONAL": {"label": "Positional · 5-20 sessions", "cards": [c for c in cards if c["horizon"] == "POSITIONAL"]},
        },
        "lanes": {
            VALIDATED: {"strategies": list(VALIDATED_STRATEGIES), "text": "Empty: no strategy has passed its registered test."},
            EXPLORATION: {"cap_per_day": int(exploration_cap), "used_today": used,
                          "remaining": max(0, int(exploration_cap) - used), "risk_pct": exploration_risk_pct,
                          "text": f"Up to {int(exploration_cap)} experimental paper trades a day across equities and index "
                                  "F&O. A cap, not a quota: fewer or none when fewer qualify."},
            SHADOW: {"text": "Tracked without capital."},
        },
        "funnel": dict(funnel or {}),
        "fno": fno,
        "lane_performance": list(performance),
        "scorecard": dict(scorecard or {}),
        "strategies": [{**s, "software": s.get("software") or "RAN ITS REGISTERED TEST" if s["lane"] == "REJECTED" else
                        verified.get(s["id"], verified.get("default", "NOT VERIFIED HERE"))} for s in STRATEGY_REGISTER],
        "lifecycle_verification": {k: verified.get(k) for k in ("run_at", "passed", "failed", "source") if k in verified},
        "learning_on_off": learning_on_off(adaptive),
        "book_risk": dict(book_risk or {"available": False}),
        "adaptive": dict(adaptive or {"available": False, "text": "Adaptive lane not collected."}),
        "intelligence_scorecard": dict(intelligence or {"available": False}),
        "data_sufficiency": dict(sufficiency or {"available": False}),
        "research_allocator": dict(allocator or {"available": False}),
        "overnight_research": dict(research or {"available": False, "text": "Not collected."}),
        "context_factors": context_factors(),
        "labels": {"states": list(STATES),
                   "probability": "Shown only with enough settled outcomes; scores and strategy agreement are never probabilities.",
                   "simulation": "Historical simulations are labelled HISTORICAL SIMULATION and never counted as observed paper trades."},
    }


def learning_on_off(adaptive: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Learning ON minus OFF on identical inputs: the forward record once it exists, with the replay beside it, never merged."""
    out = dict(LEARNING_ON_OFF)
    replay = (_read_json(RELEASE_REPORTS / "integrated_replay_summary.json", {}) or {}).get("adaptive_minus_benchmark")
    if replay:
        lo, hi = replay["mean"] - 1.96 * replay["se"], replay["mean"] + 1.96 * replay["se"]
        ok = lo > 0
        out.update({"status": "PASS" if ok else "FAIL", "on_minus_off_r": round(replay["mean"], 4), "ci95": [round(lo, 4), round(hi, 4)],
                    "evidence": "HISTORICAL SIMULATION", "source": "docs/research/alpha_release_2026-12/integrated_replay_summary.json",
                    "text": f"Learning ON minus OFF on identical inputs, {replay['days']} replayed sessions: {replay['mean']:+.3f}R per slot, "
                            f"95% range {lo:+.3f} to {hi:+.3f}. " + ("Learning improved the ranking in the replay." if ok else
                            "Not distinguishable from zero, so learning has not been shown to improve decisions.")})
    fwd = ((adaptive or {}).get("forward") or {}).get("adaptive_minus_benchmark") or {}
    if fwd.get("n"):
        out["forward"] = {"evidence": "FORWARD SHADOW", "sessions": fwd["n"], "on_minus_off_r": fwd.get("mean"),
                          "lower_95": fwd.get("lower"), "upper_95": fwd.get("upper")}
    else:
        out["forward"] = {"evidence": "FORWARD SHADOW", "sessions": 0, "text": "No forward session has settled yet."}
    return out


def overnight_research(root: str | Path | None, *, limit: int = 12) -> dict[str, Any]:
    """What the native research loop learned and refused most recently (its own append-only action journal)."""
    if not root:
        return {"available": False, "text": "Research journal not configured on this host (QT_NATIVE_LIFECYCLE_ROOT)."}
    rows = []
    try:                       # read the journal file directly: the desk must not import the research stack
        journal = Path(root) / "actions.jsonl"
        for line in journal.read_text(encoding="utf-8").splitlines() if journal.exists() else []:
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue                                # a torn last line is ignored
    except OSError as exc:
        return {"available": False, "text": f"Research journal unreadable: {type(exc).__name__}"}
    if not rows:
        return {"available": True, "events": [], "text": "The research loop has recorded no action yet."}
    keep = ("idea", "primitive", "mechanism", "reason", "confirmed", "verdict", "status", "prereg_id", "posterior")
    events = [{"at": str(r.get("at") or "")[:16], "kind": str(r.get("kind") or ""),
               **{k: r[k] for k in keep if r.get(k) is not None}} for r in rows[-limit:]][::-1]
    kinds = [e["kind"] for e in events]
    return {"available": True, "events": events, "total_actions": len(rows),
            "learned": sum(1 for k in kinds if k.startswith("LEARNED")),
            "refused": sum(1 for k in kinds if "REFUS" in k or "REJECT" in k),
            "text": f"Last {len(events)} of {len(rows)} research actions. No external AI model is involved."}


def context_factors() -> dict[str, Any]:
    """The recorded incremental-usefulness report of each context factor (scripts/factor_usefulness.py)."""
    data = _read_json(Path(__file__).resolve().parents[1] / "docs" / "research" / "factor_usefulness_2026-12.json", {})
    if not data:
        return {"available": False, "text": "No factor report recorded yet."}
    return {"available": True, **{k: data.get(k) for k in ("evidence_class", "window", "bonferroni_t", "decisions",
                                                           "factors", "unmeasured", "note")}}


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _book_risk(book: Mapping[str, Any], capital: float) -> dict[str, Any]:
    """Sector concentration of the equity paper book and the Greeks of open paper options. Display only."""
    from product import book_risk as BR
    out: dict[str, Any] = {"available": True}
    opens = book.get("open") if isinstance(book, Mapping) else None
    out["equity"] = BR.equity_concentration([p for p in (opens or []) if isinstance(p, Mapping)], capital=capital)
    try:
        from core.runtime_paths import logs_path
        from product.fo_paper_store import FoPaperStore
        positions: list[dict[str, Any]] = []
        if logs_path("product", "fo_paper.sqlite3").exists():
            with FoPaperStore(read_only=True) as store:
                positions = list(store.load_positions())
        out["options"] = BR.fno_greeks(positions, capital=capital, marks=BR.read_marks())
    except Exception as exc:
        out["options"] = {"available": False, "text": f"Option book unreadable ({type(exc).__name__}); Greeks not shown."}
    return out


def collect(*, scan: Mapping[str, Any] | None, funnel: Mapping[str, Any] | None = None,
            directional: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Gather the runtime state and build the desk. Each source fails closed to 'unavailable', never to a guess."""
    from core.runtime_paths import logs_dir, logs_path, runtime_root
    from product import selection_scorecard
    try:
        from risk.portfolio_risk import _capital
        capital = float(_capital())
    except Exception:
        capital = 0.0
    cap, used, risk = 0, [], 0.5
    try:
        from datetime import datetime, timedelta, timezone
        from product.paper_autopilot import _exploration_taken, exploration_max_per_day, exploration_risk_pct
        cap, risk = exploration_max_per_day(), exploration_risk_pct()
        used = _exploration_taken((datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).date().isoformat())
    except Exception:
        pass
    book = _read_json(logs_path("intelligence", "intel_book.json"), {}) or {}
    lanes: dict[str, str] = {}
    try:
        from product.paper_learning_loop import _read_jsonl, taken_path
        lanes = {str(r.get("paper_decision_id")): str(r.get("lane") or "") for r in _read_jsonl(taken_path())
                 if r.get("paper_decision_id")}
    except Exception:
        pass
    fno_closed: list[dict[str, Any]] = []
    try:
        from product.fo_paper_store import FoPaperStore
        with FoPaperStore(read_only=True) as store:
            fno_closed = store.load_trades(limit=5000)
    except Exception:
        pass
    futures_shadow: list[dict[str, Any]] = []
    try:
        from product.fo_futures_paper import load_book
        _fut = load_book()
        fno_closed = fno_closed + list(_fut["closed"])
        futures_shadow = list(_fut["shadow_closed"])
    except Exception:
        pass
    shadow: dict[str, Any] = {}
    try:
        from research import tom_shadow
        shadow = tom_shadow.summary()
    except Exception:
        pass
    gated: dict[str, Any] = {}
    try:
        from product.decision_funnel import matured_rejections
        gated = matured_rejections(logs_dir() / "signal_outcomes.db")
    except Exception:
        pass
    session_ready = False
    try:
        from product.operator_health import _broker_lane
        broker = _broker_lane()
        session_ready = (broker.get("auth_status") == "SESSION_VALID"
                         and broker.get("live_data_ready") is True and bool(broker.get("snapshot_id")))
    except Exception:
        pass
    session = str(((scan or {}).get("provenance") or {}).get("market_session_date") or (scan or {}).get("as_of_session") or "")[:10]
    lane, adaptive, intelligence, sufficiency, allocator = None, None, None, None, None
    try:
        from product.adaptive import service as adaptive_service
        lane = adaptive_service.lane_for(session) if session else None
        adaptive = adaptive_service.desk_summary(session)
    except Exception:
        pass
    try:
        from product import intelligence_scorecard
        intelligence = intelligence_scorecard.summary(adaptive=adaptive)
    except Exception:
        pass
    try:
        from data import sufficiency as data_sufficiency
        sufficiency = data_sufficiency.desk_view()
    except Exception:
        pass
    try:
        from research import allocator as research_allocator
        allocator = research_allocator.desk_view()
    except Exception:
        pass
    desk = build_daily_desk(
        lane=lane, adaptive=adaptive, intelligence=intelligence, sufficiency=sufficiency, allocator=allocator,
        book_risk=_book_risk(book, capital),
        scan=scan, funnel=funnel, directional=directional, capital=capital, exploration_cap=cap,
        exploration_used=used, exploration_risk_pct=risk, session_ready=session_ready,
        performance=lane_performance(equity_closed=[t for t in book.get("closed") or [] if isinstance(t, Mapping)],
                                     lane_by_decision=lanes, fno_closed=fno_closed, shadow=shadow, gated_shadow=gated,
                                     futures_shadow=futures_shadow),
        scorecard=selection_scorecard.summary(),
        research=overnight_research(__import__("os").environ.get("QT_NATIVE_LIFECYCLE_ROOT", "").strip()),
        lifecycle=_read_json(runtime_root() / "research" / "strategy_lifecycle_verification.json", {}))
    desk["data_quality"] = data_quality()
    try:
        from product import intelligence_brief, market_intelligence
        market = market_intelligence.report_cached()
        desk["market_intelligence"] = {k: market.get(k) for k in ("evidence", "available", "all_rejections", "by_reason_code",
                                                                  "by_restriction_class", "latest_session", "rules")}
        from product import execution_intelligence
        execution = execution_intelligence.decompose(list(fno_closed) + [
            {**t, "net_pnl": t.get("pnl"), "entry_price": t.get("entry_price"), "stop_price": t.get("stop_price"),
             "quantity": t.get("qty"), "exit_reason": t.get("exit_reason"), "opened_at": t.get("entry_date")}
            for t in book.get("closed") or [] if isinstance(t, Mapping)])
        desk["execution_intelligence"] = execution
        desk["intelligence_brief"] = intelligence_brief.build(execution=execution,
            adaptive=adaptive, market=market, research=desk.get("overnight_research"), allocator=allocator,
            sufficiency=sufficiency, learning_on_off=desk.get("learning_on_off"), selection=desk.get("scorecard"),
            closed_trades=[t for t in book.get("closed") or [] if isinstance(t, Mapping)], capital=capital)
    except Exception as exc:
        desk["intelligence_brief"] = {"available": False, "text": f"Intelligence brief unavailable ({type(exc).__name__})."}
    return desk


def data_quality() -> dict[str, Any]:
    """The history level behind today's desk (dual-stage EOD, owner directive 20 Dec 2026). Never raises.

    OFFICIAL / VENDOR_FINAL = confirmed closes (new paper entries allowed by this gate); VENDOR_PROVISIONAL =
    evening last-trade closes (rankings preliminary, new entries wait); anything else = UNAVAILABLE."""
    try:
        from data.bhavcopy_runtime import official_history_freshness
        f = official_history_freshness(require_store=False)
        level = str(f.get("level") or "UNAVAILABLE")
        return {"session": f.get("available_session"), "level": level, "confirmed": f.get("confirmed") is True,
                "current": f.get("current") is True,
                "ranking_stage": "PRELIMINARY" if level == "VENDOR_PROVISIONAL" else "CONFIRMED",
                "vendor_sessions": dict(f.get("vendor_sessions") or {})}
    except Exception as exc:
        return {"level": "UNAVAILABLE", "confirmed": False, "error": type(exc).__name__}


def on_scan(scan: Mapping[str, Any] | None, *, notifier: Any = None) -> dict[str, Any]:
    """After a completed scan: freeze the session's baskets once and send the top-five alert once. Never raises."""
    out: dict[str, Any] = {}
    try:
        from product.adaptive import service as adaptive_service
        out["adaptive"] = adaptive_service.on_scan(scan)            # ranks the cohort once; a failure leaves the fixed rule in control
    except Exception as exc:
        out["adaptive"] = {"frozen": False, "error": f"{type(exc).__name__}: {exc}"[:200]}
    try:            # opt-in participation governor (QT_PARTICIPATION_GOVERNOR=1); a no-op while the flag is off
        from product import participation
        if participation.enabled():
            out["participation"] = participation.on_scan(scan)
    except Exception as exc:
        out["participation"] = {"observed": False, "error": f"{type(exc).__name__}: {exc}"[:200]}
    try:
        from product import selection_scorecard
        desk = collect(scan=scan)
        out["freeze"] = selection_scorecard.freeze(desk["session"], desk["top_five"]["cards"],
                                                   [r for r in (scan or {}).get("records") or [] if isinstance(r, Mapping)],
                                                   scanned_at=desk["scanned_at"])
        if notifier is not None and hasattr(notifier, "notify_daily_desk"):
            out["telegram"] = notifier.notify_daily_desk(desk)
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return out


def on_close(*, notifier: Any = None, day_pnl: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """After settlement: settle the scorecard from official closes and send the day's P&L once. Never raises."""
    out: dict[str, Any] = {}
    try:
        from product.adaptive import service as adaptive_service
        out["adaptive"] = adaptive_service.on_close()               # settled cohorts teach the learners, in date order
        from product import intelligence_scorecard
        out["intelligence"] = intelligence_scorecard.record()
    except Exception as exc:
        out["adaptive"] = {"settled": 0, "error": f"{type(exc).__name__}: {exc}"[:200]}
    try:            # zero-trade days still teach: which subgroups of rejected names did better or worse (leads only)
        from core.atomic_io import atomic_write_json
        from core.runtime_paths import logs_dir
        from product import forward_evidence
        from research import subgroups
        found = subgroups.discover(forward_evidence.load_ledger())
        atomic_write_json(logs_dir() / "research" / "subgroups_latest.json", found)
        out["subgroups"] = {"evaluated": found.get("evaluated"), "leads": len(found.get("leads") or [])}
    except Exception as exc:
        out["subgroups"] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
    try:
        from product import selection_scorecard
        out["settle"] = selection_scorecard.settle_from_store()
        if notifier is not None and hasattr(notifier, "notify_daily_pnl"):
            out["telegram"] = notifier.notify_daily_pnl(day_pnl or daily_pnl())
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return out


def daily_pnl(day: str | None = None) -> dict[str, Any]:
    """Observed paper P&L realised on ``day`` (IST), equities and index F&O apart."""
    from datetime import datetime, timedelta, timezone
    from core.runtime_paths import logs_path
    day = day or (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).date().isoformat()
    book = _read_json(logs_path("intelligence", "intel_book.json"), {}) or {}
    eq = [t for t in book.get("closed") or [] if isinstance(t, Mapping) and str(t.get("exit_date") or "")[:10] == day]
    fno: list[dict[str, Any]] = []
    try:
        from product.fo_paper_store import FoPaperStore
        with FoPaperStore(read_only=True) as store:
            fno = [t for t in store.load_trades(limit=500) if str(t.get("settled_at") or "")[:10] == day]
    except Exception:
        pass
    try:
        from product.fo_futures_paper import load_book
        fno += [t for t in load_book()["closed"] if str(t.get("settled_at") or "")[:10] == day]
    except Exception:
        pass
    eq_pnl = sum(_f(t.get("pnl")) or 0.0 for t in eq)
    fno_pnl = sum(_f(t.get("net_pnl")) or 0.0 for t in fno)
    return {"day": day, "equity_closed": len(eq), "equity_pnl": round(eq_pnl, 2), "fno_closed": len(fno),
            "fno_pnl": round(fno_pnl, 2), "total_pnl": round(eq_pnl + fno_pnl, 2),
            "open_positions": len(book.get("open") or []), "evidence": "OBSERVED PAPER"}
