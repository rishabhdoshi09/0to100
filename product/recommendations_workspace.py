"""Reco-style recommendation desk — projections only, no new scans or scrapes.

Maps QuantTerm evidence into named research categories (Wealth Builders,
Super Trends, Momentum Breakouts, Recovery Setups) plus Active/Closed
lifecycle strips from long-term + signal-outcome trackers.

Productisation (Reco lesson, QuantTerm engine):
  complexity stays inside the scanner / EV / breadth / live-edge;
  the customer sees a decision card (entry, target, stop, why now,
  what changes our mind) with See Evidence for the machinery.

Honest rules:
  - Empty category → empty list (never fabricate picks)
  - Prices/upside from real entry/target/price fields only
  - CMP freshness tags come from live_technicals when available
  - Each scan symbol gets ONE primary category (no multi-bucket spam)
  - Expected payoff / Strong evidence require live sample size (≥30)
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from product.breakout_quality import MIN_VOLUME_RATIO, RSI_HARD, passes_volume_floor
from product.decision_card import (
    HORIZON_BY_CATEGORY,
    attach_live_ev,
    build_desk_context,
    decision_surface,
)
from product.radar_workspace import (
    enrich_long_term_row,
    enrich_scan_row,
    is_long_term_pick,
    is_sniper_breakout_candidate,
)
from product.reco_methods import (
    attach_method_scores,
    attach_research_overlays,
    sort_key as method_sort_key,
)
from product.reco_ensemble import (
    allows_buy,
    attach_expert_layer,
    confirm_finalists,
    ensemble_summary,
)
from core.runtime_paths import logs_dir

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = logs_dir() / "product" / "market_reports"

# Reco-Wealth analogues — QuantTerm evidence names (not a brand clone).
CATEGORIES: tuple[dict[str, str], ...] = (
    {
        "id": "wealth_builders",
        "label": "Wealth Builders",
        "blurb": "Long-term quality / GARP — compounders with ≥50% fundamental coverage. Ranked by independent evidence families, not SEPA alone.",
        "icon": "compound",
    },
    {
        "id": "super_trends",
        "label": "Super Trends",
        "blurb": "Momentum without chase — Buy needs two independent evidence families and a why-now. SEPA alone is not a Buy.",
        "icon": "trend",
    },
    {
        "id": "momentum_breakouts",
        "label": "Momentum Breakouts",
        "blurb": "Breakout quality plus a second evidence family (quality, sector, earnings, SEPA). Tape + RS + breakout count as one price/structure pair, not three.",
        "icon": "breakout",
    },
    {
        "id": "recovery_setups",
        "label": "Recovery Setups",
        "blurb": "True turnarounds only — double-bottom / accumulation (not coils), ranked by independent evidence families.",
        "icon": "recovery",
    },
    {
        "id": "pullback_entries",
        "label": "Pullback Entries",
        "blurb": "Leaders in an intact uptrend resting quietly at their 20/50-day average (RSI 35–55, volume drying up) — not extended charts.",
        "icon": "pullback",
    },
)

# True recovery = turnaround evidence. Coils (CUP_HANDLE / POCKET_PIVOT / NR7)
# are setups, not recoveries — they must NOT land here.
_RECOVERY_SIGNALS = frozenset({"DOUBLE_BOTTOM", "ACCUMULATION"})
_ACTIONABLE_MOMENTUM = frozenset({
    "strong_actionable", "steady_leadership", "improving",
})
_WEALTH_CLASSES = frozenset({
    "QUALITY_COMPOUNDER", "GARP_CANDIDATE", "QUALITY_BUT_EXPENSIVE",
})
# Soft RSI ceiling on the research desk (hard scanner blow-off stays 82).
_DESK_RSI_SOFT = 72.0
_BUCKET_CAP = 40


def _f(value: Any, default: float = 0.0) -> float:
    try:
        return float(value if value is not None else default)
    except (TypeError, ValueError):
        return float(default)


def _signals(row: Mapping[str, Any]) -> set[str]:
    return {str(x).upper() for x in (row.get("signals") or [])}


def risk_tier(row: Mapping[str, Any]) -> str:
    """Low / Medium / High from existing flags — never invented."""
    if bool(row.get("chase_risk")):
        return "High"
    label = str(row.get("risk_label") or "").lower()
    if "chase" in label or "avoid" in label or "high" in label:
        return "High"
    rsi = _f(row.get("rsi"))
    if rsi >= 75:
        return "High"
    if rsi >= 65 or "pullback" in label or "review" in label or "medium" in label:
        return "Medium"
    flags = row.get("risk_flags") or []
    if flags:
        return "Medium"
    return "Low"


def upside_metrics(row: Mapping[str, Any]) -> dict[str, float | None]:
    """% move from entry and remaining room to target — None when inputs missing."""
    price = _f(row.get("price"))
    entry = _f(row.get("entry") or row.get("entry_price"))
    target = _f(row.get("target") or row.get("target_price"))
    from_entry = None
    to_target = None
    if entry > 0 and price > 0:
        from_entry = round((price / entry - 1.0) * 100.0, 1)
    if target > 0 and price > 0:
        to_target = round((target / price - 1.0) * 100.0, 1)
    return {
        "upside_from_entry_pct": from_entry,
        "upside_to_target_pct": to_target,
        "entry": entry or None,
        "target": target or None,
        "cmp": price or None,
    }


def _known_volume_ratio(row: Mapping[str, Any]) -> float | None:
    """Positive volume_ratio only. Stored 0 / missing is unknown, not a reject."""
    raw = row.get("volume_ratio")
    if raw is None or raw == "":
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if value <= 0:
        return None
    return value


def _listing_volume_ok(row: Mapping[str, Any]) -> bool:
    """Known volume below the canonical paper floor rejects; unknown stays visible."""
    vol = _known_volume_ratio(row)
    if vol is None:
        return True
    return vol >= MIN_VOLUME_RATIO


def _home_breakout_visible(row: Mapping[str, Any]) -> bool:
    """Same breakout names Home already lists — not every Ready-to-trade momentum BUY."""
    if bool(row.get("chase_risk")):
        return False
    sigs = _signals(row)
    status = str(row.get("status") or "")
    grade = str(row.get("breakout_grade") or "").upper()
    if sigs & {"PRE_BREAKOUT", "BREAKOUT_52W", "BREAKOUT_RES"}:
        return True
    if status == "Watch for breakout":
        return True
    if grade in {"A", "B"}:
        return True
    return False


def _action_badge(row: Mapping[str, Any], *, category_id: str = "") -> str:
    cls = str(row.get("classification") or "")
    if category_id == "wealth_builders":
        if cls == "QUALITY_BUT_EXPENSIVE":
            return "Research"
        if cls in {"QUALITY_COMPOUNDER", "GARP_CANDIDATE"}:
            return "Hold / Research"
    verdict = str(row.get("verdict") or "").upper()
    status = str(row.get("status") or "")
    grade = str(row.get("breakout_grade") or "").upper()
    if category_id == "momentum_breakouts":
        # Tape (sniper/grade) can nominate; Buy still needs two independent families + why-now.
        if is_sniper_breakout_candidate(row) or grade in {"A", "B"}:
            if verdict in {"BUY", "STRONG BUY"} or status == "Ready to trade":
                return "Buy" if allows_buy(row) else "Watch"
        return "Watch"
    if verdict in {"BUY", "STRONG BUY"} or status == "Ready to trade":
        return "Buy" if allows_buy(row) else "Watch"
    if "breakout" in status.lower() or grade in {"A", "B"}:
        return "Watch"
    if cls in {"QUALITY_COMPOUNDER", "GARP_CANDIDATE"}:
        return "Hold / Research"
    return "Watch"


def card_from_row(
    row: Mapping[str, Any],
    *,
    category_id: str,
    category_label: str,
    qualify_reason: str = "",
    evidence_tags: Sequence[str] | None = None,
    market_ctx: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    scored = dict(row)
    if scored.get("methods") is None:
        scored = attach_method_scores(scored)
    if scored.get("experts") is None:
        scored = attach_expert_layer([scored])[0]
    ups = upside_metrics(scored)
    tags = [str(t) for t in (evidence_tags or []) if t]
    for fam in scored.get("families") or []:
        if fam.get("status") == "pass" and fam.get("label"):
            tags.append(str(fam["label"]))
    tags = list(dict.fromkeys(tags))
    reason = qualify_reason or str(scored.get("reason") or "")
    thesis = str(scored.get("primary_thesis") or "")
    confirms = int(scored.get("family_confirms") or scored.get("method_confirms") or 0)
    if thesis:
        extra = f"{thesis} · {confirms} evidence families"
        reason = f"{reason} · {extra}" if reason else extra
    elif confirms:
        line = str(scored.get("family_line") or scored.get("method_line") or "")
        extra = f"{confirms} evidence families: {line}" if line else f"{confirms} evidence families"
        reason = f"{reason} · {extra}" if reason else extra
    badge = _action_badge(scored, category_id=category_id)
    surface = decision_surface(
        scored,
        category_id=category_id,
        action_badge=badge,
        qualify_reason=reason,
        evidence_tags=tags,
        market_ctx=market_ctx,
    )
    why = list(scored.get("ensemble_why_now") or []) + list(surface.get("why_now") or [])
    why = list(dict.fromkeys(why))[:5]
    surface["why_now"] = why
    horizon = str(scored.get("thesis_horizon_label") or surface.get("horizon") or "")
    if scored.get("thesis_horizon"):
        surface["horizon"] = (
            f"{scored.get('thesis_horizon')} · {scored.get('thesis_horizon_label')}"
        )
    card = {
        "symbol": str(scored.get("symbol") or "").upper(),
        "company": str(scored.get("company") or scored.get("symbol") or ""),
        "category_id": category_id,
        "category_label": category_label,
        "action_badge": badge,
        "risk_tier": risk_tier(scored),
        "risk_label": str(scored.get("risk_label") or risk_tier(scored)),
        "setup_label": str(scored.get("setup_label") or scored.get("status") or scored.get("classification") or ""),
        "sector": str(scored.get("sector") or "—"),
        "score": _f(scored.get("score") or scored.get("combined_score")),
        "rsi": _f(scored.get("rsi")) or None,
        "volume_ratio": _f(scored.get("volume_ratio")) or None,
        "price_tag": str(scored.get("price_tag") or ""),
        "tech_source": str(scored.get("tech_source") or ""),
        "reason": reason,
        "qualify_reason": reason,
        "evidence_tags": tags,
        "signals": sorted(_signals(scored)),
        "lifecycle": "active",
        "methods": list(scored.get("methods") or []),
        "method_confirms": confirms,
        "method_fails": int(scored.get("family_fails") or scored.get("method_fails") or 0),
        "quality_score": scored.get("quality_score"),
        "method_line": str(scored.get("family_line") or scored.get("method_line") or ""),
        "experts": list(scored.get("experts") or []),
        "families": list(scored.get("families") or []),
        "family_confirms": confirms,
        "primary_thesis": thesis,
        "reco_tier": scored.get("reco_tier") or "watch",
        "reco_tier_label": scored.get("reco_tier_label") or "Watch",
        "entry_state": scored.get("entry_state") or "watch",
        # Scanner evidence gate (Invariant 6). Without these the card could not
        # show that a technically-ready setup was withheld for lack of a proven
        # edge, and the paper learning lane could never explore one (it saw
        # 94 cards and took nothing on 2026-11-16).
        "edge_gated": bool(scored.get("edge_gated")),
        "edge_r": scored.get("edge_r"),
        "edge_lower_r": scored.get("edge_lower_r"),
        "edge_source": str(scored.get("edge_source") or ""),
        "chase_risk": bool(scored.get("chase_risk")),
        "stock_quality": scored.get("stock_quality") or "Unmeasured",
        "timing": scored.get("timing") or "Not ready",
        "conflicts": list(scored.get("conflicts") or []),
        "leads": dict(scored["leads"]) if isinstance(scored.get("leads"), Mapping) else None,
        "deep_confirm": bool(scored.get("deep_confirm")),
        "fundamental_confirmation": scored.get("fundamental_confirmation"),
        "research_decision_coverage": scored.get("research_decision_coverage"),
        "research_quality_label": scored.get("research_quality_label"),
        "sector_leadership_score": scored.get("sector_leadership_score"),
        "sector_leadership_label": scored.get("sector_leadership_label") or "",
        "sector_breadth": scored.get("sector_breadth") or "",
        "sector_momentum": scored.get("sector_momentum") or "",
        "methods_supporting": [m.get("label") for m in (scored.get("methods") or []) if isinstance(m, Mapping) and m.get("status") == "pass"],
        "methods_disagreeing": [m.get("label") for m in (scored.get("methods") or []) if isinstance(m, Mapping) and m.get("status") == "fail"],
        **ups,
        **surface,
        "horizon": surface.get("horizon") or horizon,
    }
    _attach_trade_evidence(card, scored)
    return _attach_key_points(card, row=scored)


def _attach_trade_evidence(card: dict[str, Any], scored: Mapping[str, Any]) -> None:
    """Per-trade win probability inputs/estimate and an evidence-based stop plan.

    The historical-replay part of the win probability is joined at serve time
    (product.recommendations_liveness) from the discovery board, which is
    built after the cards. Never raises: a card without a plan is still a card.
    """
    live = {k: scored.get(k) for k in ("p_win", "ev_n", "ev_n_eff", "ev_last_outcome", "ev_stale")}
    card["win_inputs"] = {k: v for k, v in live.items() if v is not None}
    try:
        from product.win_probability import estimate_win_probability

        card["win_probability"] = estimate_win_probability(live=card["win_inputs"])
    except Exception:
        card["win_probability"] = None
    entry = _f(card.get("entry") or scored.get("entry"))
    if entry:
        from core.evaluation_spec import HORIZON_SESSIONS

        stop = _f(card.get("stop"))
        target = _f(card.get("target"))
        if 0 < stop < entry < target:
            card["holding_limit_sessions"] = HORIZON_SESSIONS
        try:
            from product.stop_engine import stop_plan

            card["stop_plan"] = stop_plan(card.get("symbol") or "", entry,
                                          _f(card.get("stop") or scored.get("stop")))
        except Exception:
            card["stop_plan"] = None


def _trend_structure_ok(row: Mapping[str, Any]) -> bool:
    """Pass when above a key SMA, or SMA unknown (don't invent a fail)."""
    above50 = row.get("above_sma50")
    above200 = row.get("above_sma200")
    if above50 is False and above200 is False:
        return False
    return True


def _is_momentum_breakout(row: Mapping[str, Any]) -> tuple[bool, str, list[str]]:
    """Sniper / graded Buy, or Home-visible breakout Watch. Unknown volume does not hide."""
    if bool(row.get("chase_risk")):
        return False, "", []
    rsi_raw = row.get("rsi")
    if rsi_raw not in (None, ""):
        try:
            if float(rsi_raw) > RSI_HARD:
                return False, "", []
        except (TypeError, ValueError):
            pass
    if not _listing_volume_ok(row):
        return False, "", []
    grade = str(row.get("breakout_grade") or "").upper()
    sniper = is_sniper_breakout_candidate(row)
    visible = _home_breakout_visible(row)
    if not sniper and grade not in {"A", "B"} and not visible:
        return False, "", []
    state = str(row.get("breakout_state") or "")
    sigs = _signals(row)
    status = str(row.get("status") or "")
    cats = {str(c) for c in (row.get("categories") or [])}
    is_pre = (
        "PreBreakout" in cats
        or "PRE_BREAKOUT" in sigs
        or status == "Watch for breakout"
    )
    try:
        dist = float(row.get("pivot_distance_pct")) if row.get("pivot_distance_pct") is not None else None
    except (TypeError, ValueError):
        dist = None
    near_pivot = bool(is_pre and dist is not None and 0.0 <= dist <= 2.5)
    structure_ok = (
        state in {"near_breakout", "confirmed_breakout", "breakout_under_observation"}
        or grade in {"A", "B"}
        or near_pivot
        or bool(sigs & {"PRE_BREAKOUT", "BREAKOUT_52W", "BREAKOUT_RES"})
        or visible
    )
    # Reject ghost sniper hits with no breakout structure (state=not_in_breakout_lane).
    if not structure_ok:
        return False, "", []
    tags = sorted(sigs & {
        "PRE_BREAKOUT", "BREAKOUT_52W", "BREAKOUT_RES", "GOLDEN_CROSS", "VOL_SQUEEZE",
    })
    if grade:
        tags = [f"grade_{grade}"] + tags
    display_state = state
    if (not display_state or display_state == "not_in_breakout_lane") and near_pivot:
        display_state = "near_breakout"
    if (not display_state or display_state == "not_in_breakout_lane") and visible:
        display_state = "breakout_under_observation"
    if display_state and display_state != "not_in_breakout_lane":
        tags.append(display_state)
    vol = _known_volume_ratio(row)
    vol_bit = f" · vol {vol:.1f}×" if vol is not None else " · volume not on file"
    if sniper or grade in {"A", "B"}:
        why = (
            f"Sniper breakout{vol_bit}"
            + (f" · grade {grade}" if grade else "")
            + (
                f" · {display_state.replace('_', ' ')}"
                if display_state and display_state != "not_in_breakout_lane"
                else ""
            )
        )
    else:
        why = (
            f"Breakout on last scan{vol_bit} — Watch until sniper/grade confirms"
            + (
                f" · {display_state.replace('_', ' ')}"
                if display_state and display_state != "not_in_breakout_lane"
                else ""
            )
        )
    return True, why, tags


def _is_recovery(row: Mapping[str, Any]) -> tuple[bool, str, list[str]]:
    """Double-bottom / accumulation only — coils are not recoveries."""
    if bool(row.get("chase_risk")):
        return False, "", []
    sigs = _signals(row)
    hits = sorted(sigs & _RECOVERY_SIGNALS)
    if not hits:
        return False, "", []
    rsi = _f(row.get("rsi"))
    if rsi > _DESK_RSI_SOFT:
        return False, "", []
    if str(row.get("verdict") or "").upper() == "AVOID":
        return False, "", []
    # Confirmed breakout already fired → not a recovery base anymore.
    if str(row.get("breakout_grade") or "").upper() in {"A", "B"}:
        return False, "", []
    if str(row.get("breakout_state") or "") == "confirmed_breakout":
        return False, "", []
    why = "Recovery · " + " + ".join(h.replace("_", " ").title() for h in hits)
    return True, why, hits


def _is_super_trend(row: Mapping[str, Any]) -> tuple[bool, str, list[str]]:
    """Momentum leadership without chase / extension."""
    if bool(row.get("chase_risk")):
        return False, "", []
    if str(row.get("verdict") or "").upper() == "AVOID":
        return False, "", []
    rsi = _f(row.get("rsi"))
    if rsi > _DESK_RSI_SOFT:
        return False, "", []
    if not _trend_structure_ok(row):
        return False, "", []
    sigs = _signals(row)
    state = str(row.get("momentum_state") or "")
    has_mom_signal = "MOMENTUM" in sigs or "GOLDEN_CROSS" in sigs
    has_mom_state = state in _ACTIONABLE_MOMENTUM
    if not (has_mom_signal or has_mom_state):
        return False, "", []
    # Require real thrust — score alone used to spam mediocre names.
    score = _f(row.get("score"))
    mom5_raw = row.get("momentum_5d")
    mom5 = _f(mom5_raw) if mom5_raw is not None else None
    if mom5 is not None and mom5 < 0:
        return False, "", []  # Super Trends = rising leadership, not fading prints
    mom5_v = float(mom5 or 0.0)
    if score < 55 and mom5_v < 2.0 and state not in {"strong_actionable", "steady_leadership"}:
        return False, "", []
    if _f(row.get("volume_ratio")) > 0 and not passes_volume_floor(row):
        return False, "", []
    tags: list[str] = []
    if "MOMENTUM" in sigs:
        tags.append("MOMENTUM")
    if "GOLDEN_CROSS" in sigs:
        tags.append("GOLDEN_CROSS")
    if state and state != "not_momentum":
        tags.append(state)
    why = (
        f"Trend momentum · score {score:.0f}"
        + (f" · 5d {mom5_v:+.1f}%" if mom5 is not None else "")
        + (f" · {state.replace('_', ' ')}" if state in _ACTIONABLE_MOMENTUM else "")
    )
    return True, why, tags


def _wealth_qualify(row: Mapping[str, Any]) -> tuple[bool, str, list[str]]:
    if not is_long_term_pick(row):
        return False, "", []
    cls = str(row.get("classification") or "")
    cov = _f(row.get("fundamental_coverage"))
    tags = [cls, f"coverage_{cov:.0%}"]
    if cls == "QUALITY_BUT_EXPENSIVE":
        why = f"Quality but expensive · fund coverage {cov:.0%}"
    elif cls == "GARP_CANDIDATE":
        why = f"GARP candidate · fund coverage {cov:.0%}"
    else:
        why = f"Quality compounder · fund coverage {cov:.0%}"
    factors = [str(x) for x in (row.get("quality_factors") or [])[:2] if x]
    if factors:
        why = why + " · " + ", ".join(factors)
        tags.extend(factors)
    return True, why, tags


def primary_scan_category(row: Mapping[str, Any]) -> tuple[str, str, list[str]] | None:
    """Exclusive primary bucket for a scan row.

    Priority: Momentum Breakouts → Recovery → Super Trends.
    A symbol never appears in two scan categories.
    """
    ok, why, tags = _is_momentum_breakout(row)
    if ok:
        return "momentum_breakouts", why, tags
    ok, why, tags = _is_recovery(row)
    if ok:
        return "recovery_setups", why, tags
    ok, why, tags = _is_super_trend(row)
    if ok:
        return "super_trends", why, tags
    return None


def _pullback_cards(scan: Mapping[str, Any], buckets: Mapping[str, Any], *, scanned_at: str,
                   market_ctx: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Cards for scan/pullback_scanner rows a symbol not already shown elsewhere."""
    shown = {str(c.get("symbol") or "").upper() for cards in buckets.values() for c in (cards or [])}
    cards: list[dict[str, Any]] = []
    for raw in scan.get("pullback_candidates") or []:
        if not isinstance(raw, Mapping) or str(raw.get("symbol") or "").upper() in shown:
            continue
        try:
            row = enrich_scan_row(dict(raw), scanned_at=scanned_at)
            card = card_from_row(
                row, category_id="pullback_entries", category_label="Pullback Entries",
                qualify_reason=str(raw.get("why") or raw.get("setup") or ""),
                evidence_tags=["Pullback to support"], market_ctx=market_ctx,
            )
        except Exception:
            continue
        if raw.get("stop_plan") and not card.get("stop_plan"):
            card["stop_plan"] = raw.get("stop_plan")
        cards.append(card)
    return cards[:_BUCKET_CAP]


def _buy_admission(scan: Mapping[str, Any], *, point_in_time: bool) -> dict[str, Any]:
    from product.buy_admission import from_scan_payload
    try:
        if not scan:
            return from_scan_payload({}, scan_current=False)
        current = str(scan.get("records_status") or "") != "PRIOR_DAY_SNAPSHOT"
        return from_scan_payload(dict(scan), scan_current=current or point_in_time)
    except Exception:
        return from_scan_payload({}, scan_current=False)


def _empty_detail_for(
    category_id: str,
    *,
    cards: Sequence[Mapping[str, Any]],
    lt_rows: Sequence[Mapping[str, Any]],
    scan_rows: Sequence[Mapping[str, Any]],
) -> str:
    if cards:
        return ""
    if category_id == "pullback_entries":
        return ("No leader is resting at support right now (needs an intact uptrend, a quiet "
                "1–8% dip to the 20/50-DMA, RSI 35–55 and volume drying up).")
    if category_id == "wealth_builders":
        if not lt_rows:
            return "No long-term shortlist on file — run a long-term scan with fundamentals."
        needs = sum(
            1 for r in lt_rows
            if str(r.get("classification") or "") == "NEEDS_FUNDAMENTALS"
        )
        thin = sum(
            1 for r in lt_rows
            if str(r.get("classification") or "") in _WEALTH_CLASSES
            and _f(r.get("fundamental_coverage")) < 0.50
        )
        if needs == len(lt_rows):
            return (
                f"Long-term shortlist has {needs} name(s) but all are NEEDS_FUNDAMENTALS "
                "(coverage <50%). Refresh fundamentals, then re-run long-term scan."
            )
        if thin:
            return (
                "Quality classes present but fundamental coverage is below 50% — "
                "Wealth Builders stay empty until coverage is readable."
            )
        return (
            "No QUALITY_COMPOUNDER / GARP / QUALITY_BUT_EXPENSIVE with ≥50% coverage "
            "in the current long-term shortlist."
        )
    if category_id == "momentum_breakouts":
        return (
            "No BREAKOUT_52W / BREAKOUT_RES / PRE_BREAKOUT names (and no sniper/graded "
            f"breakouts) in this scan ({len(scan_rows)} rows). Known volume below 0.7× is "
            "excluded; missing volume is not treated as a fail."
        )
    if category_id == "recovery_setups":
        return (
            "No double-bottom / accumulation recoveries (coils like cup-handle / "
            "pocket-pivot / NR7 are excluded on purpose)."
        )
    if category_id == "super_trends":
        return (
            "No non-chase momentum leadership (MOMENTUM / actionable RS) above trend "
            "structure in this scan."
        )
    return "No matching setups in the current scan / long-term shortlist."


def _key_points_for_card(symbol: str, seeds: Sequence[str] | None = None) -> list[str]:
    """Plain-language points shown next to the stock — never invented prints."""
    points: list[str] = []
    seen: set[str] = set()

    def add(text: str) -> None:
        line = " ".join(str(text or "").split())
        if not line or line.lower() in seen:
            return
        seen.add(line.lower())
        points.append(line)

    for item in seeds or []:
        add(str(item))
    try:
        from product.desk_note import MIX_SHIFT_DESKS
        frame = next(
            (f for f in MIX_SHIFT_DESKS if str(f.get("symbol") or "").upper() == symbol.upper()),
            None,
        )
    except Exception:
        frame = None
    if frame:
        add(str(frame.get("lens") or ""))
        for watch in list(frame.get("watch") or [])[:2]:
            add(str(watch))
    return points[:6]


def _attach_key_points(card: dict[str, Any], *, row: Mapping[str, Any] | None = None) -> dict[str, Any]:
    seeds = list(card.get("why_now") or [])
    reason = str(card.get("reason") or "").strip()
    if reason:
        seeds.append(reason)
    card["key_points"] = _key_points_for_card(str(card.get("symbol") or ""), seeds)
    try:
        from product.case_memory import attach_case
        attach_case(card, row=row)
    except Exception:
        card.setdefault("case", {
            "n_similar": 0,
            "proven": False,
            "verdict": "unmeasured",
            "memory_line": "Case memory is unavailable on this snapshot.",
            "places_orders": False,
        })
    return card


def _empty_decision_fields(action_badge: str, category_id: str) -> dict[str, Any]:
    """Lifecycle rows still render on the Reco card without inventing prices/EV."""
    return {
        "stop": None,
        "buy_zone_low": None,
        "buy_zone_high": None,
        "horizon": HORIZON_BY_CATEGORY.get(category_id, ""),
        "opportunity_label": (
            "TRACKED" if action_badge in {"Tracked", "Open"}
            else "CLOSED" if action_badge in {"Closed", "Win", "Loss", "Void"}
            else "WATCH"
        ),
        "expected_payoff": "Unproven",
        "expected_payoff_detail": "Lifecycle row — expected payoff is not restated here.",
        "evidence": "Thin",
        "strategy_health": "Unmeasured",
        "strategy_health_detail": "",
        "market_support": "Unmeasured",
        "market_support_detail": "",
        "why_now": [],
        "key_points": [],
        "what_changes_mind": [],
        "next_step": "Open the deeper research for the live plan.",
        "evidence_panel": {
            "sample_size": None,
            "ev_pct": None,
            "ev_lb_pct": None,
            "p_win": None,
            "confidence": None,
            "score": None,
            "rsi": None,
            "volume_ratio": None,
            "signals": [],
            "price_tag": "",
            "tech_source": "",
            "fundamental_coverage": None,
            "provenance": "Long-term / signal-outcome tracker — not a fresh scan card.",
        },
    }


def _paint_deep_confirm(
    buckets: Mapping[str, list[dict[str, Any]]],
    *,
    scan_payload: Mapping[str, Any] | None,
    long_term_payload: Mapping[str, Any] | None,
) -> dict[str, list[dict[str, Any]]]:
    combined: list[dict[str, Any]] = []
    for cards in buckets.values():
        combined.extend(cards)
    painted = confirm_finalists(
        combined, scan_payload=scan_payload, long_term_payload=long_term_payload, limit=8,
    )
    by_key = {
        (c.get("symbol"), c.get("category_id"), c.get("setup_label")): c
        for c in painted
    }
    out: dict[str, list[dict[str, Any]]] = {}
    for cat_id, cards in buckets.items():
        out[cat_id] = [
            by_key.get((c.get("symbol"), c.get("category_id"), c.get("setup_label")), c)
            for c in cards
        ]
    return out


def _bucket_rows(
    scan_rows: Sequence[Mapping[str, Any]],
    lt_rows: Sequence[Mapping[str, Any]],
    market_ctx: Mapping[str, Any] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    wealth: list[dict[str, Any]] = []
    for r in lt_rows:
        ok, why, tags = _wealth_qualify(r)
        if not ok:
            continue
        wealth.append(card_from_row(
            r,
            category_id="wealth_builders",
            category_label="Wealth Builders",
            qualify_reason=why,
            evidence_tags=tags,
            market_ctx=market_ctx,
        ))
    wealth.sort(key=lambda c: (
        0 if "COMPOUNDER" in str(c.get("setup_label") or "") else
        1 if "GARP" in str(c.get("setup_label") or "") else 2,
        *method_sort_key(c),
    ))

    trends: list[dict[str, Any]] = []
    breakouts: list[dict[str, Any]] = []
    recovery: list[dict[str, Any]] = []
    labels = {m["id"]: m["label"] for m in CATEGORIES}

    for r in scan_rows:
        assigned = primary_scan_category(r)
        if not assigned:
            continue
        cat_id, why, tags = assigned
        card = card_from_row(
            r,
            category_id=cat_id,
            category_label=labels[cat_id],
            qualify_reason=why,
            evidence_tags=tags,
            market_ctx=market_ctx,
        )
        if cat_id == "momentum_breakouts":
            breakouts.append(card)
        elif cat_id == "recovery_setups":
            recovery.append(card)
        else:
            trends.append(card)

    trends.sort(key=method_sort_key)
    breakouts.sort(key=method_sort_key)
    recovery.sort(key=lambda c: (
        0 if "DOUBLE_BOTTOM" in (c.get("evidence_tags") or []) else 1,
        *method_sort_key(c),
    ))
    return {
        "wealth_builders": wealth[:_BUCKET_CAP],
        "super_trends": trends[:_BUCKET_CAP],
        "momentum_breakouts": breakouts[:_BUCKET_CAP],
        "recovery_setups": recovery[:_BUCKET_CAP],
    }


def _tracker_lifecycle() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    active: list[dict[str, Any]] = []
    closed: list[dict[str, Any]] = []
    try:
        from core.long_term_tracker import active_picks, exited_picks
        for p in active_picks():
            price = _f(p.get("last_price") or p.get("entry_price"))
            entry = _f(p.get("entry_price"))
            card = {
                "symbol": str(p.get("symbol") or "").upper(),
                "company": str(p.get("symbol") or ""),
                "category_id": "wealth_builders",
                "category_label": "Wealth Builders",
                "action_badge": "Tracked",
                "risk_tier": "Medium",
                "risk_label": "Long-term tracked",
                "setup_label": "ACTIVE long-term pick",
                "sector": "—",
                "score": _f(p.get("score")),
                "lifecycle": "active",
                "source": "long_term_tracker",
                "cmp": price or None,
                "entry": entry or None,
                "target": None,
                "upside_from_entry_pct": (
                    round((price / entry - 1.0) * 100.0, 1) if entry > 0 and price > 0 else None
                ),
                "upside_to_target_pct": None,
                "reason": str(p.get("thesis") or "")[:160],
                "signals": [],
                **_empty_decision_fields("Tracked", "wealth_builders"),
            }
            active.append(_attach_key_points(card))
        for p in exited_picks(limit=40):
            entry = _f(p.get("entry_price"))
            exit_px = _f(p.get("exit_price") or p.get("last_price"))
            closed.append(_attach_key_points({
                "symbol": str(p.get("symbol") or "").upper(),
                "company": str(p.get("symbol") or ""),
                "category_id": "wealth_builders",
                "category_label": "Wealth Builders",
                "action_badge": "Closed",
                "risk_tier": "—",
                "risk_label": "Exited",
                "setup_label": "EXITED long-term pick",
                "sector": "—",
                "score": _f(p.get("score")),
                "lifecycle": "closed",
                "source": "long_term_tracker",
                "cmp": exit_px or None,
                "entry": entry or None,
                "target": None,
                "upside_from_entry_pct": _f(p.get("return_pct")) if p.get("return_pct") is not None else (
                    round((exit_px / entry - 1.0) * 100.0, 1) if entry > 0 and exit_px > 0 else None
                ),
                "upside_to_target_pct": None,
                "reason": str(p.get("exit_reason") or p.get("thesis") or "")[:160],
                **_empty_decision_fields("Closed", "wealth_builders"),
            }))
    except Exception:
        pass

    try:
        from core.signal_outcome_tracker import get_recent_signals
        for s in get_recent_signals(limit=80):
            worked = s.get("worked")
            entry = _f(s.get("entry_price"))
            target = _f(s.get("target_price"))
            outcome_px = _f(s.get("outcome_price"))
            base = {
                "symbol": str(s.get("symbol") or "").upper(),
                "company": str(s.get("symbol") or ""),
                "category_id": "momentum_breakouts",
                "category_label": "Momentum Breakouts",
                "risk_tier": "Medium",
                "risk_label": str(s.get("signal_type") or "signal"),
                "setup_label": str(s.get("signal_type") or "Signal"),
                "sector": "—",
                "score": 0.0,
                "source": "signal_outcome_tracker",
                "entry": entry or None,
                "target": target or None,
                "reason": f"Logged {s.get('logged_at') or ''}".strip(),
                "signals": [str(s.get("signal_type") or "").upper()] if s.get("signal_type") else [],
                **_empty_decision_fields("Open", "momentum_breakouts"),
            }
            if worked is None:
                active.append(_attach_key_points({
                    **base,
                    "action_badge": "Open",
                    "lifecycle": "active",
                    "cmp": entry or None,
                    "upside_from_entry_pct": None,
                    "upside_to_target_pct": (
                        round((target / entry - 1.0) * 100.0, 1) if entry > 0 and target > 0 else None
                    ),
                }))
            else:
                closed.append(_attach_key_points({
                    **base,
                    "action_badge": "Win" if worked == 1 else ("Void" if worked == -1 else "Loss"),
                    "lifecycle": "closed",
                    "cmp": outcome_px or None,
                    "upside_from_entry_pct": (
                        round(_f(s.get("outcome_pct")), 1) if s.get("outcome_pct") is not None else None
                    ),
                    "upside_to_target_pct": None,
                    **_empty_decision_fields(
                        "Win" if worked == 1 else ("Void" if worked == -1 else "Loss"),
                        "momentum_breakouts",
                    ),
                }))
    except Exception:
        pass

    active.sort(key=lambda c: (c.get("symbol") or ""))
    closed.sort(key=lambda c: (c.get("symbol") or ""))
    return active, closed


def build_recommendations_workspace(
    *,
    scan_payload: Mapping[str, Any] | None = None,
    long_term_payload: Mapping[str, Any] | None = None,
    refresh_technicals: bool = False,
    settle_cases: bool = False,
    deep_confirm: bool = False,
    persist_ledger: bool = False,
    point_in_time: bool = False,
    as_of: str = "",
) -> dict[str, Any]:
    """Project recommendation categories + lifecycle from persisted product state.

    Page-open defaults skip live technical refresh and case settlement so the
    desk reads the last scan instead of recomputing hundreds of rows.

    ``point_in_time=True`` keeps the same category/ensemble path but refuses
    live CMP, live EV, current research overlays, and today's tracker state.
    Those lanes are marked degraded instead of filled from later evidence.
    """
    scan = dict(scan_payload or {})
    if not point_in_time and scan:
        # An in-memory payload gets the same evidence binding load_scan() applies.
        from product.scan_store import bind_evidence
        scan = bind_evidence({**scan, "records": [dict(r) for r in (scan.get("records") or [])
                                                    if isinstance(r, Mapping)]})
    lt = dict(long_term_payload or {})
    scan_at = str(scan.get("scanned_at") or as_of or "")
    lt_at = str(lt.get("scanned_at") or "")
    pit_degraded: list[str] = []

    scan_rows = [enrich_scan_row(dict(r), scanned_at=scan_at) for r in (scan.get("records") or [])]
    lt_rows = [enrich_long_term_row(dict(r), scanned_at=lt_at) for r in (lt.get("records") or [])]

    if point_in_time:
        refresh_technicals = False
        settle_cases = False
        deep_confirm = False
        persist_ledger = False

    if refresh_technicals and (scan_rows or lt_rows):
        try:
            from product.live_technicals import refresh_rows_technicals
            # Latest CMP / RSI / entry / target for every row we will show.
            # Store-local after one live overlay — no per-symbol scrapes.
            scan_rows = refresh_rows_technicals(scan_rows, bulk_overlay=True)
            if lt_rows:
                lt_rows = refresh_rows_technicals(lt_rows, bulk_overlay=False)
        except Exception:
            pass

    if point_in_time:
        pit_degraded.extend([
            "live_technicals skipped — current CMP would leak later prices",
            "live EV skipped — expectancy tables are not point-in-time",
            "research overlays skipped — saved overlays may be newer than as_of",
            "tracker lifecycle skipped — Active/Closed is today's book",
        ])
    else:
        try:
            from product.live_technicals import apply_current_trade_levels
            for row in (*scan_rows, *lt_rows):
                if _f(row.get("price") or row.get("cmp")) > 0:
                    apply_current_trade_levels(row, None)
        except Exception:
            pass

        attach_live_ev(scan_rows)
        scan_rows, lt_rows = attach_research_overlays(
            scan_rows, lt_rows, scanned_at=scan_at,
        )
    if settle_cases:
        try:
            from product.case_memory import settle_due_cases
            settle_due_cases()
        except Exception:
            pass
    desk = build_desk_context(scan_rows)
    buckets = _bucket_rows(scan_rows, lt_rows, market_ctx=desk)
    buckets["pullback_entries"] = _pullback_cards(scan, buckets, scanned_at=scan_at, market_ctx=desk)
    if deep_confirm:
        buckets = _paint_deep_confirm(
            buckets, scan_payload=scan, long_term_payload=lt,
        )
    active, closed = ([], []) if point_in_time else _tracker_lifecycle()

    categories = []
    assigned = 0
    all_cards: list[dict[str, Any]] = []
    for meta in CATEGORIES:
        cards = list(buckets.get(meta["id"]) or [])
        assigned += len(cards)
        all_cards.extend(cards)
        categories.append({
            **meta,
            "count": len(cards),
            "cards": cards,
            "empty_detail": _empty_detail_for(
                meta["id"], cards=cards, lt_rows=lt_rows, scan_rows=scan_rows,
            ),
        })

    ensemble = ensemble_summary(all_cards)
    if persist_ledger:
        try:
            from product.reco_ledger import append_recommendations
            append_recommendations(all_cards, scan_scanned_at=scan_at)
        except Exception:
            pass

    cmp_note = (
        "CMP is the latest official NSE bar (Kite overlay when the market is open; "
        "otherwise last EOD). Entry, stop and target are shown only when the scan "
        "already stored them — this desk does not invent 5%/10% plans. "
        "Each scan symbol maps to one primary category (breakout → recovery → trend). "
        "Buy requires two independent evidence families (price leadership, structure, "
        "quality, earnings change, sector, participation, catalyst), a why-now, and a "
        "ready non-extended entry. SEPA alone is not a Buy. Correlated tape / RS / "
        "momentum count as one Price Leadership family. Missing stays unknown."
    )
    if str(scan.get("records_status") or "") == "PRIOR_DAY_SNAPSHOT":
        cmp_note = "Scan file is a PRIOR-DAY SNAPSHOT — run a fresh market scan before acting. " + cmp_note

    generated_at = (
        f"{as_of}T15:30:00+05:30" if point_in_time and len(str(as_of)) == 10
        else datetime.now(timezone.utc).isoformat()
    )
    return {
        "schema_version": 4,
        "generated_at": generated_at,
        "point_in_time": bool(point_in_time),
        "pit_as_of": str(as_of or scan.get("as_of_session") or "")[:10],
        "pit_degraded": pit_degraded,
        "scan_scanned_at": scan_at,
        "long_term_scanned_at": lt_at,
        "records_status": str(scan.get("records_status") or ""),
        "same_ist_day": bool(scan.get("same_ist_day")),
        # Why there is (or is not) a BUY: not current / evidence unavailable /
        # no proven edge / no setup (product.buy_admission, the same as Home and Telegram).
        "buy_admission": _buy_admission(scan, point_in_time=point_in_time),
        "scan_meta": {
            "market_scanned_at": scan_at,
            "market_row_count": len(scan_rows),
            "long_term_scanned_at": lt_at,
            "long_term_row_count": len(lt_rows),
            "assigned_count": assigned,
            "high_conviction_count": ensemble["high_conviction_count"],
            "good_setup_count": ensemble["good_setup_count"],
        },
        "cmp_note": cmp_note,
        "assignment_policy": (
            "exclusive_primary: momentum_breakouts > recovery_setups > super_trends; "
            "wealth_builders from long-term quality only; "
            "buy_requires_two_independent_evidence_families"
        ),
        "methods_note": (
            "Mixture of experts over saved evidence: SEPA, cross-sectional momentum, "
            "RS, breakout quality, VCP, trend pullback, earnings momentum, business "
            "quality, momentum+quality, sector leadership, participation, catalyst. "
            "Confidence is agreement across evidence families, not indicator count. "
            "Tape, RS and momentum are one Price Leadership family. "
            "A Buy needs two families, a why-now, and a ready non-extended entry. "
            "SEPA 100 with funds 0 is not enough. Empty high-conviction is success."
        ),
        "ensemble": ensemble,
        "desk": desk,
        "categories": categories,
        "lifecycle": {
            "active": active[:60],
            "closed": closed[:60],
            "active_count": len(active),
            "closed_count": len(closed),
        },
        "disclaimer": (
            "Research categories from QuantTerm evidence — not broker recommendations, "
            "not a promise of returns, not Reco Wealth. Expected payoff stays Unproven "
            "until ≥30 comparable outcomes exist."
        ),
    }


def slim_workspace_for_desk(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Drop bulky nested dumps so the desk GET stays small enough to parse."""
    out = dict(payload)
    categories = []
    for cat in list(out.get("categories") or []):
        next_cat = dict(cat)
        next_cat["cards"] = [_slim_card(c) for c in (cat.get("cards") or [])]
        categories.append(next_cat)
    out["categories"] = categories
    lifecycle = dict(out.get("lifecycle") or {})
    lifecycle["active"] = [_slim_card(c) for c in (lifecycle.get("active") or [])]
    lifecycle["closed"] = [_slim_card(c) for c in (lifecycle.get("closed") or [])]
    out["lifecycle"] = lifecycle
    out["from_saved_market_scan"] = True
    return out


def _slim_card(card: Mapping[str, Any]) -> dict[str, Any]:
    row = dict(card)
    row.pop("fundamentals", None)
    methods = []
    for item in row.get("methods") or []:
        if not isinstance(item, Mapping):
            continue
        methods.append({
            "id": item.get("id"),
            "label": item.get("label") or item.get("id"),
            "status": item.get("status"),
            "detail": str(item.get("detail") or "")[:200],
            "points": item.get("points"),
            "strategy_id": item.get("strategy_id"),
            "strategy_version": item.get("strategy_version"),
            "rules_hash": item.get("rules_hash"),
            "backtest_parity": item.get("backtest_parity"),
        })
    if methods:
        row["methods"] = methods
    experts = []
    for item in row.get("experts") or []:
        if not isinstance(item, Mapping):
            continue
        experts.append({
            "id": item.get("id"),
            "family": item.get("family"),
            "fired": item.get("fired"),
            "label": item.get("label") or item.get("id"),
            "why": str(item.get("why") or item.get("detail") or item.get("reason") or "")[:160],
        })
    if experts:
        row["experts"] = experts
    families = []
    for item in row.get("families") or []:
        if not isinstance(item, Mapping):
            continue
        families.append({
            "id": item.get("id"),
            "label": item.get("label") or item.get("id"),
            "status": item.get("status"),
            "detail": str(item.get("detail") or "")[:160],
        })
    if families:
        row["families"] = families
    return row


def _persist_pulse(pulse: Mapping[str, Any]) -> Path | None:
    day = str(pulse.get("as_of_ist") or "") or _ist_day()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / f"market_pulse_{day}.json"
    try:
        import json
        payload = {
            "id": f"market_pulse_{day}",
            "title": "Market Pulse",
            "kind": "market_pulse",
            "date": day,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "pulse": dict(pulse),
        }
        from core.atomic_io import atomic_write_text
        atomic_write_text(path, json.dumps(payload, indent=2, default=str))
        return path
    except Exception:
        return None


def load_today_pulse() -> dict[str, Any] | None:
    """Today's saved Market Pulse, or None. Does not crawl."""
    import json

    path = REPORTS_DIR / f"market_pulse_{_ist_day()}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        pulse = dict(data.get("pulse") or {})
        return pulse or None
    except Exception:
        return None


def _ist_day() -> str:
    try:
        from core.market_clock import today_ist
        return today_ist().isoformat()
    except Exception:
        return datetime.now(timezone.utc).date().isoformat()


def _session_movers_from_scan(records: Sequence[Mapping[str, Any]], limit: int = 5) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """1-day movers only. Missing change_pct stays empty — never substitute 5-day momentum."""
    rows: list[dict[str, Any]] = []
    for row in records:
        if not isinstance(row, Mapping):
            continue
        symbol = str(row.get("symbol") or "").upper()
        price = _f(row.get("price"))
        chg = row.get("change_pct")
        if not symbol or price <= 0 or chg is None or chg == "":
            continue
        try:
            chg_f = float(chg)
        except (TypeError, ValueError):
            continue
        rows.append({"symbol": symbol, "price": round(price, 1), "chg_pct": round(chg_f, 2)})
    if not rows:
        return [], []
    rows.sort(key=lambda item: item["chg_pct"], reverse=True)
    return rows[:limit], list(reversed(rows[-limit:]))


def _scan_highlights(scan_payload: Mapping[str, Any] | None) -> dict[str, Any]:
    """Project the saved market scan onto Market Reports. Empty stays empty."""
    scan = dict(scan_payload or {})
    records = [r for r in (scan.get("records") or []) if isinstance(r, Mapping)]
    scanned_at = str(scan.get("scanned_at") or "")
    breakout_symbols: list[str] = []
    pre_symbols: list[str] = []
    ready = 0
    for row in records:
        symbol = str(row.get("symbol") or "").upper()
        if not symbol:
            continue
        sigs = {str(x).upper() for x in (row.get("signals") or [])}
        status = str(row.get("status") or "")
        grade = str(row.get("breakout_grade") or "").upper()
        if (sigs & {"BREAKOUT_52W", "BREAKOUT_RES"} or grade in {"A", "B"}) and symbol not in breakout_symbols:
            breakout_symbols.append(symbol)
        if (sigs & {"PRE_BREAKOUT"} or status == "Watch for breakout") and symbol not in pre_symbols:
            pre_symbols.append(symbol)
        if status == "Ready to trade":
            ready += 1
    gainers, losers = _session_movers_from_scan(records)
    empty_detail = ""
    if not records:
        empty_detail = (
            "No market scan on file. Scan market fills breakout context and session movers. "
            "This page does not invent headlines, index prints, or prices."
        )
    elif not breakout_symbols and not gainers:
        empty_detail = (
            f"Market scan has {len(records)} name(s) but no BREAKOUT tags and no 1-day "
            "change_pct for session movers. Refresh news separately for wrap headlines."
        )
    return {
        "scanned_at": scanned_at,
        "row_count": len(records),
        "same_ist_day": bool(scan.get("same_ist_day")),
        "ready_to_trade": ready,
        "breakout_symbols": breakout_symbols[:12],
        "pre_breakout_symbols": pre_symbols[:12],
        "session_gainers": gainers,
        "session_losers": losers,
        "empty_detail": empty_detail,
    }


def _enrich_pulse_from_scan(pulse: Mapping[str, Any], highlights: Mapping[str, Any]) -> dict[str, Any]:
    """Fill empty pulse slots from the saved scan. Never invent Nifty prints or news."""
    out = dict(pulse or {})
    if not (out.get("gainers") or []) and highlights.get("session_gainers"):
        out["gainers"] = list(highlights["session_gainers"])
    if not (out.get("losers") or []) and highlights.get("session_losers"):
        out["losers"] = list(highlights["session_losers"])
    existing_brk = out.get("breakouts_today") or []
    if not existing_brk and highlights.get("breakout_symbols"):
        out["breakouts_today"] = [{"symbol": s} for s in highlights["breakout_symbols"]]
    takes = [str(t).strip() for t in (out.get("takeaways") or []) if str(t).strip()]
    if not takes:
        extra: list[str] = []
        n = int(highlights.get("row_count") or 0)
        if n:
            extra.append(f"Last market scan has {n} name(s).")
        brk = list(highlights.get("breakout_symbols") or [])
        if brk:
            extra.append("Breakouts on last scan: " + ", ".join(brk[:6]))
        pre = list(highlights.get("pre_breakout_symbols") or [])
        if pre:
            extra.append("Near pivot: " + ", ".join(pre[:6]))
        if extra:
            out["takeaways"] = extra
    return out


def _compact_movers(rows: Any, limit: int = 5) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in list(rows or [])[:limit]:
        if not isinstance(row, Mapping):
            continue
        symbol = str(row.get("symbol") or "").upper()
        if not symbol:
            continue
        item: dict[str, Any] = {"symbol": symbol}
        price = _f(row.get("price"))
        chg = row.get("chg_pct")
        if price > 0:
            item["price"] = price
        if chg is not None:
            item["chg_pct"] = _f(chg)
        out.append(item)
    return out


def _report_item(data: Mapping[str, Any], *, path: str = "", today: str = "") -> dict[str, Any]:
    pulse = dict(data.get("pulse") or {})
    day = str(data.get("date") or pulse.get("as_of_ist") or "")
    breakouts = pulse.get("breakouts_today") or []
    snapshot = dict(pulse.get("snapshot") or {})
    indices = []
    for idx in snapshot.get("indices") or []:
        if not isinstance(idx, Mapping):
            continue
        as_of = str(idx.get("as_of") or "")[:10] or None
        try:
            from reports.street_pulse import tile_freshness
            stale = tile_freshness(as_of) if as_of else None     # re-judged when served (C11-02)
        except Exception:
            stale = None
        indices.append({
            "name": str(idx.get("name") or ""),
            "price": idx.get("price"),
            "chg_pct": idx.get("chg_pct"),
            # A saved report from before the tiles were dated has no session: unknown,
            # never presented as the latest one (GPT C11-01).
            "as_of": as_of,
            "source": str(idx.get("source") or ""),
            "basis": str(idx.get("basis") or ""),
            "stale": stale,
        })
    return {
        "id": str(data.get("id") or f"market_pulse_{day}"),
        "title": str(data.get("title") or "Market Pulse"),
        "kind": str(data.get("kind") or "market_pulse"),
        "date": day,
        "created_at": str(data.get("created_at") or ""),
        "is_new": bool(today and day == today),
        "badge": "Today" if today and day == today else "",
        "summary": _pulse_summary(pulse),
        "takeaways": [str(t) for t in (pulse.get("takeaways") or [])[:6]],
        "breakouts_today": [
            str(b.get("symbol") if isinstance(b, Mapping) else b)
            for b in breakouts if b
        ],
        "gainers": _compact_movers(pulse.get("gainers")),
        "losers": _compact_movers(pulse.get("losers")),
        "snapshot": {
            "indices": indices,
            "commentary": str(snapshot.get("commentary") or ""),
        },
        "as_of_ist": str(pulse.get("as_of_ist") or day),
        "path": path,
    }


def _list_saved_reports(limit: int = 30, *, today: str = "") -> list[dict[str, Any]]:
    if not REPORTS_DIR.exists():
        return []
    import json
    rows: list[dict[str, Any]] = []
    for path in sorted(REPORTS_DIR.glob("market_pulse_*.json"), reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            rows.append(_report_item(data, path=str(path), today=today))
        except Exception:
            continue
        if len(rows) >= limit:
            break
    rows.sort(key=lambda r: str(r.get("date") or ""), reverse=True)
    return rows


def _pulse_summary(pulse: Mapping[str, Any]) -> str:
    takes = [str(t) for t in (pulse.get("takeaways") or [])[:2]]
    if takes:
        return " · ".join(takes)
    return str(pulse.get("date") or "Market overview")


def build_market_reports_workspace(
    *,
    persist_today: bool = True,
    news_payload: Mapping[str, Any] | None = None,
    scan_payload: Mapping[str, Any] | None = None,
    rebuild: bool = False,
) -> dict[str, Any]:
    """Chronological Market Pulse list. Reuses today's file when it is fresh."""
    import json

    pulse: dict[str, Any] = {}
    error = ""
    today = _ist_day()
    path = REPORTS_DIR / f"market_pulse_{today}.json"
    if persist_today and path.exists() and not rebuild:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            pulse = dict(data.get("pulse") or {})
        except Exception:
            pulse = {}
    if not pulse and rebuild:
        try:
            from reports.street_pulse import build_pulse
            pulse = build_pulse(force=rebuild) or {}
        except Exception as exec_pulse:
            error = str(exec_pulse)[:200]
        if pulse and persist_today:
            pulse.setdefault("as_of_ist", today)
            _persist_pulse(pulse)

    highlights = _scan_highlights(scan_payload)
    pulse = _enrich_pulse_from_scan(pulse, highlights)

    # The wrap is about the current session: read that window, not the
    # 7-day top-by-impact list (which led with week-old stories).
    try:
        from product.desk_note import session_news_articles
        articles = session_news_articles((news_payload or {}).get("articles") or [])
    except Exception:
        articles = []
    news_meta = {
        "article_count": len(articles),
        "available": bool((news_payload or {}).get("available")),
        "window": "current_session",
    }

    desk_note: dict[str, Any] = {}
    try:
        from product.desk_note import build_desk_note
        desk_note = build_desk_note(articles=articles, scan_payload=scan_payload)
    except Exception as exec_note:
        desk_note = {"error": str(exec_note)[:200], "wrap": [], "desks": [], "explainers": []}

    reports = _list_saved_reports(today=today)
    has_today = any(r.get("date") == today for r in reports)
    pulse_has_rows = bool(
        (pulse.get("takeaways") or [])
        or (pulse.get("gainers") or [])
        or (pulse.get("breakouts_today") or [])
        or int(highlights.get("row_count") or 0)
    )
    if persist_today and pulse_has_rows:
        pulse.setdefault("as_of_ist", today)
        _persist_pulse(pulse)
    if not has_today and pulse_has_rows:
        reports.insert(0, _report_item({
            "id": f"market_pulse_{today}",
            "title": "Market Pulse",
            "kind": "market_pulse",
            "date": today,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "pulse": pulse,
        }, today=today))
    elif has_today:
        # Re-project today's list item from the scan-enriched pulse so breakouts
        # from the saved scan show even when the pulse file had empty slots.
        reports = [
            _report_item({
                "id": r.get("id") or f"market_pulse_{today}",
                "title": r.get("title") or "Market Pulse",
                "kind": r.get("kind") or "market_pulse",
                "date": today,
                "created_at": r.get("created_at") or "",
                "pulse": pulse,
            }, today=today)
            if r.get("date") == today else r
            for r in reports
        ]
    today_rows = [r for r in reports if r.get("is_new")]
    older = [r for r in reports if not r.get("is_new")]
    older.sort(key=lambda r: str(r.get("date") or ""), reverse=True)
    reports = today_rows + older

    as_of = str((pulse or {}).get("as_of_ist") or highlights.get("scanned_at") or today)
    sourced = int((desk_note or {}).get("wrap_sourced") or 0)
    daily_n = len(list((desk_note or {}).get("daily_wrap") or []))
    missing_lanes: list[str] = []
    if not int(highlights.get("row_count") or 0):
        missing_lanes.append("market_scan")
    if not news_meta.get("available") and not int(news_meta.get("article_count") or 0):
        missing_lanes.append("news")
    if not sourced:
        missing_lanes.append("desk_wrap")
    needs_refresh = not bool(pulse.get("takeaways") or []) and not sourced
    stale = bool(has_today and not pulse_has_rows and not sourced)
    empty_detail = ""
    if not sourced and not daily_n and not int(highlights.get("row_count") or 0) and not (pulse.get("takeaways") or []):
        empty_detail = (
            "No sourced wrap and no market scan on file yet. The desk is assembling today's "
            "report from official session files and saved news. Empty slots stay empty — "
            "no invented headlines."
        )
    elif not sourced and not daily_n:
        empty_detail = (
            "No sourced wrap headlines yet — news refresh is in the report job. Breakout "
            "context below comes from the last market scan, not from invented copy."
        )
    market_ctx: dict[str, Any] = {}
    try:
        from product.market_view import current_market_view, peek_cached_market_view
        view = current_market_view() if rebuild else peek_cached_market_view()
        if view is not None:
            available = bool(getattr(view, "available", True)) and str(getattr(view, "health", "") or "") != "Unavailable"
            market_ctx = {
                "available": available,
                "health": getattr(view, "health", "") or "",
                "breadth": getattr(view, "breadth", "") or "",
                "trade_stance": getattr(view, "trade_stance", "") or "",
                "leaders": list(getattr(view, "leaders", ()) or []) if available else [],
                "laggards": list(getattr(view, "laggards", ()) or []) if available else [],
                "summary": getattr(view, "summary", "") or "",
                "data_source": getattr(view, "data_source", "") or "",
                "unavailable_reason": str(getattr(view, "unavailable_reason", "") or "")[:400],
            }
            if not available:
                missing_lanes.append("regime")
        else:
            missing_lanes.append("regime")
    except Exception:
        market_ctx = {}
        missing_lanes.append("regime")
    return {
        "schema_version": 2,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "as_of_ist": as_of,
        "title": "Stay on top of the markets",
        "blurb": (
            "Daily Market Pulse plus a sourced desk note — wrap, teach-ins and company "
            "watch desks. Built from the last scan, official session files and saved news. "
            "Headlines stay sourced. Empty stays empty."
        ),
        "load_note": "Opening this page queues a real report job when today's file is missing or stale.",
        "reports": reports,
        "today_pulse": pulse,
        "desk_note": desk_note,
        "scan_highlights": highlights,
        "news_meta": news_meta,
        "market": market_ctx,
        "missing_lanes": missing_lanes,
        "needs_refresh": bool(needs_refresh),
        "stale": bool(needs_refresh and (has_today or pulse)),
        "empty_detail": empty_detail,
        "error": error,
        "disclaimer": "Market reports are research summaries, not trade instructions.",
    }
