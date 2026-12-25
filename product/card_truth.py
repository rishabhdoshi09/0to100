"""One canonical truth block per recommendation card.

A recommendation card is assembled by many stages (scanner row, reco methods,
ensemble, case memory, stop engine, win probability, evidence scorecard,
committee truth).  Each stage wrote its own number next to the others, so one
card could carry two stops, an "upside" measured from a different price than the
plan, a 0-100 score next to a 0-1 probability next to a percent, a setup the
price had already invalidated, and a strategy its own edge timeline calls
retired, all at once (the AEROFLEX regression of 2026-12-25).

:func:`assess` reads a card and returns ``decision_truth``: the single answer
for entry / stop / target / horizon / scores / probability / state that every
surface (Recommendations desk, decision board, decision adapter, trade plan)
renders.  It computes nothing new about the market:

* the plan levels are the scanner's stored entry/stop/target, never re-derived;
* the stop engine's stop stays visible but is labelled an advisory alternative;
* every score carries its scale and ``is_probability``; the only probability is
  the pooled estimate from :mod:`product.win_probability`, kept as a fraction
  and labelled estimated unless that module says MEASURED;
* an invalidated setup or a retired strategy can only lower the classification,
  never raise it.  Nothing here can create an actionable opportunity.

Classification vocabulary (most severe wins):
AVOID > SHADOW > VALIDATED > EXPLORATION > WATCH.
"""
from __future__ import annotations

from math import isfinite
from typing import Any, Mapping

SCHEMA_VERSION = 1

AVOID = "AVOID"
SHADOW = "SHADOW"
VALIDATED = "VALIDATED"
EXPLORATION = "EXPLORATION"
WATCH = "WATCH"
CLASSIFICATIONS = (AVOID, SHADOW, VALIDATED, EXPLORATION, WATCH)

SETUP_ACTIVE = "ACTIVE"
SETUP_INVALIDATED = "INVALIDATED"
SETUP_LEVELS_INVALID = "LEVELS_INVALID"
SETUP_LEVELS_INCOMPLETE = "LEVELS_INCOMPLETE"

STRATEGY_ACTIVE = "ACTIVE"
STRATEGY_DEGRADED = "DEGRADED"
STRATEGY_RETIRED = "RETIRED"
STRATEGY_UNKNOWN = "UNKNOWN"

#: Edge-timeline profiles (research.edge_timeline) as strategy status.
_EDGE_PROFILE_STATUS = {
    "DEAD": STRATEGY_RETIRED,
    "DECAYING": STRATEGY_DEGRADED,
    "CYCLICAL": STRATEGY_ACTIVE,
    "RECOVERING": STRATEGY_ACTIVE,
    "STRENGTHENING": STRATEGY_ACTIVE,
    "STABLE": STRATEGY_ACTIVE,
}

ADVISORY_STOP_PREFIX = "Advisory alternative (not the plan stop): "


def _f(value: Any) -> float | None:
    try:
        if value is None or value == "" or isinstance(value, bool):
            return None
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if isfinite(out) else None


def _pct(num: float, den: float) -> float:
    return round((num / den - 1.0) * 100.0, 2)


def _cmp(card: Mapping[str, Any]) -> float | None:
    for key in ("cmp", "price", "last_price", "close"):
        value = _f(card.get(key))
        if value is not None and value > 0:
            return value
    return None


def levels(card: Mapping[str, Any]) -> dict[str, Any]:
    """Plan levels and every distance, each measured against a named price."""
    entry = _f(card.get("entry") if card.get("entry") is not None else card.get("entry_price"))
    stop = _f(card.get("stop") if card.get("stop") is not None else card.get("stop_loss"))
    target = _f(card.get("target") if card.get("target") is not None else card.get("target_price"))
    cmp_px = _cmp(card)
    out: dict[str, Any] = {
        "entry": entry, "stop": stop, "target": target, "cmp": cmp_px,
        "source": "scanner_plan",
        "plan_reward_pct": None, "plan_risk_pct": None, "reward_risk": None,
        "cmp_vs_entry_pct": None, "cmp_vs_stop_pct": None, "cmp_to_target_pct": None,
    }
    if not (entry and entry > 0 and stop and stop > 0):
        out["setup_state"] = SETUP_LEVELS_INCOMPLETE
        return out
    if stop >= entry or (target is not None and target <= entry):
        out["setup_state"] = SETUP_LEVELS_INVALID
        return out
    out["plan_risk_pct"] = round((1.0 - stop / entry) * 100.0, 2)
    if target is not None:
        out["plan_reward_pct"] = _pct(target, entry)
        out["reward_risk"] = round((target - entry) / (entry - stop), 2)
    state = SETUP_ACTIVE
    if cmp_px is not None:
        out["cmp_vs_entry_pct"] = _pct(cmp_px, entry)
        out["cmp_vs_stop_pct"] = _pct(cmp_px, stop)
        if cmp_px <= stop:
            # A long whose last price is at/below its own stop has already
            # hit its invalidation. Room "to target" from here is not upside.
            state = SETUP_INVALIDATED
        elif target is not None:
            out["cmp_to_target_pct"] = _pct(target, cmp_px)
    out["setup_state"] = state
    return out


def strategy_status(card: Mapping[str, Any]) -> tuple[str, str]:
    case = card.get("case") if isinstance(card.get("case"), Mapping) else {}
    edge = case.get("edge") if isinstance(case.get("edge"), Mapping) else {}
    profile = str(edge.get("profile") or "").upper()
    if profile in _EDGE_PROFILE_STATUS:
        status = _EDGE_PROFILE_STATUS[profile]
        if status == STRATEGY_ACTIVE and str(card.get("strategy_health") or "") == "Degraded":
            status = STRATEGY_DEGRADED
        return status, str(edge.get("line") or f"edge state {profile}")
    if str(card.get("strategy_health") or "") == "Degraded":
        return STRATEGY_DEGRADED, str(card.get("strategy_health_detail") or "")
    return STRATEGY_UNKNOWN, ""


def _score(ident: str, label: str, value: Any, *, source: str) -> dict[str, Any] | None:
    number = _f(value)
    if number is None:
        return None
    return {"id": ident, "label": label, "value": round(number, 2), "scale": "0-100",
            "is_probability": False, "source": source}


def scores(card: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every descriptive score on the card, each with its scale. None is a probability."""
    case = card.get("case") if isinstance(card.get("case"), Mapping) else {}
    sq = case.get("setup_quality") if isinstance(case.get("setup_quality"), Mapping) else {}
    scorecard = card.get("evidence_scorecard") if isinstance(card.get("evidence_scorecard"), Mapping) else {}
    rows = [
        _score("scanner_score", "Scanner score (ranking)", card.get("score"), source="unified_scanner"),
        _score("evidence_score", "Evidence score", scorecard.get("score"), source="evidence_authority"),
        _score("method_quality", "Method quality", card.get("quality_score"), source="reco_methods"),
        _score("case_setup_quality", "Case checklist", sq.get("score"), source="case_memory"),
    ]
    return [row for row in rows if row is not None]


def probability(card: Mapping[str, Any]) -> dict[str, Any]:
    """The one probability shown: pooled positive-R estimate, as a 0-1 fraction."""
    wp = card.get("win_probability") if isinstance(card.get("win_probability"), Mapping) else {}
    p = _f(wp.get("p_win"))
    if p is None or not (0.0 <= p <= 1.0) or not (_f(wp.get("effective_n")) or 0) > 0:
        return {"value": None, "scale": "0-1", "label": "UNMEASURED", "calibrated": False,
                "source": "product.win_probability"}
    label = str(wp.get("label") or "ESTIMATED").upper()
    return {
        "value": round(p, 4), "low_80": _f(wp.get("low_80")), "high_80": _f(wp.get("high_80")),
        "scale": "0-1", "label": label,
        # Pooled sources use different exit rules: descriptive unless measured
        # on forward paper of this context (win_probability.MEASURED).
        "calibrated": label == "MEASURED",
        "effective_n": _f(wp.get("effective_n")),
        "source": "product.win_probability",
    }


def classify(card: Mapping[str, Any], lv: Mapping[str, Any], strategy: str) -> tuple[str, str]:
    committee = str(card.get("canonical_decision") or "").upper()
    setup = lv.get("setup_state")
    if setup == SETUP_INVALIDATED:
        return AVOID, "Price is already at or below the plan stop: the setup is invalidated."
    if setup == SETUP_LEVELS_INVALID:
        return AVOID, "Plan levels are inconsistent (stop not below entry or target not above entry)."
    if committee == "AVOID":
        return AVOID, "Committee decided AVOID for this scan."
    if strategy == STRATEGY_RETIRED:
        return SHADOW, "Strategy edge is retired (decayed, never recovered): observation only."
    if committee == "BUY" and setup == SETUP_ACTIVE:
        return VALIDATED, "Committee BUY for this exact scan with active plan levels."
    if bool(card.get("edge_gated")):
        return EXPLORATION, "Technically ready but no proven edge: paper exploration only."
    return WATCH, "Not validated by the committee for this scan."


def _headline(cls: str, lv: Mapping[str, Any], strategy: str) -> str:
    if cls == AVOID and lv.get("setup_state") == SETUP_INVALIDATED:
        return (f"Setup invalidated: last price {lv['cmp']:g} is at/below the plan stop "
                f"{lv['stop']:g}. Do not act; wait for a new setup.")
    if cls == AVOID:
        return "Avoid: " + ("plan levels are inconsistent." if lv.get("setup_state") == SETUP_LEVELS_INVALID
                            else "committee decided AVOID.")
    if cls == SHADOW:
        return "Shadow only: this strategy's edge is retired. Tracked for evidence, not for trading."
    if cls == VALIDATED:
        return "Validated by the committee for this scan. Paper execution only through the ticket."
    if cls == EXPLORATION:
        return "Exploration: paper learning lane only. No proven edge yet."
    suffix = " Strategy edge is degraded." if strategy == STRATEGY_DEGRADED else ""
    return "Watch for confirmation. Not a buy." + suffix


def assess(card: Mapping[str, Any]) -> dict[str, Any]:
    lv = levels(card)
    strategy, strategy_detail = strategy_status(card)
    cls, reason = classify(card, lv, strategy)
    stop_plan = card.get("stop_plan") if isinstance(card.get("stop_plan"), Mapping) else {}
    advisory = _f(stop_plan.get("recommended_stop"))
    holding = card.get("holding_limit_sessions")
    return {
        "schema_version": SCHEMA_VERSION,
        "symbol": str(card.get("symbol") or "").upper(),
        "classification": cls,
        "classification_reason": reason,
        "actionable": cls == VALIDATED,
        "setup_state": lv["setup_state"],
        "strategy_status": strategy,
        "strategy_detail": strategy_detail,
        "committee_decision": str(card.get("canonical_decision") or "") or None,
        "levels": lv,
        "advisory_stop": (
            {"value": advisory, "authoritative": False, "source": "stop_engine",
             "note": "Alternative noise-envelope stop; the plan stop above is the one every surface uses."}
            if advisory is not None and advisory != lv.get("stop") else None
        ),
        "horizon": {
            "holding_limit_sessions": int(holding) if _f(holding) is not None else None,
            "label": str(card.get("horizon") or ""),
        },
        "scores": scores(card),
        "probability": probability(card),
        "headline": _headline(cls, lv, strategy),
    }


def reconcile_card(card: Mapping[str, Any]) -> dict[str, Any]:
    """Fields to merge into a served card so every view tells the same story.

    Only demotes or relabels; never promotes, never touches ranking/gates.
    """
    truth = assess(card)
    lv = truth["levels"]
    patch: dict[str, Any] = {"decision_truth": truth}
    # Upside: "from entry" was CMP-vs-entry (a distance, not upside) and "to
    # target" was measured from CMP while R:R uses entry. Publish the plan
    # reward and the CMP distances explicitly; drop "to target" once invalid.
    patch["plan_reward_pct"] = lv.get("plan_reward_pct")
    patch["cmp_vs_entry_pct"] = lv.get("cmp_vs_entry_pct")
    if truth["setup_state"] in {SETUP_ACTIVE, SETUP_INVALIDATED}:
        patch["upside_to_target_pct"] = lv.get("cmp_to_target_pct")
        patch["upside_from_entry_pct"] = lv.get("cmp_vs_entry_pct")
    cls = truth["classification"]
    if cls in {AVOID, SHADOW}:
        patch["next_step"] = truth["headline"]
        patch["opportunity_label"] = cls
    if truth["setup_state"] == SETUP_INVALIDATED:
        mind = [str(x) for x in (card.get("what_changes_mind") or [])]
        patch["what_changes_mind"] = ["ALREADY TRIGGERED: " + truth["headline"]] + mind
    stop_plan = card.get("stop_plan")
    if isinstance(stop_plan, Mapping) and truth["advisory_stop"] is not None:
        sp = dict(stop_plan)
        sp["authoritative"] = False
        sp["plan_stop"] = lv.get("stop")
        text = str(sp.get("text") or "")
        if text and not text.startswith(ADVISORY_STOP_PREFIX):
            sp["text"] = ADVISORY_STOP_PREFIX + text
        patch["stop_plan"] = sp
    # "Moderate"/"Strong" evidence of a NEGATIVE payoff is not supportive.
    grade = str(card.get("evidence_grade") or "")
    panel = card.get("evidence_panel") if isinstance(card.get("evidence_panel"), Mapping) else {}
    ev_lb = _f(panel.get("ev_lb_pct"))
    if grade in {"Strong", "Moderate"} and ev_lb is not None and ev_lb <= 0:
        patch["evidence_grade"] = f"{grade} sample · payoff negative"
    return patch
