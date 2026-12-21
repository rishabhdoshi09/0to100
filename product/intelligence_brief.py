"""The daily intelligence brief: fourteen fixed questions, each answered from recorded evidence (22 Dec 2026).

Every answer carries its evidence class and is never merged across classes:

    OBSERVED        paper trades that actually filled
    FORWARD_SHADOW  real sessions settled from official bars, no capital (the adaptive cohorts)
    COUNTERFACTUAL  rejected candidates judged as if taken (product.market_intelligence)
    REPLAY          the historical simulation recorded with the release
    SYNTHETIC       the synthetic laboratory (engineering only)
    OPERATIONAL     the system's own state (research queue, data sufficiency)

A question with no evidence says so ("not measurable yet" with the reason): nothing is guessed, no score is shown as a
probability, and no external AI model writes any of it.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

NOT_YET = "not measurable yet"
QUESTIONS = (
    ("learned_yesterday", "What did QuantTerm learn yesterday?"),
    ("predictions_correct", "Which predictions were correct?"),
    ("decisions_wrong", "Which decisions were wrong?"),
    ("missed_winners", "Which profitable opportunities were missed?"),
    ("avoided_losses", "Which losses were avoided?"),
    ("filters", "Which filters helped or hurt?"),
    ("new_strategies", "What new strategies were discovered?"),
    ("stopped_working", "What stopped working?"),
    ("changed_today", "What was changed today and why?"),
    ("learning_vs_fixed", "Is learning outperforming the fixed baseline?"),
    ("selection_improving", "Is stock selection improving?"),
    ("missing_information", "What information is still missing?"),
    ("research_next", "What research is running next?"),
    ("economics", "Is the system economically improving over time?"),
)


def _a(text: str, evidence: str, *, available: bool = True, **data) -> dict[str, Any]:
    return {"answer": text, "evidence": evidence, "available": available, **({"data": data} if data else {})}


def _none(why: str, evidence: str) -> dict[str, Any]:
    return _a(f"{NOT_YET}: {why}", evidence, available=False)


def build(*, adaptive: Mapping[str, Any] | None = None, market: Mapping[str, Any] | None = None,
          research: Mapping[str, Any] | None = None, allocator: Mapping[str, Any] | None = None,
          sufficiency: Mapping[str, Any] | None = None, learning_on_off: Mapping[str, Any] | None = None,
          selection: Mapping[str, Any] | None = None, closed_trades: Sequence[Mapping[str, Any]] = (),
          capital: float = 0.0, execution: Mapping[str, Any] | None = None) -> dict[str, Any]:
    adaptive, market, research = dict(adaptive or {}), dict(market or {}), dict(research or {})
    allocator, sufficiency, selection = dict(allocator or {}), dict(sufficiency or {}), dict(selection or {})
    lo = dict(learning_on_off or {})
    out: dict[str, dict[str, Any]] = {}

    learned = [e for e in adaptive.get("learned") or [] if isinstance(e, Mapping)]
    events = [e for e in research.get("events") or [] if isinstance(e, Mapping)]
    if learned or events:
        bits = [f"{e.get('action')}: {e.get('why')}" for e in learned[:3]]
        bits += [f"research {e.get('kind')}" + (f" ({e.get('reason') or e.get('idea') or e.get('mechanism')})"
                                                 if (e.get('reason') or e.get('idea') or e.get('mechanism')) else "")
                 for e in events[:3]]
        out["learned_yesterday"] = _a("; ".join(bits), "FORWARD_SHADOW + OPERATIONAL", learner_events=learned[:3],
                                      research_events=events[:3])
    else:
        out["learned_yesterday"] = _none("no learner or research event recorded", "OPERATIONAL")

    fwd = (adaptive.get("forward") or {})
    fp = fwd.get("fill_probability") or {}
    if fp.get("sessions"):
        out["predictions_correct"] = _a(
            f"Fill-chance model over {fp['sessions']} settled forward sessions: Brier {fp['brier']:.3f} against "
            f"{fp['brier_base_rate']:.3f} for the base rate (skill {fp['skill']:+.2f}). No profit probability is forecast: "
            "none beat the base rate.", "FORWARD_SHADOW", **fp)
    else:
        out["predictions_correct"] = _none("no forward cohort has settled (each needs ten sessions after its scan)", "FORWARD_SHADOW")

    latest = market.get("latest_session") or {}
    taken_losers = [t for t in closed_trades if isinstance(t, Mapping) and float(t.get("realized_R") or t.get("pnl") or 0) < 0][-3:]
    wrong = []
    if latest.get("missed_winners"):
        wrong.append(f"{len(latest['missed_winners'])} rejected names won on {latest['session']} (counterfactual)")
    if taken_losers:
        wrong.append("paper losers: " + ", ".join(f"{t.get('symbol')} {float(t.get('realized_R') or 0):+.2f}R" for t in taken_losers))
    out["decisions_wrong"] = (_a("; ".join(wrong), "COUNTERFACTUAL + OBSERVED") if wrong
                              else _none("no settled rejection won and no paper trade lost", "COUNTERFACTUAL + OBSERVED"))

    def names(rows):
        return ", ".join(f"{r.get('symbol')} {float(r.get('counterfactual_R') or 0):+.2f}R ({r.get('reason_code')})" for r in rows)
    out["missed_winners"] = (_a(f"Session {latest.get('session')}: " + names(latest["missed_winners"]), "COUNTERFACTUAL",
                                rows=latest["missed_winners"]) if latest.get("missed_winners")
                             else _none("no settled rejection with a positive outcome", "COUNTERFACTUAL"))
    out["avoided_losses"] = (_a(f"Session {latest.get('session')}: " + names(latest["avoided_losses"]), "COUNTERFACTUAL",
                                rows=latest["avoided_losses"]) if latest.get("avoided_losses")
                             else _none("no settled rejection with a negative outcome", "COUNTERFACTUAL"))

    filt = market.get("by_reason_code") or {}
    if filt:
        parts = []
        for code, s in sorted(filt.items(), key=lambda kv: -kv[1].get("decisions", 0)):
            if s.get("mean_r") is None:
                continue
            band = (f", 95% {s['low_95']:+.2f}..{s['high_95']:+.2f}" if s.get("low_95") is not None else "")
            parts.append(f"{code}: {s['verdict']} ({s['decisions']} decisions, {s['sessions']} sessions, "
                         f"{s['mean_r']:+.3f}R per rejected name{band})")
        out["filters"] = _a("; ".join(parts) or NOT_YET, "COUNTERFACTUAL", by_reason_code=filt)
    else:
        out["filters"] = _none("no rejection has settled under the rulebook", "COUNTERFACTUAL")

    learned_research = [e for e in events if str(e.get("kind") or "").startswith("LEARNED") or e.get("confirmed")]
    out["new_strategies"] = (_a("; ".join(f"{e.get('kind')} {e.get('mechanism') or e.get('idea') or ''}".strip() for e in learned_research),
                                "OPERATIONAL") if learned_research else
                             _none("the research loop confirmed nothing new in its recent actions", "OPERATIONAL"))

    stopped = [s for s in adaptive.get("stopped_working") or [] if isinstance(s, Mapping)]
    out["stopped_working"] = (_a("; ".join(f"{s.get('strategy')}: {s.get('state')}" for s in stopped), "FORWARD_SHADOW", rows=stopped)
                              if stopped else _a("Nothing suspended or retired by the strategy monitor.", "FORWARD_SHADOW"))

    changed = adaptive.get("changed") or {}
    vs = changed.get("against_benchmark") or {}
    if vs:
        out["changed_today"] = _a(f"Adaptive exploration order vs the fixed rule: added {', '.join(vs.get('added') or []) or 'none'}; "
                                  f"dropped {', '.join(vs.get('dropped') or []) or 'none'}. Learner state {adaptive.get('state')} "
                                  f"(influence {adaptive.get('influence')}).", "FORWARD_SHADOW", **vs)
    else:
        out["changed_today"] = _none("no adaptive cohort frozen for today's scan", "FORWARD_SHADOW")

    fwd_lo = lo.get("forward") or {}
    if fwd_lo.get("sessions"):
        out["learning_vs_fixed"] = _a(f"Forward: learning ON minus OFF {fwd_lo.get('on_minus_off_r'):+.3f}R per slot over "
                                      f"{fwd_lo['sessions']} sessions (95% {fwd_lo.get('lower_95')} to {fwd_lo.get('upper_95')}).",
                                      "FORWARD_SHADOW", **fwd_lo)
    elif lo.get("text"):
        out["learning_vs_fixed"] = _a(f"No forward session settled yet. Replay only: {lo['text']}", "REPLAY")
    else:
        out["learning_vs_fixed"] = _none("no forward or replay comparison recorded", "FORWARD_SHADOW")

    holds = [h for h in selection.get("holdings") or [] if isinstance(h, Mapping) and h.get("settled_sessions")]
    if holds:
        h = holds[0]
        out["selection_improving"] = _a(f"Top-five vs the scanned universe at {h['holding_sessions']} sessions: beat it in "
                                        f"{100 * float(h.get('beat_universe_share') or 0):.0f}% of {h['settled_sessions']} settled sessions.",
                                        "FORWARD_SHADOW", **{k: h.get(k) for k in ("holding_sessions", "settled_sessions", "beat_universe_share")})
    else:
        out["selection_improving"] = _none(selection.get("text") or "no frozen top-five has settled", "FORWARD_SHADOW")

    counts = sufficiency.get("counts") or {}
    if sufficiency.get("available"):
        missing = [r for r in sufficiency.get("matrix") or [] if isinstance(r, Mapping) and r.get("state") in ("MISSING", "UNAVAILABLE", "PARTIAL")]
        out["missing_information"] = _a(f"{len(missing)} datasets missing or partial ({counts}); acquisition order: "
                                        f"{', '.join(sufficiency.get('acquisition_order') or []) or 'none paid pending'}.",
                                        "OPERATIONAL", missing=[r.get("dataset") for r in missing][:12])
    else:
        out["missing_information"] = _none("no data sufficiency matrix recorded", "OPERATIONAL")

    ideas = [i for i in allocator.get("ideas") or [] if isinstance(i, Mapping)]
    out["research_next"] = (_a("; ".join(f"{i.get('id') or i.get('idea')}: {i.get('status') or i.get('state') or ''}".strip(": ")
                                         for i in ideas[:3]), "OPERATIONAL", ideas=ideas[:3]) if ideas
                            else _none("research allocator queue unavailable", "OPERATIONAL"))

    observed = [t for t in closed_trades if isinstance(t, Mapping)]
    ex = dict(execution or {})
    if ex.get("available"):
        gap = (ex.get("by_exit_kind") or {}).get("GAP_EXIT") or {}
        out["economics"] = _a(ex.get("text", "") + (f" Gap exits: {gap['trades']} trades, Rs {gap['net_rupees']:,.0f}."
                                                      if gap.get("trades") else ""), "OBSERVED",
                              **{k: ex.get(k) for k in ("total", "by_exit_kind", "costs")})
    elif observed:
        pnl = sum(float(t.get("pnl") or 0.0) for t in observed)
        rr = [float(t.get("realized_R")) for t in observed if t.get("realized_R") is not None]
        out["economics"] = _a(f"{len(observed)} observed paper trades closed, net Rs {pnl:,.0f}"
                              + (f", mean {sum(rr) / len(rr):+.2f}R" if rr else "")
                              + (". Too few to say whether it is improving (fewer than 30)." if len(observed) < 30 else "."),
                              "OBSERVED", trades=len(observed), net_rupees=round(pnl, 2))
    else:
        out["economics"] = _none("no observed paper trade has closed", "OBSERVED")

    return {"schema": "intelligence-brief/1",
            "questions": [{"id": k, "question": q, **out[k]} for k, q in QUESTIONS],
            "answered": sum(1 for k, _ in QUESTIONS if out[k]["available"]),
            "rule": "Each answer names its evidence class; classes are never merged; nothing missing is guessed."}
