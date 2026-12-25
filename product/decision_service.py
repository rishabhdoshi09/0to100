"""The desk's decisions, as one canonical list the API and UI both read.

This is the seam that stops the pipeline's cards from leaking further into the
product. The saved recommendation workspace comes in; canonical
:class:`~product.decision.Decision` objects, ranked against measured evidence,
go out. Nothing downstream of here reads a card key.

Honesty rules carried over from the rest of the desk:

* No saved scan means NO_DECISIONS with the reason stated, not an empty list
  that a screen would render as "nothing looks good today".
* Ranking may demote on measured evidence and may never promote on it.
* Whatever the desk could not obtain is listed per decision as missing
  evidence, and summarised for the board so a data gap is visible without
  opening every name.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from product.decision import BUY, WATCH, Decision

# Demote-only use of historical replay (Invariant 6: negative-edge combos
# auto-demote to WATCH). Owner's Mac 2026-11-11: EMAMILTD showed BUY while its
# own 50-analog replay said mean -0.37R, 37% winners, P(edge>0)=0.02. Replay
# can never promote (forward evidence only); it may still say "do not buy".
HISTORICAL_DEMOTE_MIN_EFFECTIVE_N = 30.0
HISTORICAL_DEMOTE_MAX_P_EDGE = 0.05


def historical_demotion(intelligence: Mapping[str, Any] | None) -> str:
    """Reason text when replay evidence is strong enough to veto a BUY, else ''."""
    data = dict(intelligence or {})
    try:
        n_eff = float(data.get("effective_n") or 0.0)
        p_edge = data.get("p_edge_positive")
        p_edge = None if p_edge is None else float(p_edge)
        upper = data.get("upper_95_R")
        upper = None if upper is None else float(upper)
    except (TypeError, ValueError):
        return ""
    if n_eff < HISTORICAL_DEMOTE_MIN_EFFECTIVE_N or p_edge is None:
        return ""
    if p_edge >= HISTORICAL_DEMOTE_MAX_P_EDGE or (upper is not None and upper > 0.05):
        return ""
    mean = data.get("shrunk_mean_R", data.get("mean_R"))
    return (
        f"Demoted to WATCH: {data.get('raw_n') or int(n_eff)} historical analogs of this setup "
        f"averaged {float(mean or 0.0):+.2f}R with P(edge>0)={p_edge:.2f}."
    )
from product.decision_adapter import decisions_from_cards
from product.decision_explanation import explain, missing_sections
from product.decision_ranking import decision_context_key, rank, ranking_explanation
from product.evidence_class import PAPER_FORWARD

SCHEMA_VERSION = 1


def _cards(workspace: Mapping[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for category in workspace.get("categories") or []:
        if not isinstance(category, Mapping):
            continue
        cid = str(category.get("id") or category.get("key") or "")
        for card in category.get("cards") or []:
            if isinstance(card, Mapping) and str(card.get("symbol") or "").strip():
                row = dict(card)
                row.setdefault("category_id", cid)
                out.append(row)
    return out


def decisions_from_workspace(
    workspace: Mapping[str, Any] | None,
    *,
    market_state: str = "",
    sector_state: str = "",
) -> list[Decision]:
    if not workspace:
        return []
    decisions = decisions_from_cards(
        _cards(workspace),
        source_scan_id=str(workspace.get("scan_scanned_at") or ""),
        market_state=market_state,
        sector_state=sector_state,
        evidence_class=PAPER_FORWARD,
        decision_engine_version=str(workspace.get("engine_version") or ""),
        feature_schema_version=str(workspace.get("schema_version") or ""),
        strategy_version=str(workspace.get("strategy_version") or ""),
        generated_at=str(workspace.get("scan_scanned_at") or ""),
    )
    # Evidence intelligence is an enrichment layer, never the source of the
    # decision state. Fail-open: a research-store issue must not erase the desk's
    # canonical decision or fabricate an alternative one.
    try:
        from product.evidence_intelligence import enrich, evidence_read_batch
    except Exception:
        return decisions

    enriched: list[Decision] = []
    # One saved scan is one PIT decision board. Enrich every row against the
    # same settled-evidence snapshot and freeze all immutable decision
    # observations in one SQLite transaction. This preserves write-once
    # semantics while avoiding one fsync-heavy commit per symbol on external
    # runtime storage.
    try:
        from research.feature_store import feature_write_batch
    except Exception:
        feature_write_batch = None

    if feature_write_batch is None:
        with evidence_read_batch():
            for decision in decisions:
                try:
                    enriched.append(enrich(decision))
                except Exception:
                    enriched.append(decision)
    else:
        with evidence_read_batch(), feature_write_batch():
            for decision in decisions:
                try:
                    enriched.append(enrich(decision))
                except Exception:
                    enriched.append(decision)
    return enriched



def _read_only_paper_book():
    """Restore the persisted PAPER_FORWARD book without starting the research brain."""
    try:
        import json
        from core.runtime_paths import logs_path
        from research.auto_research.costs import india_cash_costs
        from research.auto_research.paper_book import PaperBook

        from product.fo_paper_runtime import account_paper_capital
        book = PaperBook(account_paper_capital(), slippage_bps=3.0, cost_model=india_cash_costs)
        target = logs_path("intelligence/intel_book.json")
        if target.exists():
            book.restore(json.loads(target.read_text(encoding="utf-8")))
        return book
    except Exception:
        return None


def _best_trades_from_production_thesis(
    workspace: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    market_state: str = "",
    limit: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Return trades that are actually eligible under PAPER_FORWARD gates.

    The ranked decision board remains available for historical/research replay,
    but Home "Best Trades" must not relax the history-first gate. If a candidate
    still needs historical evidence, it belongs in research/simulation, not in
    the immediately paper-eligible shortlist.
    """
    from product.paper_autopilot import (
        ENTER_NOW,
        carried_sector_risk,
        evaluate_selection_candidate,
    )
    from product.portfolio_selection_authority import apply_portfolio_authority

    regime = str(
        market_state
        or workspace.get("regime")
        or workspace.get("market_regime")
        or "RISK_ON"
    )
    row_by_symbol: dict[str, dict[str, Any]] = {}
    for raw in rows:
        symbol = str(raw.get("symbol") or "").upper()
        if not symbol:
            continue
        prior = row_by_symbol.get(symbol)
        if prior is None or float(raw.get("ranking_score") or 0.0) > float(prior.get("ranking_score") or 0.0):
            row_by_symbol[symbol] = dict(raw)

    book = _read_only_paper_book()
    family_risk, cluster_risk = carried_sector_risk(book)
    evolution_champion = None
    try:
        from product.evolution import policy_registry as evolution_registry
        evolution_champion = (
            evolution_registry.ensure_seed_population(evolution_registry.EQUITY)
            .get("champion")
        )
    except Exception:
        # Discovery must stay fail-closed to existing production gates if the
        # optional Evolution registry is unavailable; never invent a policy.
        evolution_champion = None
    eligible: dict[str, tuple[float, Any]] = {}
    errors: list[dict[str, str]] = []
    for card in _cards(workspace):
        symbol = str(card.get("symbol") or "").upper()
        if not symbol or symbol not in row_by_symbol:
            continue
        try:
            decision = evaluate_selection_candidate(
                card,
                book=book,
                workspace=workspace,
                entries_allowed=True,
                paper_enabled=True,
                regime=regime,
                enforce_history=True,
                family_risk=family_risk,
                cluster_risk=cluster_risk,
                evolution_policy=evolution_champion,
            )
        except Exception as exc:
            errors.append({"symbol": symbol, "error": str(exc)[:180]})
            continue
        if str(decision.decision or "") != ENTER_NOW:
            continue
        score = float(decision.selection_score or 0.0)
        prior = eligible.get(symbol)
        if prior is None or score > prior[0]:
            eligible[symbol] = (score, decision)

    ranked = sorted(
        eligible.values(),
        key=lambda item: (-item[0], str(item[1].symbol or "")),
    )
    try:
        kept, diverted = apply_portfolio_authority(
            ranked,
            book=book,
            # PAPER_FORWARD may open at most three new positions in one cycle.
            # Discovery keeps that execution cap, then exposes up to two
            # additional otherwise-eligible names as capacity reserves so Home
            # can show a truthful Top 5 without pretending five orders can fire.
            max_new=min(3, max(0, int(limit))),
            regime=regime,
        )
    except Exception as exc:
        errors.append({"symbol": "", "error": f"portfolio authority: {str(exc)[:160]}"})
        kept = []
        diverted = []

    capacity_reserves: list[tuple[float, Any]] = []
    for decision in diverted:
        if str(getattr(decision, "reason_code", "") or "") != "NOT_TOP_OF_PORTFOLIO":
            continue
        symbol = str(getattr(decision, "symbol", "") or "").upper()
        pair = eligible.get(symbol)
        if pair is None:
            continue
        capacity_reserves.append((float(pair[0]), decision))
    capacity_reserves.sort(key=lambda item: (-item[0], str(item[1].symbol or "")))

    best: list[dict[str, Any]] = []
    discovery_rows = [
        (score, decision, True) for score, decision in kept
    ] + [
        (score, decision, False) for score, decision in capacity_reserves
    ]
    for score, decision, execution_slot in discovery_rows:
        symbol = str(decision.symbol or "").upper()
        base = row_by_symbol.get(symbol)
        if base is None:
            continue
        payload = dict(base)
        payload["production_selection_score"] = float(score)
        payload["production_reason_code"] = str(decision.reason_code or "")
        payload["production_policy_effect"] = str(decision.policy_effect or "NEUTRAL")
        payload["champion_policy_id"] = str(
            getattr(decision, "evolution_policy_id", "") or ""
        )
        payload["champion_policy_version"] = int(
            getattr(decision, "evolution_policy_version", 0) or 0
        )
        payload["champion_policy_fingerprint"] = str(
            getattr(decision, "evolution_policy_fingerprint", "") or ""
        )
        payload["production_portfolio_authority"] = dict(decision.portfolio or {})
        payload["production_execution_slot"] = bool(execution_slot)
        payload["production_candidate_status"] = (
            "ENTER_NOW" if execution_slot else "RESERVE_CAPACITY"
        )
        payload["discovery_decision"] = ENTER_NOW if execution_slot else "RESERVE_CAPACITY"
        payload["history_bootstrap_gate_applied"] = True
        payload["restored_paper_positions_considered"] = bool(
            book is not None and getattr(book, "open", {})
        )
        best.append(payload)

    return best[: max(0, int(limit))], errors


BUY_NOT_CERTIFIED_AT_READ = "BUY_NOT_CERTIFIED_AT_READ"
_UNCERTIFIED_NOTE = ("⚖ BUY not certified at read time (evidence withdrawn, expired or unavailable, or "
                     "another scan generation): WATCH research only.")


def decision_board(
    *,
    workspace: Mapping[str, Any] | None = None,
    market_state: str = "",
    sector_state: str = "",
    limit: int = 40,
) -> dict[str, Any]:
    """The ranked board. Reads the saved scan; never runs one."""
    if workspace is None:
        try:
            from product.recommendations_store import load_recommendations

            workspace = load_recommendations()
        except Exception:
            workspace = None

    if not workspace:
        return {
            "schema_version": SCHEMA_VERSION,
            "available": False,
            "state": "NO_DECISIONS",
            "reason": "No saved whole-market scan — nothing has been decided yet.",
            "scan_scanned_at": "",
            "decisions": [],
            "best_trades": [],
            "counts": {},
            "evidence_gaps": {},
            "thesis": {},
        }

    # A BUY on the board must be a BUY the authoritative scan read certifies NOW,
    # for this board's scan generation (cross-review C-8): saved recommendations
    # keep the verdict they were published with. Withdraw BEFORE enrichment, so
    # the write-once feature observation never freezes an uncertified BUY
    # (overnight review E-03).
    from product.scan_store import current_buy_certificate, withdraw_uncertified_cards
    certified = current_buy_certificate(str(workspace.get("scan_scanned_at") or ""))
    workspace = withdraw_uncertified_cards(workspace, certified)
    withdrawn_symbols = {str(c.get("symbol") or "").upper() for c in _cards(workspace)
                         if c.get("evidence_withdrawn")}
    decisions = decisions_from_workspace(
        workspace, market_state=market_state, sector_state=sector_state
    )
    ranked = rank(decisions)
    # Same live-signal inputs the Recommendations card pools, so the board and
    # the card show ONE win-probability estimate for a symbol, not two.
    live_inputs = {str(c.get("symbol") or "").upper(): c.get("win_inputs")
                   for c in _cards(workspace) if isinstance(c.get("win_inputs"), Mapping)}

    counts: dict[str, int] = {}
    gaps: dict[str, int] = {}
    all_rows: list[dict[str, Any]] = []
    demoted = 0
    withdrawn = 0
    for row in ranked:
        decision = row.decision
        intelligence = dict((decision.historical_evidence or {}).get("evidence_intelligence") or {})
        demotion = historical_demotion(intelligence) if decision.state == BUY else ""
        demoted_by = "HISTORICAL_NEGATIVE_EDGE" if demotion else ""
        if decision.state == BUY and not demotion and str(decision.symbol or "").upper() not in certified:
            demotion = _UNCERTIFIED_NOTE
            demoted_by = BUY_NOT_CERTIFIED_AT_READ
        shown_state = "WATCH" if demotion else decision.state
        demoted += 1 if demotion else 0
        # A card withdrawn before enrichment is a WATCH decision already; the row
        # still says what it was published as and why it is not a BUY now.
        was_withdrawn = (not demotion and decision.state != BUY
                         and str(decision.symbol or "").upper() in withdrawn_symbols)
        withdrawn += 1 if was_withdrawn else 0
        counts[shown_state] = counts.get(shown_state, 0) + 1
        for item in decision.missing_evidence:
            gaps[item.id] = gaps.get(item.id, 0) + 1
        payload = row.to_dict()
        payload["setup"] = decision.setup
        payload["entry"] = decision.entry
        payload["stop"] = decision.stop
        payload["target"] = decision.target
        payload["expected_R"] = decision.computed_expected_R
        payload["context_key"] = decision_context_key(decision)
        payload["evidence_counts"] = decision.evidence_counts()
        payload["why"] = ranking_explanation(row)
        payload["evidence_intelligence"] = intelligence
        try:
            from product.win_probability import estimate_win_probability

            payload["win_probability"] = estimate_win_probability(
                historical=intelligence,
                live=live_inputs.get(str(decision.symbol or "").upper()),
            )
        except Exception:
            payload["win_probability"] = None
        if demotion:
            payload["state"] = shown_state
            payload["engine_state"] = decision.state
            payload["demoted_by"] = demoted_by
            payload["why"] = f"{payload['why']} {demotion}".strip()
        elif was_withdrawn:
            payload["engine_state"] = BUY
            payload["demoted_by"] = BUY_NOT_CERTIFIED_AT_READ
            payload["why"] = f"{payload['why']} {_UNCERTIFIED_NOTE}".strip()
        try:
            from product.trading_thesis import decision_quality
            payload["trade_quality"] = decision_quality(
                decision,
                ranking_score=float(row.ranking_score),
            )
        except Exception:
            payload["trade_quality"] = {}
        all_rows.append(payload)
    rows = all_rows[: max(0, int(limit))]

    try:
        from product.trading_thesis import manifest as thesis_manifest
        thesis = thesis_manifest()
    except Exception:
        thesis = {}

    # Best trades are not inferred from tier labels alone. They are re-evaluated
    # through the exact PAPER_FORWARD candidate gates, including the history-first
    # prerequisite. Research/simulation still sees the full ranked decision board,
    # so evidence bootstrap remains possible without mislabelling a blocked name
    # as immediately executable.
    best_trades, best_trade_errors = _best_trades_from_production_thesis(
        workspace,
        all_rows,
        market_state=market_state,
        limit=5,
    )
    # Best trades are entries: only read-time certified BUYs (C-8).
    best_trades = [b for b in best_trades if str((b or {}).get("symbol") or "").upper() in certified]

    return {
        "schema_version": SCHEMA_VERSION,
        "available": True,
        "state": "DECIDED" if rows else "NO_CANDIDATES",
        "reason": "" if rows else "The scan completed and nothing qualified.",
        "scan_scanned_at": str(workspace.get("scan_scanned_at") or ""),
        "decisions": rows,
        "best_trades": best_trades,
        "best_trades_mode": "PAPER_ELIGIBLE_PRODUCTION_THESIS",
        "best_trades_errors": best_trade_errors,
        "thesis": thesis,
        "counts": counts,
        # Research-actionable BUY states remain available to historical replay.
        "actionable": sum(1 for r in ranked if r.decision.state == BUY) - demoted,
        "research_actionable": sum(1 for r in ranked if r.decision.state == BUY) - demoted,
        "historically_demoted": demoted + withdrawn,
        # Paper-actionable is the truth used by readiness/no-trade semantics.
        # Capacity reserves passed all entry gates but are not an execution slot.
        "paper_actionable": sum(
            1 for row in best_trades if bool(row.get("production_execution_slot"))
        ),
        # Every row shown as BUY (all ranks, not only the first ``limit``), so a
        # cached board can be re-certified exactly when served (recertify_board).
        "buy_symbols": sorted({str(r.get("symbol") or "").upper() for r in all_rows
                               if str(r.get("state") or "") == BUY}),
        "evidence_gaps": dict(sorted(gaps.items(), key=lambda kv: -kv[1])),
    }


def recertify_board(board: Mapping[str, Any] | None) -> Any:
    """A board re-checked against the CURRENT BUY certificate at serve time.

    The board is expensive and cached; a scan or evidence authority that changes
    after the build must not let the cache serve a withdrawn BUY, even for the
    one request that triggers the rebuild or while a rebuild is failing
    (overnight review E-01). Demotes every BUY row the current certificate does
    not hold, keeps the counts consistent and drops uncertified best trades.
    """
    if not isinstance(board, Mapping) or not board.get("available"):
        return board
    from product.scan_store import current_buy_certificate
    certified = current_buy_certificate(str(board.get("scan_scanned_at") or ""))
    out = dict(board)
    declared = board.get("buy_symbols")
    if not isinstance(declared, list):
        # A board without the BUY roster cannot be re-counted exactly: withhold
        # every BUY rather than serve one unverified.
        declared = [str(r.get("symbol") or "").upper() for r in board.get("decisions") or []
                    if isinstance(r, Mapping) and str(r.get("state") or "") == BUY]
    declared = {str(s).upper() for s in declared}
    withdrawn = {s for s in declared if s not in certified}
    rows = []
    for row in board.get("decisions") or []:
        if (isinstance(row, Mapping) and str(row.get("state") or "") == BUY
                and str(row.get("symbol") or "").upper() not in certified):
            row = dict(row)
            row["state"] = WATCH
            row["engine_state"] = row.get("engine_state") or BUY
            row["demoted_by"] = BUY_NOT_CERTIFIED_AT_READ
            row["why"] = f"{row.get('why') or ''} {_UNCERTIFIED_NOTE}".strip()
        rows.append(row)
    out["decisions"] = rows
    if withdrawn:
        n = len(withdrawn)
        counts = dict(board.get("counts") or {})
        counts[BUY] = max(0, int(counts.get(BUY, 0)) - n)
        if not counts[BUY]:
            counts.pop(BUY)
        counts[WATCH] = int(counts.get(WATCH, 0)) + n
        out["counts"] = counts
        for key in ("actionable", "research_actionable"):
            out[key] = max(0, int(board.get(key) or 0) - n)
        out["historically_demoted"] = int(board.get("historically_demoted") or 0) + n
        out["buy_symbols"] = sorted(declared - withdrawn)
    best = [b for b in board.get("best_trades") or []
            if isinstance(b, Mapping) and str(b.get("symbol") or "").upper() in certified]
    out["best_trades"] = best
    out["paper_actionable"] = sum(1 for b in best if bool(b.get("production_execution_slot")))
    return out


def _scan_membership(symbol: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """The whole-market scan record for a symbol, plus that scan's provenance."""
    try:
        from product.scan_store import load_scan

        payload = load_scan() or {}
    except Exception:
        return None, {}
    provenance = payload.get("provenance")
    provenance = dict(provenance) if isinstance(provenance, Mapping) else {}
    for row in payload.get("records") or []:
        if isinstance(row, Mapping) and str(row.get("symbol", "")).upper() == symbol:
            return dict(row), provenance
    return None, provenance


def _is_known_equity(symbol: str) -> bool | None:
    """True/False when the approved NSE universe can be read, else None."""
    try:
        from data.nse_universe import get_nse_universe

        return symbol in {str(s).upper() for s in (get_nse_universe() or [])}
    except Exception:
        return None


def _unshortlisted_view(symbol: str) -> dict[str, Any]:
    """Everything genuinely known about a name outside the shortlist.

    This is deliberately not a decision. It reports scan membership, the levels
    the scanner actually produced, and the session those prices came from, so
    the page can distinguish "evaluated and passed over" from "never looked at"
    from "not a tradable symbol" — three very different answers that all used
    to render as the same dead end.
    """
    row, provenance = _scan_membership(symbol)
    known = _is_known_equity(symbol)

    if row is not None:
        levels = {k: row.get(k) for k in
                  ("price", "entry", "stop", "target", "reward_risk",
                   "upside_pct", "downside_pct", "plan_complete", "plan_missing")}
        return {
            "schema_version": SCHEMA_VERSION,
            "available": False,
            "symbol": symbol,
            "stance": "NOT_SHORTLISTED",
            "in_latest_scan": True,
            "known_equity": True,
            "reason": (
                "This name was evaluated in the latest whole-market scan but did "
                "not reach the shortlist."
            ),
            "scan_status": row.get("status") or "",
            "scan_verdict": row.get("verdict") or "",
            "score": row.get("score"),
            "signals": list(row.get("signals") or []),
            "scan_reasons": list(row.get("reasons") or []),
            "why": row.get("why") or "",
            "levels": levels,
            "provenance": provenance,
        }

    if known is False:
        return {
            "schema_version": SCHEMA_VERSION,
            "available": False,
            "symbol": symbol,
            "stance": "NOT_A_TRADABLE_SYMBOL",
            "in_latest_scan": False,
            "known_equity": False,
            "reason": "This symbol is not in the approved NSE equity universe.",
            "provenance": provenance,
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "available": False,
        "symbol": symbol,
        "stance": "NOT_EVALUATED",
        "in_latest_scan": False,
        "known_equity": known,
        "reason": (
            "This name is in the approved universe but is absent from the latest "
            "whole-market scan, so nothing has been evaluated for it yet."
            if known
            else "The approved NSE universe could not be read, so membership is unknown."
        ),
        "provenance": provenance,
    }


def decision_why(
    symbol: str,
    *,
    workspace: Mapping[str, Any] | None = None,
    market_state: str = "",
    sector_state: str = "",
) -> dict[str, Any]:
    """The WHY THIS DECISION payload for one name, or an honest absence."""
    wanted = str(symbol or "").strip().upper()
    if not wanted:
        raise ValueError("a symbol is required")

    if workspace is None:
        try:
            from product.recommendations_store import load_recommendations

            workspace = load_recommendations()
        except Exception:
            workspace = None

    # The same read-time certificate as the board, before enrichment: a withdrawn
    # BUY is explained as the WATCH it is now (overnight review E-03).
    from product.scan_store import current_buy_certificate, withdraw_uncertified_cards
    read_workspace = withdraw_uncertified_cards(
        workspace, current_buy_certificate(str((workspace or {}).get("scan_scanned_at") or "")))
    decisions = decisions_from_workspace(
        read_workspace, market_state=market_state, sector_state=sector_state
    )
    match = next((d for d in decisions if d.symbol == wanted), None)
    if match is None:
        # The recommendations workspace is a filtered shortlist. A name absent
        # from it may still have been fully evaluated by the whole-market scan,
        # in which case the desk knows its levels, score and signals. Reporting
        # "nothing decided" there discards real evidence the system holds.
        return _unshortlisted_view(wanted)

    ranked = rank([match])[0]
    payload = explain(match)
    payload.update({
        "schema_version": SCHEMA_VERSION,
        "available": True,
        "scan_scanned_at": str((workspace or {}).get("scan_scanned_at") or ""),
        "ranking": ranked.to_dict(),
        "ranking_explanation": ranking_explanation(ranked),
        "evidence_intelligence": dict(
            (match.historical_evidence or {}).get("evidence_intelligence") or {}
        ),
        "unfilled_sections": missing_sections(payload),
    })
    # Preserve the immutable research assessment/rank; show the current frozen
    # committee judgment separately so a setup BUY is not a trade instruction.
    from product.recommendation_truth import project_workspace_truth
    projected = project_workspace_truth(workspace or {})
    truth_cards = [card for cat in projected.get("categories") or [] for card in cat.get("cards") or []]
    truth_cards += list((projected.get("lifecycle") or {}).get("active") or [])
    truth = next((card for card in truth_cards if str(card.get("symbol") or "").upper() == wanted), {})
    payload["committee"] = {
        "decision": truth.get("canonical_decision", "NO_JUDGMENT"),
        "status": truth.get("decision_truth_status", "SCAN_LINEAGE_UNAVAILABLE"),
        "reason": truth.get("decision_reason_code") or "",
        "decision_id": truth.get("decision_id"),
        "scan_run_id": truth.get("decision_scan_run_id"),
        "execution_state": truth.get("canonical_execution_state") or "",
    }
    return payload
