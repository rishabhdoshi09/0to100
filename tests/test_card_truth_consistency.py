"""One canonical truth per recommendation card (AEROFLEX regression, 2026-12-25).

The production card for one symbol carried: a last price below its own stop yet
a WATCH card with a "what would change our mind: closes below the stop" line; an
"upside to target" measured from the last price while reward:risk was measured
from the entry; a second, wider stop from the stop engine shown as "Stop"; a
0-100 component score printed over its 30-point weight; a percent hit rate next
to a 0-1 pooled probability; a strategy its own edge timeline called retired,
labelled the active champion; "Moderate" evidence of a negative payoff; and a
trade plan reading "Buy N shares".

All values below are synthetic (public repo: no vendor prices).
"""
from __future__ import annotations

import pytest

from product import card_truth as CT
from product.decision import AVOID, BUY, WATCH
from product.decision_adapter import decision_from_card


def _card(**overrides) -> dict:
    card = {
        "symbol": "SYNTH",
        "reco_tier": "watch",
        "primary_thesis": "VCP + sector leadership",
        "score": 47.0,
        "quality_score": 30.0,
        "entry": 100.0,
        "stop": 92.0,
        "target": 116.0,
        "cmp": 91.0,                       # last price already below the stop
        "upside_to_target_pct": 27.5,      # target vs CMP (the misleading one)
        "upside_from_entry_pct": -9.0,     # CMP vs entry (a distance, not upside)
        "holding_limit_sessions": 10,
        "horizon": "swing · days to weeks",
        "canonical_decision": "NO_JUDGMENT",
        "what_changes_mind": ["Price closes below 92"],
        "evidence_grade": "Moderate",
        "evidence_panel": {"p_win": 18.0, "ev_lb_pct": -2.0, "sample_size": 700},
        "win_probability": {"p_win": 0.197, "low_80": 0.15, "high_80": 0.25,
                            "effective_n": 104.5, "label": "ESTIMATED"},
        "stop_plan": {"recommended_stop": 90.0, "text": "Stop 90.00 (10.0% below entry) by noise envelope"},
        "evidence_scorecard": {"score": 38.5, "components": [
            {"id": "price_structure", "score": 96.2, "max_points": 30.0}]},
        "case": {"setup_quality": {"score": 58.0, "scale": 100},
                 "edge": {"profile": "DEAD", "line": "edge state: DEAD"}},
        "methods": [{"id": "trend", "label": "Trend", "status": "pass"}],
        "families": [{"id": "price_leadership", "status": "pass"}],
        "dd_status": "",
    }
    card.update(overrides)
    return card


# ── setup invalidated by price ─────────────────────────────────────────────

def test_price_at_or_below_stop_is_invalidated_and_avoid():
    truth = CT.assess(_card())
    assert truth["setup_state"] == CT.SETUP_INVALIDATED
    assert truth["classification"] == CT.AVOID
    assert truth["actionable"] is False
    assert "invalidated" in truth["headline"].lower()


def test_invalidated_card_has_no_upside_to_target_and_says_triggered():
    patch = CT.reconcile_card(_card())
    assert patch["upside_to_target_pct"] is None
    assert patch["what_changes_mind"][0].startswith("ALREADY TRIGGERED")
    assert patch["opportunity_label"] == CT.AVOID
    assert "Do not act" in patch["next_step"]


def test_adapter_and_board_agree_an_invalidated_setup_is_avoid():
    decision = decision_from_card(_card(case={}))
    assert decision.state == AVOID
    ids = {e.id for e in decision.conflicting_evidence}
    assert "setup:invalidated" in ids
    assert decision.provenance["card_classification"] == CT.AVOID


def test_price_above_stop_keeps_the_setup_active():
    truth = CT.assess(_card(cmp=97.0, case={}))
    assert truth["setup_state"] == CT.SETUP_ACTIVE
    assert truth["classification"] == CT.WATCH


def test_no_price_is_not_invented_into_an_invalidation():
    card = _card(case={})
    card.pop("cmp")
    truth = CT.assess(card)
    assert truth["setup_state"] == CT.SETUP_ACTIVE
    assert truth["levels"]["cmp_to_target_pct"] is None


# ── upside measured against the plan's own entry ───────────────────────────

def test_plan_reward_and_reward_risk_share_the_entry_basis():
    lv = CT.levels(_card(cmp=97.0))
    assert lv["plan_reward_pct"] == pytest.approx(16.0)       # 116 / 100
    assert lv["plan_risk_pct"] == pytest.approx(8.0)          # 92 / 100
    assert lv["reward_risk"] == pytest.approx(2.0)
    assert lv["cmp_vs_entry_pct"] == pytest.approx(-3.0)      # distance, labelled as such
    assert lv["cmp_to_target_pct"] == pytest.approx(19.59, abs=0.01)


def test_inconsistent_levels_are_avoid_not_a_plan():
    truth = CT.assess(_card(stop=105.0, cmp=101.0, case={}))
    assert truth["setup_state"] == CT.SETUP_LEVELS_INVALID
    assert truth["classification"] == CT.AVOID


# ── one stop ───────────────────────────────────────────────────────────────

def test_stop_engine_stop_is_advisory_and_the_plan_stop_is_single():
    card = _card(cmp=97.0)
    patch = CT.reconcile_card(card)
    truth = patch["decision_truth"]
    assert truth["levels"]["stop"] == 92.0
    assert truth["advisory_stop"]["value"] == 90.0
    assert truth["advisory_stop"]["authoritative"] is False
    assert patch["stop_plan"]["authoritative"] is False
    assert patch["stop_plan"]["plan_stop"] == 92.0
    assert patch["stop_plan"]["text"].startswith(CT.ADVISORY_STOP_PREFIX)
    # idempotent: reconciling twice does not double-prefix
    again = CT.reconcile_card({**card, **patch})
    assert again["stop_plan"]["text"].count(CT.ADVISORY_STOP_PREFIX) == 1


# ── scales ─────────────────────────────────────────────────────────────────

def test_every_score_states_its_scale_and_none_is_a_probability():
    scores = CT.assess(_card())["scores"]
    assert {s["id"] for s in scores} == {
        "scanner_score", "evidence_score", "method_quality", "case_setup_quality"}
    for s in scores:
        assert s["scale"] == "0-100"
        assert s["is_probability"] is False


def test_the_only_probability_is_a_fraction_and_not_calibrated_when_estimated():
    prob = CT.assess(_card())["probability"]
    assert prob["scale"] == "0-1"
    assert 0.0 <= prob["value"] <= 1.0
    assert prob["calibrated"] is False
    assert CT.assess(_card(win_probability={"p_win": 0.6, "effective_n": 40,
                                            "label": "MEASURED"}))["probability"]["calibrated"] is True


def test_percent_or_empty_probability_is_unmeasured_not_rescaled():
    prob = CT.assess(_card(win_probability={"p_win": 18.0, "effective_n": 10}))["probability"]
    assert prob["value"] is None and prob["label"] == "UNMEASURED"


def test_negative_payoff_is_not_moderate_evidence():
    patch = CT.reconcile_card(_card(cmp=97.0))
    assert patch["evidence_grade"] == "Moderate sample · payoff negative"


# ── retired strategy ───────────────────────────────────────────────────────

def test_retired_strategy_is_shadow_and_never_actionable():
    truth = CT.assess(_card(cmp=97.0, canonical_decision="BUY"))
    assert truth["strategy_status"] == CT.STRATEGY_RETIRED
    assert truth["classification"] == CT.SHADOW
    assert truth["actionable"] is False


def test_adapter_never_turns_a_retired_strategy_into_a_buy():
    decision = decision_from_card(_card(cmp=97.0, reco_tier="high_conviction",
                                        canonical_decision="", allows_recommend=True))
    assert decision.state == WATCH
    assert "strategy:retired" in {e.id for e in decision.conflicting_evidence}


def test_committee_buy_with_live_strategy_is_validated():
    card = _card(cmp=97.0, canonical_decision="BUY",
                 case={"edge": {"profile": "STABLE"}})
    truth = CT.assess(card)
    assert truth["classification"] == CT.VALIDATED
    assert decision_from_card(card).state == BUY


def test_watch_card_never_becomes_validated_or_exploration_by_itself():
    truth = CT.assess(_card(cmp=97.0, case={}))
    assert truth["classification"] == CT.WATCH
    assert "Not a buy" in truth["headline"]
    assert CT.assess(_card(cmp=97.0, case={}, edge_gated=True))["classification"] == CT.EXPLORATION


def test_reconcile_only_relabels_never_promotes():
    for overrides in ({}, {"cmp": 97.0}, {"cmp": 97.0, "case": {}}):
        patch = CT.reconcile_card(_card(**overrides))
        assert patch["decision_truth"]["actionable"] is False
        assert "canonical_decision" not in patch and "action_badge" not in patch


# ── trade plan ─────────────────────────────────────────────────────────────

def _plan(**kw):
    from product.trade_plan import build_trade_plan

    return build_trade_plan(
        "SYNTH", 100.0, 92.0, 116.0, capital=1_000_000.0,
        sizer=lambda e, s, capital, risk_pct: {"qty": 100, "invested": 10_000.0,
                                               "max_loss": 800.0, "capped": False},
        **kw,
    )


def test_trade_plan_refuses_an_invalidated_setup():
    plan = _plan(last_price=91.0)
    assert plan.tradeable is False
    assert plan.qty == 0
    assert "invalidated" in plan.reason


def test_trade_plan_text_is_sizing_not_a_buy_instruction():
    plan = _plan(last_price=97.0)
    assert plan.tradeable is True
    assert not plan.summary.startswith("Buy")
    assert plan.summary.startswith("Size if entered")


# ── win probability ────────────────────────────────────────────────────────

def test_mostly_counterfactual_analogs_are_not_called_historical_replay():
    from product.win_probability import estimate_win_probability

    out = estimate_win_probability(historical={
        "positive_rate": 0.2, "effective_n": 50,
        "evidence_lane_counts": {"FORWARD_COUNTERFACTUAL": 47, "HISTORICAL_REPLAY": 3},
    })
    assert "historical replay" not in out["text"]
    assert "counterfactual" in out["text"]


def test_board_and_card_pool_the_same_win_probability_inputs(monkeypatch, tmp_path):
    from product.decision_service import decision_board
    from product.win_probability import estimate_win_probability

    class _All(set):
        def __contains__(self, _item):
            return True

    monkeypatch.setattr("product.scan_store.current_buy_certificate", lambda _at: _All())
    monkeypatch.setenv("QT_CONDITIONAL_EVIDENCE", str(tmp_path / "cond.json"))
    monkeypatch.setenv("QT_LEARNING_POLICIES", str(tmp_path / "policies.json"))
    inputs = {"p_win": 18.0, "ev_n": 700, "ev_n_eff": 350.0, "ev_last_outcome": "2026-01-01"}
    card = _card(cmp=97.0, case={}, win_inputs=inputs, scan_scanned_at="2026-09-12T03:00:00+00:00")
    board = decision_board(workspace={"schema_version": 4, "scan_scanned_at": "2026-09-12T03:00:00+00:00",
                                      "categories": [{"id": "super_trends", "cards": [card]}]})
    row = board["decisions"][0]
    sources = {s["source"] for s in (row["win_probability"] or {}).get("sources") or []}
    assert "LIVE_SIGNALS" in sources
    expected = estimate_win_probability(historical=row["evidence_intelligence"], live=inputs)
    assert row["win_probability"]["p_win"] == expected["p_win"]
