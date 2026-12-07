"""Learning lane: keep forward paper evidence flowing when production takes nothing.

Owner 2026-11-11: "don't stop taking paper trades" -- the first live cycle saw
107 names and entered 0 (94 LOW_QUALITY_SETUP).
"""
from __future__ import annotations

import product.paper_autopilot as PA


def _decision(symbol, *, reason=PA.LOW_QUALITY_SETUP, entry_state="ready", score=70.0, chase=False):
    card = {"symbol": symbol, "entry_state": entry_state, "score": score, "chase_risk": chase,
            "reco_tier": "watch"}
    return PA.AutopilotDecision(symbol, PA.WATCH, reason, card=card)


def _enter(card):
    return PA.AutopilotDecision(card["symbol"], PA.ENTER_NOW, "OK", card=card, selection_score=1.0)


def test_risk_override_can_only_lower_risk():
    assert PA._risk_pct_for({"exploration_risk_pct": 0.5}) == 0.5
    assert PA._risk_pct_for({"exploration_risk_pct": 3.0}) == PA.DEFAULT_RISK_PCT
    assert PA._risk_pct_for({"exploration_risk_pct": "x"}) == PA.DEFAULT_RISK_PCT
    assert PA._risk_pct_for({}) == PA.DEFAULT_RISK_PCT


def test_best_ready_research_name_is_reevaluated_at_half_risk(tmp_path):
    seen = []

    def evaluate(card):
        seen.append(card)
        return _enter(card)

    decisions = [_decision("LOW", score=50), _decision("BEST", score=80),
                 _decision("EXT", score=99, entry_state="extended"),
                 _decision("CHASE", score=98, chase=True),
                 _decision("DD", score=97, reason=PA.DD_GATE_FAILED)]
    pick = PA._exploration_pick(decisions, day="2026-11-11", evaluate=evaluate,
                                path=tmp_path / "x.json")
    assert pick.symbol == "BEST" and pick.policy_effect == PA.EXPLORATION
    probe = seen[0]
    assert probe["reco_tier"] == "good_setup" and probe["lane"] == PA.EXPLORATION
    assert probe["exploration_risk_pct"] == PA.EXPLORATION_RISK_PCT


def test_other_gates_still_apply_and_daily_budget_holds(tmp_path):
    path = tmp_path / "x.json"
    blocked = lambda card: PA.AutopilotDecision(card["symbol"], PA.BLOCK, "MAX_PORTFOLIO_RISK", card=card)
    assert PA._exploration_pick([_decision("A")], day="2026-11-11", evaluate=blocked, path=path) is None
    PA._record_exploration("2026-11-11", "A", path=path)
    assert PA._exploration_taken("2026-11-11", path=path) == ["A"]
    assert PA._exploration_pick([_decision("B")], day="2026-11-11", evaluate=_enter, path=path) is None
    assert PA._exploration_pick([_decision("B")], day="2026-11-12", evaluate=_enter, path=path).symbol == "B"


def test_owner_can_switch_the_lane_off(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_PAPER_EXPLORATION", "0")
    assert PA._exploration_pick([_decision("A")], day="2026-11-11", evaluate=_enter,
                                path=tmp_path / "x.json") is None


def test_history_gate_pending_names_are_explored_first(tmp_path):
    decisions = [_decision("WATCHY", score=95),
                 _decision("RPEL", score=81, reason="HISTORICAL_EVIDENCE_PENDING"),
                 _decision("MISMATCH", score=99, reason="HISTORICAL_EVIDENCE_PENDING"),
                 _decision("BAD", score=99, reason="EMPIRICAL_GATE_FAILED")]
    decisions[1].detail = "history-first paper gate pending · HISTORICAL_UNPROVEN · paper_ready_setups=0"
    decisions[2].detail = "history-first paper gate pending · HISTORICAL_GENERATION_MISMATCH · paper_ready_setups=0"
    pick = PA._exploration_pick(decisions, day="2026-11-11", evaluate=_enter, path=tmp_path / "x.json")
    assert pick.symbol == "RPEL"                      # unproven: explored; mismatch: never


def test_exploration_considers_names_after_three_unfillable_plans(tmp_path):
    decisions = [_decision(symbol, score=100 - i) for i, symbol in enumerate(("A", "B", "C", "D"))]
    for decision in decisions:
        decision.card.update(entry=100, stop=95, target=110, cmp=99, volume_ratio=2)
    decisions[-1].card["cmp"] = 100
    pick = PA._exploration_pick(
        decisions, day="2026-11-26", path=tmp_path / "quota.json",
        evaluate=lambda card: PA.evaluate_candidate(card, book=None),
    )
    assert pick.symbol == "D" and pick.card["lane"] == PA.EXPLORATION
    assert decisions[-1].card["reco_tier"] == "watch"


def test_only_confirmed_shared_empirical_source_counts_as_one_caution():
    card = {"symbol": "TCS", "entry": 100, "stop": 95, "target": 110, "cmp": 100,
            "volume_ratio": 2, "entry_state": "ready", "reco_tier": "good_setup",
            "methods": [{"id": name, "status": "fail", "outcome_source": "signal_log"}
                        for name in ("ev", "case")]}
    evaluate = lambda **changes: PA.evaluate_candidate({**card, **changes}, book=None)
    assert evaluate().reason_code == PA.EMPIRICAL_GATE_FAILED
    assert evaluate(lane=PA.EXPLORATION).decision == PA.ENTER_NOW
    assert evaluate(lane=PA.EXPLORATION, cmp=None).reason_code == PA.WAIT_FOR_ENTRY
    assert evaluate(lane=PA.EXPLORATION, empirical_block=True).reason_code == PA.EMPIRICAL_GATE_FAILED
    card["methods"][1].pop("outcome_source")
    assert evaluate(lane=PA.EXPLORATION).reason_code == PA.EMPIRICAL_GATE_FAILED


# --- Owner 2026-12-03: "take equity trades in order to learn", Rs 1 crore paper ---

def test_learning_lane_limits_default_to_one_a_day_at_half_risk(monkeypatch):
    monkeypatch.delenv("QT_PAPER_EXPLORATION_RISK_PCT", raising=False)
    monkeypatch.delenv("QT_PAPER_EXPLORATION_MAX_PER_DAY", raising=False)
    assert PA.exploration_risk_pct() == PA.EXPLORATION_RISK_PCT == 0.5
    assert PA.exploration_max_per_day() == PA.EXPLORATION_MAX_PER_DAY == 1


def test_learning_lane_risk_is_configurable_but_never_above_the_one_percent_rule(monkeypatch):
    monkeypatch.setenv("QT_PAPER_EXPLORATION_RISK_PCT", "1.0")
    assert PA.exploration_risk_pct() == 1.0
    monkeypatch.setenv("QT_PAPER_EXPLORATION_RISK_PCT", "0.75")
    assert PA.exploration_risk_pct() == 0.75
    for bad in ("1.01", "3", "0", "-1", "nan", "inf", "x", ""):
        monkeypatch.setenv("QT_PAPER_EXPLORATION_RISK_PCT", bad)
        assert PA.exploration_risk_pct() == PA.EXPLORATION_RISK_PCT, bad
    # and the sizing clamp still holds whatever the card asks for
    assert PA._risk_pct_for({"exploration_risk_pct": 1.0}) == PA.DEFAULT_RISK_PCT == 1.0


def test_learning_lane_daily_quota_is_configurable_within_a_ceiling(monkeypatch):
    monkeypatch.setenv("QT_PAPER_EXPLORATION_MAX_PER_DAY", "5")
    assert PA.exploration_max_per_day() == 5
    monkeypatch.setenv("QT_PAPER_EXPLORATION_MAX_PER_DAY", "0")
    assert PA.exploration_max_per_day() == 0
    for bad in ("21", "500", "-1", "2.5", "x", ""):
        monkeypatch.setenv("QT_PAPER_EXPLORATION_MAX_PER_DAY", bad)
        assert PA.exploration_max_per_day() == PA.EXPLORATION_MAX_PER_DAY, bad


def test_configured_quota_and_risk_reach_the_pick(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_PAPER_EXPLORATION_MAX_PER_DAY", "2")
    monkeypatch.setenv("QT_PAPER_EXPLORATION_RISK_PCT", "1.0")
    path = tmp_path / "quota.json"
    seen = []

    def evaluate(card):
        seen.append(card)
        return _enter(card)

    PA._record_exploration("2026-12-03", "A", path=path)
    pick = PA._exploration_pick([_decision("B")], day="2026-12-03", evaluate=evaluate, path=path)
    assert pick.symbol == "B" and seen[-1]["exploration_risk_pct"] == 1.0
    assert "1% risk" in pick.detail
    PA._record_exploration("2026-12-03", "B", path=path)
    assert PA._exploration_pick([_decision("C")], day="2026-12-03", evaluate=evaluate, path=path) is None


def test_zero_quota_switches_the_lane_off(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_PAPER_EXPLORATION_MAX_PER_DAY", "0")
    assert PA._exploration_pick([_decision("A")], day="2026-12-03", evaluate=_enter,
                                path=tmp_path / "x.json") is None


def test_commit_time_quota_uses_the_configured_limit():
    import inspect
    src = inspect.getsource(PA)
    assert ">= exploration_max_per_day()" in src
    assert ">= EXPLORATION_MAX_PER_DAY\n" not in src and ">= EXPLORATION_MAX_PER_DAY:" not in src
