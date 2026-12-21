"""The exploration lane as an independent, bucketed paper lane (22 Dec 2026).

21 Dec 2026: 90 candidates, all watch-tier, none "ready" -> the old fallback (only when the production ranking was empty,
one name, scan-ready only) took nothing, and lifetime equity participation stayed at one trade.
"""
from __future__ import annotations

import pytest

import product.paper_autopilot as PA
from product import restriction_taxonomy as RT


def _decision(symbol, *, reason=PA.LOW_QUALITY_SETUP, entry_state="ready", score=70.0, entry=100.0, last=None,
              stop=95.0, target=112.0, policy_n=None, **card_extra):
    card = {"symbol": symbol, "entry_state": entry_state, "score": score, "reco_tier": "watch", "verdict": "WATCH",
            "entry": entry, "stop": stop, "target": target, "cmp": last if last is not None else entry, **card_extra}
    d = PA.AutopilotDecision(symbol, PA.WATCH if reason == PA.LOW_QUALITY_SETUP else PA.BLOCK, reason, card=card)
    if policy_n is not None:
        d.breakdown = {"parts": [{"key": "empirical_policy", "points": -50.0, "source": f"BLOCK n={policy_n} edge=-0.5"}]}
    return d


def _enter(card):
    return PA.AutopilotDecision(card["symbol"], PA.ENTER_NOW, "OK", card=card, selection_score=1.0)


@pytest.fixture()
def five_a_day(monkeypatch):
    monkeypatch.setenv("QT_PAPER_EXPLORATION_MAX_PER_DAY", "5")


def test_several_picks_a_cycle_within_bucket_maxima_and_the_daily_cap(tmp_path, five_a_day):
    ds = [_decision(f"R{i}", score=90 - i) for i in range(6)]                       # six technically ready names
    ds += [_decision(f"T{i}", entry_state="near_setup", last=100.05, score=50 - i) for i in range(3)]   # trigger crossed
    picks = PA._exploration_picks(ds, day="2026-12-22", evaluate=_enter, path=tmp_path / "q.json")
    syms = [p.symbol for p in picks]
    best = [p for p in picks if p.card["exploration_bucket"] == "BEST_AVAILABLE"]
    assert len(best) == 4 and len(picks) == 5 and syms[-1].startswith("T")            # 4 best (bucket max) + 1 triggered = cap 5
    logs = [p.card["exploration_selection"] for p in best]
    assert [g["draw"] for g in logs] == [0, 1, 2, 3] and all(0 < g["propensity"] <= 1 for g in logs)
    assert logs[0]["available"] == ["R0", "R1", "R2", "R3", "R4", "R5"] and logs[0]["policy"] == PA.SELECTION_POLICY
    again = PA._exploration_picks(ds, day="2026-12-22", evaluate=_enter, path=tmp_path / "q2.json")
    assert [p.symbol for p in again] == syms                                         # same inputs, same draws (seeded)
    assert all(p.policy_effect == PA.EXPLORATION and p.card["lane"] == PA.EXPLORATION for p in picks)
    assert picks[-1].card["exploration_source"] == "TRIGGER_CROSSED" and picks[-1].card["exploration_bucket"] == "TRIGGERED_REJECTION"


def test_the_lane_no_longer_waits_for_an_empty_production_ranking(tmp_path, five_a_day):
    ds = [_decision("TAKEN_BY_PRODUCTION"), _decision("B", score=60)]
    picks = PA._exploration_picks(ds, day="2026-12-22", evaluate=_enter, path=tmp_path / "q.json",
                                  exclude=["TAKEN_BY_PRODUCTION"])
    assert [p.symbol for p in picks] == ["B"]


@pytest.mark.parametrize("last,ok", [(100.0, True), (100.09, True), (99.9, False), (100.5, False)])
def test_a_rejected_name_is_explored_only_when_the_market_traded_through_its_buy_stop(tmp_path, five_a_day, last, ok):
    ds = [_decision("N", entry_state="near_setup", last=last)]
    picks = PA._exploration_picks(ds, day="2026-12-22", evaluate=_enter, path=tmp_path / "q.json")
    assert bool(picks) is ok


@pytest.mark.parametrize("reason,n,ok", [
    (PA.LOW_QUALITY_SETUP, None, True),
    (PA.EVIDENCE_POLICY_BLOCK, 12, True),           # a learned block on 12 outcomes is unproven
    (PA.EVIDENCE_POLICY_BLOCK, 40, False),          # 40 outcomes: established, never challenged
    (PA.EMPIRICAL_GATE_FAILED, None, False),
    (PA.DATA_UNAVAILABLE, None, False),
    (PA.STALE_RECOMMENDATION, None, False),
    (PA.LIQUIDITY_FAILED, None, False),
    (PA.MAX_PORTFOLIO_RISK, None, False),
    (PA.DD_GATE_FAILED, None, False),
    ("SOMETHING_NEW", None, False),                  # unknown codes fail closed
])
def test_only_unproven_preferences_are_challenged(tmp_path, five_a_day, reason, n, ok):
    picks = PA._exploration_picks([_decision("X", reason=reason, policy_n=n)], day="2026-12-22", evaluate=_enter,
                                  path=tmp_path / "q.json")
    assert bool(picks) is ok


def test_the_shared_budget_with_options_and_futures_and_bucket_maxima_hold_across_cycles(tmp_path, five_a_day):
    q = tmp_path / "q.json"
    for k in ("NIFTY26DEC24000CE", "BANKNIFTY26DEC52000PE", "NIFTY26DEC23800PE"):
        assert PA._record_exploration("2026-12-22", k, path=q)                     # F&O took three of the five
    ds = [_decision(f"R{i}", score=90 - i) for i in range(4)]
    assert len(PA._exploration_picks(ds, day="2026-12-22", evaluate=_enter, path=q)) == 2
    q2 = tmp_path / "q2.json"
    for i in range(4):
        PA._record_exploration("2026-12-22", f"B{i}", path=q2, bucket="BEST_AVAILABLE")
    ds = [_decision("R9"), _decision("T9", entry_state="watch", last=100.02)]
    assert [p.symbol for p in PA._exploration_picks(ds, day="2026-12-22", evaluate=_enter, path=q2)] == ["T9"]
    assert PA._exploration_taken("2026-12-22", path=q2)[0] == "B0|BEST_AVAILABLE"


def test_every_gate_still_runs_and_the_card_is_never_relabelled(tmp_path, five_a_day):
    seen = []

    def evaluate(card):
        seen.append(card)
        return PA.AutopilotDecision(card["symbol"], PA.BLOCK, "MAX_POSITIONS", card=card)
    d = _decision("A")
    assert PA._exploration_picks([d], day="2026-12-22", evaluate=evaluate, path=tmp_path / "q.json") == []
    assert seen and seen[0]["lane"] == PA.EXPLORATION and seen[0]["verdict"] == "WATCH"
    assert d.card["reco_tier"] == "watch" and "lane" not in d.card                  # the original card is untouched


def test_discovered_strategies_have_their_own_bucket(tmp_path, five_a_day):
    ds = [_decision(f"D{i}", discovered_strategy="LEAD-X1", score=80 - i) for i in range(3)]
    picks = PA._exploration_picks(ds, day="2026-12-22", evaluate=_enter, path=tmp_path / "q.json")
    assert [p.card["exploration_bucket"] for p in picks] == ["NEW_STRATEGY", "NEW_STRATEGY"]


def test_restriction_classes():
    assert RT.classify("LOW_QUALITY_SETUP") == RT.UNPROVEN_PREFERENCE
    assert RT.classify("HISTORICAL_EVIDENCE_PENDING") == RT.UNPROVEN_PREFERENCE
    assert RT.classify("EVIDENCE_POLICY_BLOCK", sample_size=8) == RT.UNPROVEN_PREFERENCE
    assert RT.classify("EVIDENCE_POLICY_BLOCK", sample_size=30) == RT.STATISTICALLY_ESTABLISHED
    assert RT.classify("WAIT_FOR_ENTRY") == RT.LIQUIDITY_EXECUTION
    assert RT.classify("SECTOR_CAP") == RT.PORTFOLIO_CAPITAL
    assert RT.classify("PREVIOUS_CLOSE_UNCONFIRMED") == RT.DATA_INTEGRITY
    assert RT.classify("") == RT.DATA_INTEGRITY and RT.classify("NEVER_SEEN") == RT.DATA_INTEGRITY
    s = RT.summarise([{"reason_code": "LOW_QUALITY_SETUP"}] * 90)
    assert s[RT.UNPROVEN_PREFERENCE] == {"count": 90, "codes": {"LOW_QUALITY_SETUP": 90}}


def test_the_history_first_gate_is_not_called_a_learned_policy():
    from product.decision_context import explain
    gate = {"final_effect": "BLOCK", "sample_size": 0, "blocking": [{"policy_id": "AUTONOMOUS_HISTORY_FIRST_GATE"}]}
    learned = {"final_effect": "BLOCK", "sample_size": 41, "blocking": [{"policy_id": "P7"}]}
    a = explain(decision="WATCH", reason_code="LOW_QUALITY_SETUP", card={"symbol": "A"}, context={}, policy=gate, breakdown={})
    b = explain(decision="WATCH", reason_code="LOW_QUALITY_SETUP", card={"symbol": "A"}, context={}, policy=learned, breakdown={})
    assert "history-first gate (no reproduced evidence yet)" in a["minus"] and not any("learned policy" in m for m in a["minus"])
    assert "learned policy BLOCK n=41" in b["minus"]


# ------------------------------------------------------------------------------------------- armed buy-stops --
from datetime import datetime, timedelta, timezone  # noqa: E402

IST = timezone(timedelta(hours=5, minutes=30))
NOW = datetime(2026, 12, 22, 10, 30, tzinfo=IST)
ARM = datetime(2026, 12, 22, 9, 45, tzinfo=IST)


def _bars(*rows):
    return [{"timestamp": (NOW - timedelta(minutes=m)).isoformat(), "open": o, "high": h, "low": lo, "close": c}
            for m, o, h, lo, c in rows]


def test_an_armed_buy_stop_fills_at_the_entry_on_an_observed_bar():
    card = {"symbol": "N", "entry": 100.0, "stop": 95.0, "target": 112.0}
    hit = PA._armed_cross(card, bars=_bars((12, 99.5, 99.9, 99.4, 99.8), (11, 99.8, 100.3, 99.7, 100.2), (5, 100.2, 100.6, 100.0, 100.5)),
                          arm_at=ARM, now=NOW)
    assert hit == {"filled_bar": (NOW - timedelta(minutes=11)).isoformat(), "fill": 100.0}


@pytest.mark.parametrize("rows,stat", [
    (((8, 100.4, 101.0, 100.3, 100.9),), "armed_skipped_gap_through"),                 # opened above the stop-entry
    (((9, 99.9, 100.2, 99.8, 100.1), (4, 100.0, 100.1, 94.9, 95.2)), "armed_skipped_stop_touched"),
    (((40, 99.9, 100.5, 99.8, 100.2),), None),                                            # outside the 20-minute window
])
def test_gaps_old_crosses_and_already_stopped_orders_never_open(rows, stat):
    PA.ARMED_STATS.clear()
    card = {"symbol": "N", "entry": 100.0, "stop": 95.0, "target": 112.0}
    assert PA._armed_cross(card, bars=_bars(*rows), arm_at=ARM, now=NOW) is None
    assert (PA.ARMED_STATS.get(stat, 0) == 1) if stat else not PA.ARMED_STATS


def test_a_cross_before_the_plan_existed_is_not_an_armed_fill():
    card = {"symbol": "N", "entry": 100.0, "stop": 95.0, "target": 112.0}
    late_arm = NOW - timedelta(minutes=3)
    assert PA._armed_cross(card, bars=_bars((10, 99.9, 100.4, 99.8, 100.3)), arm_at=late_arm, now=NOW) is None


def test_the_lane_uses_the_armed_reader_for_rejected_near_setup_names(tmp_path, five_a_day):
    seen = []
    armed = lambda card: (seen.append(card["symbol"]), {"filled_bar": "t", "fill": card["entry"]})[1] if card["symbol"] == "A" else None
    ds = [_decision("A", entry_state="near_setup", last=99.0), _decision("B", entry_state="watch", last=98.0)]
    picks = PA._exploration_picks(ds, day="2026-12-22", evaluate=_enter, path=tmp_path / "q.json", armed=armed)
    assert [p.symbol for p in picks] == ["A"] and picks[0].card["exploration_source"] == "ARMED_BUY_STOP"
    assert picks[0].card["cmp"] == 100.0 and picks[0].card["exploration_bucket"] == "TRIGGERED_REJECTION"


def test_the_reader_converts_the_clock_to_exchange_time_and_respects_the_probe_budget():
    calls = []

    class Client:
        def historical(self, token, frm, to, interval):
            calls.append((frm, to))
            return []

    class Tokens:
        def token(self, sym):
            return 7
    utc_now = NOW.astimezone(timezone.utc)
    read = PA._armed_reader({"scanned_at": ARM.astimezone(timezone.utc).isoformat()}, now=utc_now, client=Client(), tokens=Tokens())
    for _ in range(PA.ARMED_MAX_PROBES + 3):
        read({"symbol": "N", "entry": 100.0, "stop": 95.0, "target": 112.0})
    assert len(calls) == PA.ARMED_MAX_PROBES
    assert calls[0] == ("2026-12-22 10:09:00", "2026-12-22 10:30:00")              # IST wall clock, 21-minute read



def test_logged_draws_record_conditional_propensities_that_follow_the_rank():
    pool = [(1, i, 0.0, f"S{i}", {}) for i in range(4)]
    draws = list(PA._logged_draws(pool, day="2026-12-22", bucket="BEST_AVAILABLE"))
    assert sorted(d["item"][3] for d in draws) == ["S0", "S1", "S2", "S3"]              # without replacement
    assert draws[-1]["log"]["propensity"] == 1.0 and draws[-1]["log"]["available"] == [draws[-1]["item"][3]]
    import math
    w = [math.exp(-r / PA.EXPLORATION_TEMPERATURE) for r in range(4)]
    assert draws[0]["log"]["propensity"] == round(w[draws[0]["log"]["rank"]] / sum(w), 6)
    counts = {}
    for k in range(400):                                                              # rank 0 is drawn first most often
        first = next(PA._logged_draws(pool, day=f"d{k}", bucket="B"))["item"][3]
        counts[first] = counts.get(first, 0) + 1
    assert counts["S0"] > counts.get("S3", 0) and 0.25 < counts["S0"] / 400 < 0.55


def test_armed_probes_are_spent_on_the_best_ranked_names_first(tmp_path, five_a_day):
    probed = []

    def armed(card):
        probed.append(card["symbol"])
        return None
    ds = [_decision(f"N{i}", entry_state="near_setup", last=90.0, score=10 + i) for i in range(5)]
    PA._exploration_picks(ds, day="2026-12-22", evaluate=_enter, path=tmp_path / "q.json", armed=armed)
    assert probed == ["N4", "N3", "N2", "N1", "N0"]
