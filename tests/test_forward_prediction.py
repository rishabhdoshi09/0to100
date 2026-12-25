"""18 Dec 2026: every frozen forward decision records the probabilities the desk showed, separately, immutably."""
import json

from product import forward_evidence as FE

CARD = {"symbol": "INFY", "entry": 1500, "stop": 1450, "target": 1600, "holding_limit_sessions": 10,
        "win_probability": {"p_win": 0.41, "low_80": 0.33, "high_80": 0.49, "effective_n": 37.5, "label": "MEASURED",
                            "sources": [{"source": "LIVE_SIGNALS", "n": 37.5}]},
        "trade_quality": {"win_probability": 0.38, "win_probability_source": "MEASURED_SHADOW_ONLY",
                          "win_probability_lower_95": 0.29, "shrunk_expectancy_R": -0.04, "lower_95_R": -0.21,
                          "effective_n": 22.0, "thesis_hash": "abc123"},
        "edge_r": 0.03, "edge_lower_r": -0.12}


def test_three_probabilities_are_kept_apart_with_their_metadata():
    s = FE.prediction_snapshot({"card": CARD}, now="2026-12-18T04:00:00+00:00")
    assert s["card"]["p"] == 0.41 and s["card"]["low_80"] == 0.33 and s["card"]["label"] == "MEASURED"
    assert s["thesis"]["p"] == 0.38 and s["thesis"]["source"] == "MEASURED_SHADOW_ONLY" and s["thesis"]["lower_95"] == 0.29
    assert s["calibrated_model"] == {"available": False, "p": None}          # shadow-only is not a calibrated model
    assert s["recorded_at"] == "2026-12-18T04:00:00+00:00" and s["thesis"]["horizon"] == 10
    assert "beta(2,2)" in s["card"]["model_version"] and s["thesis"]["model_version"].endswith("abc123")
    assert s["outcome_definition"].startswith("P(trade R > 0)") and len(s["sha256"]) == 64


def test_metadata_alone_never_makes_a_probability_available():
    s = FE.prediction_snapshot({"card": {"win_probability": {"p_win": None, "label": "UNMEASURED", "effective_n": 0},
                                         "trade_quality": {"win_probability_source": "INSUFFICIENT_EVIDENCE"}}})
    assert s["card"]["available"] is False and s["thesis"]["available"] is False and s["available"] is False


def test_a_calibrated_model_probability_only_from_a_forward_proven_model():
    tq = {**CARD["trade_quality"], "win_probability_source": "ACTIVE_FORWARD_PROVEN_MODEL"}
    s = FE.prediction_snapshot({"card": {**CARD, "trade_quality": tq}})
    assert s["calibrated_model"] == {"available": True, "p": 0.38}


def test_the_recorded_thesis_probability_is_exactly_what_home_renders():
    from product.operator_language import explain_opportunity
    shown = explain_opportunity({"symbol": "INFY", **CARD})["win_probability_pct"]
    rec = FE.prediction_snapshot({"card": CARD})
    assert shown == round(rec["thesis"]["p"] * 100.0, 1) == 38.0


def test_frozen_predictions_never_change_and_identity_is_unchanged(tmp_path):
    path = tmp_path / "fe.jsonl"
    row = {"symbol": "INFY", "decision": "WATCH", "reason_code": "LOW_QUALITY_SETUP", "entry": 1500, "stop": 1450,
           "target": 1600, "prediction": FE.prediction_snapshot({"card": CARD})}
    rec = FE.freeze_observation(row, cycle_id="c1", as_of="2026-12-18", group="REJECTED", path=path)
    did = FE.decision_id(as_of="2026-12-18", symbol="INFY", group="REJECTED", reason_code="LOW_QUALITY_SETUP", cycle_id="c1")
    assert rec["decision_id"] == did
    changed = {**row, "prediction": FE.prediction_snapshot({"card": {**CARD, "win_probability": {"p_win": 0.9}}})}
    again = FE.freeze_observation(changed, cycle_id="c1", as_of="2026-12-18", group="REJECTED", path=path)
    assert again["prediction"]["card"]["p"] == 0.41                          # re-freezing never rewrites it
    FE.attach_settlements([{"decision_id": did, "forward_return_pct": 1.2}], path=path)      # settlement
    saved = json.loads(path.read_text().splitlines()[0])
    assert saved["later_outcome"]["forward_return_pct"] == 1.2
    assert saved["prediction"] == rec["prediction"] and saved["prediction"]["sha256"] == rec["prediction"]["sha256"]


def test_a_paper_decision_carries_its_shown_prediction_outside_its_identity():
    from product.paper_autopilot import AutopilotDecision, _decision_fingerprint_evidence
    d = AutopilotDecision(symbol="INFY", decision="WATCH", reason_code="LOW_QUALITY_SETUP", card=dict(CARD))
    assert d.as_dict()["prediction"]["thesis"]["p"] == 0.38
    assert "prediction" not in json.dumps(_decision_fingerprint_evidence(d, as_of="2026-12-18", snapshot_id="s", regime="RISK_ON"))


def test_invalid_probabilities_are_never_recorded_as_probabilities():
    """25 Dec independent simulation: -0.5, 1.1, 70 and True were recorded as calibrated probabilities."""
    from product.forward_evidence import prediction_snapshot
    for bad in (-0.5, 1.1, 70, True, float("inf")):
        a = prediction_snapshot({"trade_quality": {"win_probability": bad,
                                                   "win_probability_source": "ACTIVE_FORWARD_PROVEN_MODEL"}})
        assert a["calibrated_model"] == {"available": False, "p": None} and a["thesis"]["available"] is False
        assert "thesis" in a.get("rejected_invalid_probability", {})
    for ok in (0, 0.2, 1):
        a = prediction_snapshot({"trade_quality": {"win_probability": ok,
                                                   "win_probability_source": "ACTIVE_FORWARD_PROVEN_MODEL"}})
        assert a["calibrated_model"]["p"] == ok


def test_misordered_probability_intervals_are_rejected_not_attached():
    """Simulation package rec. 3: interval ordering is checked before anything is recorded."""
    from product.forward_evidence import prediction_snapshot
    bad = prediction_snapshot({"win_probability": {"p_win": 0.5, "low_80": 0.7, "high_80": 0.6},
                               "trade_quality": {"win_probability": 0.4, "win_probability_lower_95": 0.6}})
    assert bad["card"]["low_80"] is None and bad["card"]["high_80"] is None and bad["card"]["p"] == 0.5
    assert bad["thesis"]["lower_95"] is None and set(bad["rejected_invalid_probability"]) >= {"card_interval", "thesis_interval"}
    ok = prediction_snapshot({"win_probability": {"p_win": 0.5, "low_80": 0.4, "high_80": 0.6}})
    assert ok["card"]["low_80"] == 0.4 and "rejected_invalid_probability" not in ok
