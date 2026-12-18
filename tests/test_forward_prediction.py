"""18 Dec 2026: every frozen forward decision records what the desk showed (probability, expectancy, edge)."""
import json

from product import forward_evidence as FE

CARD = {"symbol": "INFY", "entry": 1500, "stop": 1450, "target": 1600,
        "win_probability": {"p_win": 0.41, "low_80": 0.33, "high_80": 0.49, "effective_n": 37.5, "label": "MEASURED"},
        "quality": {"win_probability": 0.38, "win_probability_source": "MEASURED_SHADOW_ONLY", "shrunk_expectancy_R": -0.04,
                    "lower_95_R": -0.21, "effective_n": 22.0},
        "edge_r": 0.03, "edge_lower_r": -0.12}


def test_the_snapshot_keeps_the_shown_numbers_and_marks_their_origin():
    s = FE.prediction_snapshot({"card": CARD, "symbol": "INFY"})
    assert s["card_p_win"] == 0.41 and s["card_low_80"] == 0.33 and s["card_label"] == "MEASURED"
    assert s["thesis_win_probability_source"] == "MEASURED_SHADOW_ONLY" and s["thesis_lower_95_R"] == -0.21
    assert s["edge_r"] == 0.03 and s["available"] is True and s["recorded_at_decision"] is True
    empty = FE.prediction_snapshot({"symbol": "X"})
    assert empty["available"] is False                          # honest when nothing was shown


def test_freeze_observation_records_the_prediction_without_changing_identity(tmp_path):
    path = tmp_path / "fe.jsonl"
    row = {"symbol": "INFY", "decision": "WATCH", "reason_code": "LOW_QUALITY_SETUP", "entry": 1500, "stop": 1450,
           "target": 1600, "prediction": FE.prediction_snapshot({"card": CARD})}
    rec = FE.freeze_observation(row, cycle_id="c1", as_of="2026-12-18", group="REJECTED", path=path)
    assert rec["prediction"]["card_p_win"] == 0.41
    plain = FE.freeze_observation({k: v for k, v in row.items() if k != "prediction"} | {"symbol": "TCS"},
                                  cycle_id="c1", as_of="2026-12-18", group="REJECTED", path=path)
    assert plain["prediction"]["available"] is False
    did_a = FE.decision_id(as_of="2026-12-18", symbol="INFY", group="REJECTED", reason_code="LOW_QUALITY_SETUP", cycle_id="c1")
    assert rec["decision_id"] == did_a                          # identity is unchanged by the new field
    saved = [json.loads(l) for l in path.read_text().splitlines()]
    assert [r["symbol"] for r in saved] == ["INFY", "TCS"]


def test_a_paper_decision_carries_its_shown_prediction():
    from product.paper_autopilot import AutopilotDecision, _decision_fingerprint_evidence
    d = AutopilotDecision(symbol="INFY", decision="WATCH", reason_code="LOW_QUALITY_SETUP", card=dict(CARD))
    out = d.as_dict()
    assert out["prediction"]["card_p_win"] == 0.41
    ev = _decision_fingerprint_evidence(d, as_of="2026-12-18", snapshot_id="s", regime="RISK_ON")
    assert "prediction" not in json.dumps(ev)                   # never part of the frozen decision identity
