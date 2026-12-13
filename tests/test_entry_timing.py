"""research.entry_timing: same rulebook, only the entry differs; hand-checked paths; FIXTURE refused by default."""
from __future__ import annotations

import json
import math

import pytest

from core.costs import cost_in_r, round_trip_cost_pct
from core.evaluation_spec import simulate_trade
from research import entry_timing as ET


def _path(rows):
    o, h, l, c = zip(*rows)
    return list(o), list(h), list(l), list(c)


def test_buy_stop_arm_is_exactly_the_production_simulate_trade():
    d = ET.Detection("X", "2024-01-02", entry=105.0, stop=95.0, target=125.0)
    p = _path([(100, 104, 99, 103), (103, 108, 102, 107), (107, 126, 106, 120)])
    row = ET.compare_one(d, p)
    ref = simulate_trade(105.0, 95.0, 125.0, p[1], p[2], p[3], opens=p[0])
    a = row[ET.BUY_STOP]
    assert (a["outcome"], a["fill"], a["exit"]) == (ref.outcome, ref.fill_price, ref.exit_price)
    rf = (ref.fill_price - 95.0) / ref.fill_price
    assert a["net_r"] == pytest.approx(ref.r - cost_in_r(rf))
    assert a["net_ret"] == pytest.approx(ref.exit_price / ref.fill_price - 1 - round_trip_cost_pct() / 100)


def test_next_open_fills_at_the_first_open_and_keeps_every_other_rule():
    d = ET.Detection("X", "2024-01-02", entry=105.0, stop=95.0, target=125.0)
    p = _path([(100, 104, 99, 103), (103, 108, 102, 107), (107, 126, 106, 120)])
    b = ET.compare_one(d, p)[ET.NEXT_OPEN]
    ref = simulate_trade(100.0, 95.0, 125.0, p[1], p[2], p[3], opens=p[0])
    assert b["fill"] == 100.0 and b["outcome"] == ref.outcome == "WIN" and b["exit"] == 125.0
    assert b["net_ret"] == pytest.approx(0.25 - round_trip_cost_pct() / 100)


def test_next_open_through_the_stop_is_no_fill_not_an_invented_trade():
    d = ET.Detection("X", "2024-01-02", entry=105.0, stop=95.0, target=125.0)
    p = _path([(94, 96, 90, 92), (92, 93, 88, 90)])
    row = ET.compare_one(d, p)
    assert row[ET.NEXT_OPEN]["filled"] is False and row[ET.NEXT_OPEN]["net_ret"] is None
    assert row[ET.BUY_STOP]["filled"] is False


def test_missing_or_non_finite_next_open_skips_the_detection():
    d = ET.Detection("X", "2024-01-02", 105.0, 95.0, 125.0)
    assert ET.compare_one(d, None) is None
    assert ET.compare_one(d, _path([(float("nan"), 104, 99, 103)])) is None


def test_summary_counts_and_paired_difference_on_a_hand_built_set():
    ordinal = {f"2024-01-{i:02d}": i for i in range(1, 31)}
    rows = []
    for i in range(1, 31):
        d = ET.Detection("X", f"2024-01-{i:02d}", 105.0, 95.0, 125.0)
        # bar 0 opens at 100 and reaches 105 (both fill); later bar closes at 110 (FLAT mark)
        p = _path([(100, 106, 99, 104), (104, 111, 103, 110)])
        rows.append(ET.compare_one(d, p))
    s = ET.summarise(rows, ordinal, horizon=1)
    assert s["detections"] == 30 and s["both_filled"] == 30
    assert s["fill_rate"] == {ET.BUY_STOP: 1.0, ET.NEXT_OPEN: 1.0}
    # The breakeven trigger (+2%) is reached on bar 0 for both arms; neither stop is hit: FLAT at 110.
    want = (110 / 100 - 1) - (110 / 105 - 1)
    got = s["paired_diff_net_ret_next_open_minus_buy_stop"]
    assert got["n"] == 30 and got["mean"] == pytest.approx(want, abs=1e-6)


def test_fixture_pipeline_is_labelled_and_deterministic(tmp_path):
    out1, out2 = tmp_path / "a.json", tmp_path / "b.json"
    assert ET.main(["--fixture", "--out", str(out1)]) == 0
    assert ET.main(["--fixture", "--out", str(out2)]) == 0
    r1, r2 = json.loads(out1.read_text()), json.loads(out2.read_text())
    assert r1 == r2
    assert r1["data_label"].startswith("FIXTURE")
    s = r1["summary"]
    assert s["detections"] > 100
    assert 0 < s["fill_rate"][ET.BUY_STOP] < s["fill_rate"][ET.NEXT_OPEN] <= 1.0
    assert all(math.isfinite(v) for v in s["fill_rate"].values())


def test_detections_from_events_requires_production_levels():
    ev = [{"symbol": "A", "decision": "2024-01-02", "fate": "FILLED", "entry": 10, "stop": 9, "target": 12},
          {"symbol": "B", "decision": "2024-01-02", "fate": "NO_FILL"},                       # legacy event
          {"symbol": "C", "decision": "2024-01-02", "fate": "RISK_SKIP", "entry": 10, "stop": 9, "target": 12}]
    got = ET.detections_from_events(ev)
    assert [d.symbol for d in got] == ["A"]


def test_cli_requires_an_explicit_source():
    with pytest.raises(SystemExit):
        ET.main(["--out", "/tmp/x.json"])
