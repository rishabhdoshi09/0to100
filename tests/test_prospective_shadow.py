"""Shadow predictions: fixed baselines, write-once, outside the collector, only pre-outcome pairs scored."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pytest

from research.prospective import shadow as sh

NOW = datetime(2026, 11, 30, 20, 0, tzinfo=timezone.utc)


def _freeze(session, n=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = [{"symbol": f"S{i:02d}", "eligible": True, "reasons": [],
             "features": {"mom_12_1": float(i), "vol_60": float(rng.random()), "dist_52wh": -float(rng.random()),
                          "ret_5": float(rng.normal())}} for i in range(n)]
    rows.append({"symbol": "ILLQ", "eligible": False, "reasons": ["ILLIQUID"], "features": {"mom_12_1": 99.0}})
    return {"session": session, "rows": rows}


def _root(tmp_path, sessions):
    c = tmp_path / "collector"
    (c / "freezes").mkdir(parents=True)
    for s in sessions:
        (c / "freezes" / f"{s}.json").write_text(json.dumps(_freeze(s)))
    return c


def _outcome(c, session, h, window, excess_by_symbol):
    raw = (c / "freezes" / f"{session}.json").read_bytes()
    d = c / "outcomes" / session
    d.mkdir(parents=True, exist_ok=True)
    rows = [{"symbol": s, "status": "OK", "excess": e} for s, e in excess_by_symbol.items()]
    (d / f"h{h:02d}.json").write_text(json.dumps({"freeze_sha256": hashlib.sha256(raw).hexdigest(),
                                                  "window": window, "rows": rows}))


def test_predictions_are_fixed_rank_maps_with_identity():
    p = sh.predict(_freeze("2026-11-30"), "abc", outcomes_present=[], now=NOW)
    m1 = {r["symbol"]: r for r in p["models"]["B1_mom_12_1"]["rows"]}
    assert m1["S39"]["rank"] == 1.0 and m1["S00"]["rank"] == 0.0 and "ILLQ" not in m1
    assert m1["S39"]["p_beat"] == pytest.approx(0.6) and m1["S00"]["p_beat"] == pytest.approx(0.4)
    assert {r["p_beat"] for r in p["models"]["B0_no_skill"]["rows"]} == {0.5}
    assert p["spec_sha256"] == sh.spec_sha256() and p["freeze_sha256"] == "abc"


def test_run_is_write_once_outside_the_collector_and_refuses_pre_spec_freezes(tmp_path):
    c = _root(tmp_path, ["2026-11-27", "2026-11-30"])
    rep = sh.run(c, tmp_path / "ledger", now=NOW)
    assert rep["written"] == ["2026-11-30"] and rep["before_spec"] == ["2026-11-27"]
    again = sh.run(c, tmp_path / "ledger", now=NOW)
    assert again["already"] == ["2026-11-30"] and again["written"] == []
    with pytest.raises(ValueError):
        sh.run(c, c / "shadow", now=NOW)                   # never inside the collector root
    assert not (c / "shadow").exists() or not any((c / "shadow").rglob("*.json"))


def test_only_predictions_made_before_their_outcome_are_scored(tmp_path):
    c = _root(tmp_path, ["2026-11-30", "2026-12-01"])
    _outcome(c, "2026-11-30", 1, ["2026-12-01"], {f"S{i:02d}": i / 100 for i in range(40)})   # exists BEFORE prediction
    sh.run(c, tmp_path / "ledger", now=NOW)
    _outcome(c, "2026-12-01", 1, ["2026-12-02"], {f"S{i:02d}": i / 100 for i in range(40)})   # after prediction
    ev = sh.evaluate(c, tmp_path / "ledger")["horizons"]["1"]
    assert ev["skipped"]["outcome_before_prediction"] == 1
    assert [f["session"] for f in ev["formations"]] == ["2026-12-01"]
    b1 = ev["formations"][0]["B1_mom_12_1"]
    assert b1["rank_ic"] == pytest.approx(1.0) and b1["quintile_spread"] > 0 and b1["brier_skill"] > 0


def test_ledger_refuses_a_changed_spec(tmp_path, monkeypatch):
    c = _root(tmp_path, ["2026-11-30"])
    sh.run(c, tmp_path / "ledger", now=NOW)
    monkeypatch.setitem(sh.SHADOW_SPEC, "probability_map", "something fitted later")
    with pytest.raises(ValueError):
        sh.run(c, tmp_path / "ledger", now=NOW)
