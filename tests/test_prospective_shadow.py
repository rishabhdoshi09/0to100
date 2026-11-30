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


# ---------------------------------------------------------------- review QT-C5 (cycle 5)
def test_outcome_published_during_prediction_blocks_scoring(tmp_path, monkeypatch):
    """QT-C5-04: admissibility is a clock cutoff (before the first window open), not file existence."""
    session = "2026-11-30"
    c = _root(tmp_path, [session])
    ledger = tmp_path / "ledger"
    predict = sh.predict

    def publish_before_commit(*args, **kwargs):
        _outcome(c, session, 1, ["2026-12-01"], {f"S{i:02d}": i / 100 for i in range(40)})
        return predict(*args, **kwargs)

    monkeypatch.setattr(sh, "predict", publish_before_commit)
    sh.run(c, ledger, now=datetime(2026, 12, 1, 12, tzinfo=timezone.utc))      # after 1 Dec 09:15 IST
    ev = sh.evaluate(c, ledger)["horizons"]["1"]
    assert ev["formations"] == [] and ev["skipped"]["committed_after_window_open"] == 1


def test_prediction_before_the_window_open_is_admissible(tmp_path):
    session = "2026-11-30"
    c = _root(tmp_path, [session])
    sh.run(c, tmp_path / "ledger", now=datetime(2026, 11, 30, 15, tzinfo=timezone.utc))   # 20:30 IST
    _outcome(c, session, 1, ["2026-12-01"], {f"S{i:02d}": i / 100 for i in range(40)})
    assert [f["session"] for f in sh.evaluate(c, tmp_path / "ledger")["horizons"]["1"]["formations"]] == [session]


def test_evaluation_refuses_a_changed_spec(tmp_path, monkeypatch):
    """QT-C5-09."""
    session = "2026-11-30"
    c = _root(tmp_path, [session])
    sh.run(c, tmp_path / "ledger", now=NOW)
    _outcome(c, session, 1, ["2026-12-01"], {f"S{i:02d}": i / 100 for i in range(40)})
    monkeypatch.setitem(sh.SHADOW_SPEC, "probability_map", "changed rule")
    with pytest.raises(ValueError, match="spec"):
        sh.evaluate(c, tmp_path / "ledger")


def test_shadow_refuses_predictions_symlink_into_collector(tmp_path):
    """QT-C5-13."""
    session = "2026-11-30"
    c = _root(tmp_path, [session])
    (c / "missed").mkdir()
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    (ledger / "predictions").symlink_to(c / "missed", target_is_directory=True)
    with pytest.raises((ValueError, OSError)):
        sh.run(c, ledger, now=NOW)
    assert not (c / "missed" / f"{session}.json").exists()


def test_denominator_is_kept_and_no_learning_claim_before_the_minimum(tmp_path):
    session = "2026-11-30"
    c = _root(tmp_path, [session])
    sh.run(c, tmp_path / "ledger", now=datetime(2026, 11, 30, 15, tzinfo=timezone.utc))
    ex = {f"S{i:02d}": i / 100 for i in range(30)}                     # 10 of 40 eligible names lack an outcome
    _outcome(c, session, 5, ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07"], ex)
    ev = sh.evaluate(c, tmp_path / "ledger")
    f = ev["horizons"]["5"]["formations"][0]
    assert (f["eligible"], f["with_excess"]) == (40, 30)
    assert ev["horizons"]["5"]["learning_claim_allowed"] is False and "36" in ev["horizons"]["5"]["learning_claim_rule"]
    assert ev["horizons"]["1"]["learning_claim_allowed"] is False
    assert "no selection" in ev["promotion"]


# ---------------------------------------------------------------- review 9 (QT-01/02)
def test_publication_crossing_open_is_inadmissible(tmp_path, monkeypatch):
    """QT-01: a run that starts before the open but publishes after it is not scored."""
    session = "2026-11-30"
    c = _root(tmp_path, [session])
    ledger = tmp_path / "ledger"

    class Clock(datetime):
        current = datetime(2026, 12, 1, 3, 44, tzinfo=timezone.utc)          # 09:14 IST

        @classmethod
        def now(cls, tz=None):
            return cls.current

    link = sh.os.link

    def late_link(*args, **kwargs):
        Clock.current = datetime(2026, 12, 1, 3, 46, tzinfo=timezone.utc)    # 09:16 IST
        return link(*args, **kwargs)

    monkeypatch.setattr(sh, "datetime", Clock)
    monkeypatch.setattr(sh.os, "link", late_link)
    sh.run(c, ledger)
    _outcome(c, session, 1, ["2026-12-01"], {f"S{i:02d}": i / 100 for i in range(40)})
    ev = sh.evaluate(c, ledger)["horizons"]["1"]
    assert ev["formations"] == [] and ev["skipped"]["committed_after_window_open"] == 1


def test_prediction_without_a_bound_receipt_is_not_scored(tmp_path):
    session = "2026-11-30"
    c = _root(tmp_path, [session])
    ledger = tmp_path / "ledger"
    sh.run(c, ledger, now=datetime(2026, 11, 30, 15, tzinfo=timezone.utc))
    _outcome(c, session, 1, ["2026-12-01"], {f"S{i:02d}": i / 100 for i in range(40)})
    receipt = ledger / "receipts" / f"{session}.json"
    body = json.loads(receipt.read_text())
    receipt.unlink()
    ev = sh.evaluate(c, ledger)["horizons"]["1"]
    assert ev["formations"] == [] and ev["skipped"]["publication_unverified"] == 1
    receipt.write_text(json.dumps(body | {"prediction_sha256": "0" * 64}))   # bound to other bytes
    ev = sh.evaluate(c, ledger)["horizons"]["1"]
    assert ev["formations"] == [] and ev["skipped"]["publication_unverified"] == 1


def _no_entry_outcome(c, session):
    _outcome(c, session, 5, ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07"],
             {f"S{i:02d}": None for i in range(40)})
    path = c / "outcomes" / session / "h05.json"
    outcome = json.loads(path.read_text())
    for row in outcome["rows"]:
        row["status"] = "NO_ENTRY"
    outcome["counts"] = {"NO_ENTRY": 40}
    path.write_text(json.dumps(outcome))


def test_unscorable_formation_does_not_unlock_claim(tmp_path, monkeypatch):
    """QT-02: formations with no scored names keep coverage counts but never count toward a claim."""
    session = "2026-11-30"
    c = _root(tmp_path, [session])
    ledger = tmp_path / "ledger"
    monkeypatch.setitem(sh.MIN_FORMATIONS_FOR_CLAIM, 5, 1)
    sh.run(c, ledger, now=NOW)
    _no_entry_outcome(c, session)
    result = sh.evaluate(c, ledger)["horizons"]["5"]
    assert result["summary"] == {}
    assert result["learning_claim_allowed"] is False
    assert result["scoreable_formations"] == 0 and result["claim_status"] == "INSUFFICIENT"
    f = result["formations"][0]
    assert f["scoreable"] is False and f["outcome_status_counts"] == {"NO_ENTRY": 40} and f["eligible"] == 40


def test_baselines_alone_never_grant_a_learning_claim(tmp_path, monkeypatch):
    session = "2026-11-30"
    c = _root(tmp_path, [session])
    ledger = tmp_path / "ledger"
    monkeypatch.setitem(sh.MIN_FORMATIONS_FOR_CLAIM, 5, 1)
    sh.run(c, ledger, now=NOW)
    _outcome(c, session, 5, ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07"],
             {f"S{i:02d}": i / 100 for i in range(40)})
    result = sh.evaluate(c, ledger)["horizons"]["5"]
    assert result["scoreable_formations"] == 1 and result["sample_sufficient"] is True
    assert result["learning_claim_allowed"] is False and result["claim_status"] == "NO_LEARNER_REGISTERED"
