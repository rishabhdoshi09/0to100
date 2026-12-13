"""P1 acceptance: every past verdict lives in QuantTerm's own memory, idempotently and with scope."""
import json

import pytest

from research import registry as REG
from research import scientific_memory as SM
from research.knowledge_ledger import ingest as ING


@pytest.fixture()
def stores(tmp_path, monkeypatch):
    monkeypatch.setattr(REG, "_DB_PATH", str(tmp_path / "experiments.db"))
    monkeypatch.setattr(SM, "_DB_PATH", str(tmp_path / "scientific_memory.db"))
    return tmp_path


def _snapshot():
    reg = sorted((r["hypothesis_id"], r["name"], r["status"], r["result"]) for r in REG.list_experiments())
    mem = sorted((b["belief_id"], b["statement"], b["status"]) for b in SM.list_beliefs())
    return reg, mem


def test_ingest_twice_gives_identical_counts_and_rows(stores):
    first = ING.ingest()
    snap1 = _snapshot()
    second = ING.ingest()
    assert first == second
    assert _snapshot() == snap1
    ledger = ING.load()
    assert first["records"] == len(ledger["records"]) == len(snap1[0])


def test_classes_map_to_existing_statuses(stores):
    ING.ingest()
    ledger = {r["key"]: r for r in ING.load()["records"]}
    rows = {r["name"]: r for r in REG.list_experiments()}
    for key, r in ledger.items():
        assert rows[key]["status"] == ING._REGISTRY_STATUS[r["class"]]
    beliefs = {b["signal"]: b for b in SM.list_beliefs()}
    assert beliefs["selection:scanner_setups_v1"]["status"] == SM.REJECTED
    assert beliefs["event:results_response_drift_v1"]["status"] == SM.WATCH          # inconclusive, spent
    assert beliefs["artifact:cost_in_R_atr_adr"]["status"] == SM.ACTIVE               # a fact
    assert "event:bonus_split_drift" not in beliefs                                    # blocked: no belief
    assert "exposure:holdout_2025_11_learning_test" not in beliefs                     # provenance only
    assert rows["EXPOSURE-HOLDOUT-2025-11"]["status"] == "REGISTERED"


def test_negative_evidence_keeps_its_scope(stores):
    ING.ingest()
    row = next(r for r in REG.list_experiments() if r["name"] == "SETUPS-SELECTION-17")
    assert "2019-2025" in row["description"]
    result = json.loads(row["result"])
    assert result["class"] == "REJECTED" and result["metrics"]["holm_survivors"] == 0
    assert SM.is_known_dead("The scanner's 17 chart setups select stocks that outperform",
                            "selection:scanner_setups_v1")


def test_settled_ideas_are_refused_however_worded(stores):
    ING.ingest()
    assert ING.settled("event:dividend_announcement_long_2pct")["class"] == "REJECTED"
    assert ING.settled("portfolio:mom_12_1_prereg_2026_11")["class"] == "REJECTED"
    assert ING.settled("event:insider_purchases_v1")["class"] == "INCONCLUSIVE"
    assert ING.settled("lead:something_new") is None


def test_crash_part_way_then_rerun_converges_to_a_clean_ingest(stores, tmp_path, monkeypatch):
    real = SM.record_negative
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 4:
            raise RuntimeError("power cut")
        return real(*a, **k)

    monkeypatch.setattr(SM, "record_negative", flaky)
    with pytest.raises(RuntimeError):
        ING.ingest()
    monkeypatch.setattr(SM, "record_negative", real)
    ING.ingest()
    recovered = _snapshot()
    # a clean ingest into fresh stores gives the same rows
    monkeypatch.setattr(REG, "_DB_PATH", str(tmp_path / "clean_experiments.db"))
    monkeypatch.setattr(SM, "_DB_PATH", str(tmp_path / "clean_memory.db"))
    ING.ingest()
    clean = _snapshot()
    assert [r[:3] for r in recovered[0]] == [r[:3] for r in clean[0]]
    assert recovered[1] == clean[1]


def test_bad_ledgers_are_refused(tmp_path):
    good = ING.load()
    dup = dict(good, records=good["records"] + [good["records"][0]])
    p = tmp_path / "dup.json"; p.write_text(json.dumps({k: v for k, v in dup.items() if k != "_sha256"}))
    with pytest.raises(ValueError, match="duplicate signature"):
        ING.load(p)
    bad = dict(good, records=[dict(good["records"][0], **{"class": "MAYBE"})])
    q = tmp_path / "bad.json"; q.write_text(json.dumps({k: v for k, v in bad.items() if k != "_sha256"}))
    with pytest.raises(ValueError, match="unknown class"):
        ING.load(q)


def test_historical_verdict_writer_refuses_unknown_status_and_unregistered(stores):
    assert REG.record_historical_verdict("nope", {}, "REJECTED") == {"error": "not_registered"}
    hid = REG.register_hypothesis("X", {"rule": "r"}, {"stage": "HISTORICAL_INGEST"})
    assert REG.record_historical_verdict(hid, {}, "MAYBE") == {"error": "bad_status"}
    assert REG.record_historical_verdict(hid, {"a": 1}, "REJECTED")["changed"] is True
    assert REG.record_historical_verdict(hid, {"a": 1}, "REJECTED")["changed"] is False
