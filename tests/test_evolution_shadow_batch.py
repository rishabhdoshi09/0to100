"""18 Dec 2026: one ledger read and one write per Challenger bundle (was: a full rewrite per decision)."""
import json

import pytest

from product.evolution import shadow_decisions as SD


def _snap(sym):
    return {"symbol": sym, "market_snapshot_id": f"snap-{sym}", "as_of": "2026-12-02", "domain": "EQUITY",
            "context": {"regime": "RISK_ON"}, "card": {}}


def _verdict(sym, pid="CH-1"):
    return {"symbol": sym, "policy_id": pid, "market_snapshot_id": f"snap-{sym}", "domain": "EQUITY",
            "decision": "WATCH", "reason_code": "TEST", "adjusted_score": 1.0}


@pytest.fixture()
def paths(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_RUNTIME_ROOT", str(tmp_path / "rt"))
    (tmp_path / "rt" / "logs" / "product").mkdir(parents=True)
    return tmp_path / "rt" / "logs" / "product" / "evolution_shadow_decisions.jsonl"


def test_a_batch_writes_once_and_matches_the_per_decision_path(paths, monkeypatch, tmp_path):
    writes = []
    real = SD._write_ledger
    monkeypatch.setattr(SD, "_write_ledger", lambda p, rows: (writes.append(len(rows)), real(p, rows)))
    syms = [f"S{i}" for i in range(6)]
    with SD.ledger_batch():
        batched = [SD.freeze_shadow_decision(_snap(s), _verdict(s)) for s in syms]
    assert writes == [6]
    on_disk = [json.loads(line) for line in paths.read_text().splitlines()]
    assert [r["shadow_id"] for r in on_disk] == [r["shadow_id"] for r in batched]
    # the old path on a fresh runtime gives the same ids, with one write per decision
    monkeypatch.setenv("QT_RUNTIME_ROOT", str(tmp_path / "rt2"))
    (tmp_path / "rt2" / "logs" / "product").mkdir(parents=True)
    writes.clear()
    single = [SD.freeze_shadow_decision(_snap(s), _verdict(s)) for s in syms]
    assert writes == [1, 2, 3, 4, 5, 6]
    assert [r["shadow_id"] for r in single] == [r["shadow_id"] for r in batched]


def test_a_rerun_in_a_batch_adds_no_duplicates_and_writes_nothing(paths, monkeypatch):
    with SD.ledger_batch():
        first = SD.freeze_shadow_decision(_snap("ABC"), _verdict("ABC"))
    writes = []
    monkeypatch.setattr(SD, "_write_ledger", lambda p, rows: writes.append(rows))
    with SD.ledger_batch():
        again = SD.freeze_shadow_decision(_snap("ABC"), _verdict("ABC"))
    assert again["shadow_id"] == first["shadow_id"] and writes == []
    assert len(paths.read_text().splitlines()) == 1


def test_a_damaged_ledger_is_refused_never_erased(paths):
    paths.write_text(json.dumps({"shadow_id": "x1"}) + "\n" + "{not json\n")
    before = paths.read_bytes()
    with pytest.raises(ValueError):
        with SD.ledger_batch():
            SD.freeze_shadow_decision(_snap("ABC"), _verdict("ABC"))
    assert paths.read_bytes() == before


def test_rows_added_in_a_failed_batch_are_not_written(paths):
    with pytest.raises(RuntimeError):
        with SD.ledger_batch():
            SD.freeze_shadow_decision(_snap("ABC"), _verdict("ABC"))
            raise RuntimeError("killed mid-bundle")
    assert not paths.exists() or paths.read_text() == ""
    with SD.ledger_batch():                       # a later run re-adds the decision idempotently
        SD.freeze_shadow_decision(_snap("ABC"), _verdict("ABC"))
    assert len(paths.read_text().splitlines()) == 1


def test_nested_batches_join_the_outer_one(paths, monkeypatch):
    writes = []
    real = SD._write_ledger
    monkeypatch.setattr(SD, "_write_ledger", lambda p, rows: (writes.append(len(rows)), real(p, rows)))
    with SD.ledger_batch():
        SD.freeze_shadow_decision(_snap("A"), _verdict("A"))
        with SD.ledger_batch():
            SD.freeze_shadow_decision(_snap("B"), _verdict("B"))
    assert writes == [2]
