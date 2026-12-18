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


# ---- inter-process safety (18 Dec 2026, before deploy) ----------------------------------------------------
import os
import subprocess
import sys
import time

_CHILD = r"""
import os, sys, time, json
from product.evolution import shadow_decisions as SD
def snap(s): return {"symbol": s, "market_snapshot_id": f"snap-{s}", "as_of": "2026-12-02", "domain": "EQUITY",
                     "context": {"regime": "RISK_ON"}, "card": {}}
def verdict(s): return {"symbol": s, "policy_id": "CH-C", "market_snapshot_id": f"snap-{s}", "domain": "EQUITY",
                        "decision": "WATCH", "reason_code": "TEST", "adjusted_score": 1.0}
mode, ready, hold = sys.argv[1], sys.argv[2], float(sys.argv[3])
with SD.ledger_batch():
    for s in ("C1", "C2", "C3"):
        SD.freeze_shadow_decision(snap(s), verdict(s))
    open(ready, "w").write("in batch")
    time.sleep(hold)
    if mode == "crash":
        os._exit(9)                      # dies holding the lock, before the batch writes
"""


def _spawn(tmp_path, mode, hold):
    ready = tmp_path / f"ready-{mode}"
    env = {**os.environ, "PYTHONPATH": os.getcwd()}
    proc = subprocess.Popen([sys.executable, "-c", _CHILD, mode, str(ready), str(hold)], env=env)
    for _ in range(400):
        if ready.exists():
            return proc
        time.sleep(0.025)
    proc.wait(10)
    raise AssertionError("child never entered its batch")


def test_a_concurrent_writer_waits_and_nothing_is_lost(paths, tmp_path):
    with SD.ledger_batch():                                  # an existing ledger
        SD.freeze_shadow_decision(_snap("P0"), _verdict("P0"))
    child = _spawn(tmp_path, "ok", 1.0)
    t0 = time.monotonic()
    SD.freeze_shadow_decision(_snap("P1"), _verdict("P1"))  # another writer while the child holds its batch
    waited = time.monotonic() - t0
    assert child.wait(10) == 0
    ids = [json.loads(line)["symbol"] for line in paths.read_text().splitlines()]
    assert sorted(ids) == ["C1", "C2", "C3", "P0", "P1"]   # the old code lost P1 or the C rows
    assert waited > 0.3                                       # it really waited for the batch


def test_a_writer_killed_mid_batch_leaves_the_ledger_intact_and_the_lock_free(paths, tmp_path):
    with SD.ledger_batch():
        SD.freeze_shadow_decision(_snap("P0"), _verdict("P0"))
    before = paths.read_bytes()
    child = _spawn(tmp_path, "crash", 0.2)
    assert child.wait(10) == 9
    assert paths.read_bytes() == before                      # nothing partial was written
    t0 = time.monotonic()
    with SD.ledger_batch():                                  # the lock is free at once, and a rerun re-adds rows
        for s in ("C1", "C2", "C3"):
            SD.freeze_shadow_decision(_snap(s), {**_verdict(s), "policy_id": "CH-C"})
    assert time.monotonic() - t0 < 5
    assert len(paths.read_text().splitlines()) == 4


def test_every_writer_refuses_a_damaged_ledger(paths):
    paths.write_text(json.dumps({"shadow_id": "x1"}) + "\n" + "{not json\n")
    before = paths.read_bytes()
    with pytest.raises(ValueError):
        SD.freeze_shadow_decision(_snap("ABC"), _verdict("ABC"))
    with pytest.raises(ValueError):
        SD.save_graded_decision({"shadow_id": "x1", "outcome": 0.01})
    assert paths.read_bytes() == before


def test_a_busy_lock_times_out_without_writing(paths, tmp_path, monkeypatch):
    with SD.ledger_batch():
        SD.freeze_shadow_decision(_snap("P0"), _verdict("P0"))
    before = paths.read_bytes()
    child = _spawn(tmp_path, "ok", 1.5)
    monkeypatch.setattr(SD, "LOCK_TIMEOUT_SECONDS", 0.2)
    with pytest.raises(TimeoutError):
        SD.save_graded_decision({"shadow_id": "zz", "outcome": 0.01})
    assert paths.read_bytes() == before
    assert child.wait(10) == 0


def test_grading_inside_a_batch_is_kept_by_the_batch_write(paths):
    with SD.ledger_batch():
        row = SD.freeze_shadow_decision(_snap("ABC"), _verdict("ABC"))
        SD.save_graded_decision({**row, "outcome": 0.02, "classification": "WIN"})
    saved = [json.loads(line) for line in paths.read_text().splitlines()]
    assert len(saved) == 1 and saved[0]["outcome"] == 0.02
