"""Forward evidence ledger: incremental, locked, crash-safe persistence (22 Dec 2026).

A paper cycle of 90 rejections used to read the whole ledger 270 times and rewrite it 90 times. Freezes are now one
durable append per cycle; settlement rewrites once per batch; both hold one writer lock.
"""
from __future__ import annotations

import json
import threading

import pytest

from product import forward_evidence as FE


def _row(i, day="2026-12-21"):
    return {"symbol": f"SYM{i:03d}", "decision": "WATCH", "reason_code": "LOW_QUALITY_SETUP", "tier": "watch",
            "entry": 100.0 + i, "stop": 95.0 + i, "target": 112.0 + i, "evidence_fingerprint": f"fp{i}"}


@pytest.fixture()
def ledger(tmp_path, monkeypatch):
    path = tmp_path / "product" / "forward_evidence.jsonl"
    monkeypatch.setenv("QT_FORWARD_LEDGER", str(path))
    FE._INDEX.clear()
    return path


def _lines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def test_a_cycle_is_one_append_and_identical_to_the_old_rows(ledger, monkeypatch):
    rewrites = []
    real = FE._write_jsonl
    monkeypatch.setattr(FE, "_write_jsonl", lambda *a, **k: (rewrites.append(1), real(*a, **k))[1])
    out = FE.freeze_cycle({"as_of": "2026-12-21", "rules_hash": "rh", "cycle_id": "c1",
                           "rejections": [_row(i) for i in range(90)], "taken": [_row(500)]})
    assert out == {"cycle_id": "c1", "written": 91, "skipped_duplicates": 0}
    assert rewrites == []                                               # freezes never rewrite the ledger
    rows = _lines(ledger)
    assert [r["group"] for r in rows[:1]] == ["TAKEN"] and len(rows) == 91
    assert rows[1]["decision_id"] == "2026-12-21|SYM000|REJECTED|LOW_QUALITY_SETUP|c1"
    assert rows[0]["entered"] is True and rows[1]["entered"] is False and rows[1]["pit_proof"]["decision_frozen"] is True
    again = FE.freeze_cycle({"as_of": "2026-12-21", "rules_hash": "rh", "cycle_id": "c1", "rejections": [_row(i) for i in range(90)]})
    assert again["written"] == 0 and again["skipped_duplicates"] == 90 and len(_lines(ledger)) == 91


def test_freeze_observation_returns_the_committed_row_for_a_duplicate(ledger):
    first = FE.freeze_observation(_row(1), cycle_id="c", as_of="2026-12-21", group="REJECTED")
    FE._INDEX.clear()                                                   # another process: the index is rebuilt from disk
    second = FE.freeze_observation(dict(_row(1), entry=999.0), cycle_id="c", as_of="2026-12-21", group="REJECTED")
    assert second == first and second["entry"] == 101.0 and len(_lines(ledger)) == 1


def test_another_writer_is_seen_through_the_file_identity(ledger):
    FE.freeze_observation(_row(1), cycle_id="c", as_of="2026-12-21", group="REJECTED")
    other = dict(_lines(ledger)[0], decision_id="external|1")
    with ledger.open("a") as fh:                                        # e.g. the autonomy process appending
        fh.write(json.dumps(other) + "\n")
    assert FE.freeze_observation({"symbol": "X", "decision_id": "external|1"}, cycle_id="c", as_of="2026-12-21")["decision_id"] == "external|1"
    assert len(_lines(ledger)) == 2


def test_a_torn_tail_is_quarantined_not_glued_to_the_next_row(ledger):
    FE.freeze_observation(_row(1), cycle_id="c", as_of="2026-12-21", group="REJECTED")
    with ledger.open("ab") as fh:
        fh.write(b'{"decision_id": "half')                              # power cut mid-append
    FE.freeze_observation(_row(2), cycle_id="c", as_of="2026-12-21", group="REJECTED")
    rows = _lines(ledger)
    assert [r["symbol"] for r in rows] == ["SYM001", "SYM002"]
    assert list(ledger.parent.glob("forward_evidence.jsonl.torn-*"))


def test_settlement_and_freezes_never_lose_each_others_rows(ledger, monkeypatch):
    FE.freeze_cycle({"as_of": "2026-12-01", "cycle_id": "old", "rejections": [_row(i, "2026-12-01") for i in range(50)]})
    ids = [r["decision_id"] for r in _lines(ledger)]
    started, release = threading.Event(), threading.Event()
    real = FE._write_jsonl

    def slow_rewrite(path, rows):                                       # the settler pauses between read and rewrite
        started.set()
        release.wait(5)
        return real(path, rows)
    monkeypatch.setattr(FE, "_write_jsonl", slow_rewrite)
    t = threading.Thread(target=FE.attach_settlements, args=([{"decision_id": d, "counterfactual_R": 0.1} for d in ids],))
    t.start()
    assert started.wait(5)
    writer = threading.Thread(target=FE.freeze_cycle, args=({"as_of": "2026-12-21", "cycle_id": "new", "rejections": [_row(900)]},))
    writer.start()
    writer.join(0.3)
    assert writer.is_alive()                                            # the append waits for the settler's lock
    release.set()
    t.join(5)
    writer.join(5)
    rows = _lines(ledger)
    assert len(rows) == 51 and rows[-1]["symbol"] == "SYM900"
    assert all(r["later_outcome"]["counterfactual_R"] == 0.1 for r in rows[:50]) and rows[-1]["later_outcome"] is None


def test_settlement_still_never_touches_decision_fields(ledger):
    FE.freeze_cycle({"as_of": "2026-12-01", "cycle_id": "c", "rejections": [_row(1)]})
    before = _lines(ledger)[0]
    out = FE.attach_settlements([{"decision_id": before["decision_id"], "gross_R": 1.5, "eval_spec": "sim:h10:be2:gap"}])
    after = _lines(ledger)[0]
    assert out[before["decision_id"]]["gross_R"] == 1.5 == after["gross_R"]
    assert {k: v for k, v in after.items() if k not in ("later_outcome", "gross_R")} == {
        k: v for k, v in before.items() if k not in ("later_outcome", "gross_R")}
    FE.freeze_observation(_row(2), cycle_id="c", as_of="2026-12-01", group="REJECTED")   # index rebuilt after the rewrite
    assert [r["symbol"] for r in _lines(ledger)] == ["SYM001", "SYM002"]


def test_io_per_cycle_is_bounded(ledger, monkeypatch):
    FE.freeze_cycle({"as_of": "2026-12-01", "cycle_id": "seed", "rejections": [_row(i, "2026-12-01") for i in range(300)]})
    reads = []
    real = FE._read_jsonl
    monkeypatch.setattr(FE, "_read_jsonl", lambda p: (reads.append(p), real(p))[1])
    FE.freeze_cycle({"as_of": "2026-12-21", "cycle_id": "c", "rejections": [_row(i) for i in range(90)]})
    assert reads == []                                                  # no full parse: the in-process index is current
