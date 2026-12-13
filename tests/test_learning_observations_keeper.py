"""Settlement performance (8 Dec): a per-process keeper for the FULL-sync learning-observations store.

7 Dec host settlement took 73 min while writing 1,300 outbox events and 492 observations;
native stacks sat in sqlite3Close -> WAL checkpoint -> fcntl(F_FULLFSYNC). Each
``learning_observations`` call opens and closes its own connection, so every close was the
LAST close and paid a barriered checkpoint on top of its commit's own full flush.

These tests pin what the keeper must NOT change (durability of every commit, crash
recovery, idempotency of claims / apply / outbox, fork safety) and count what it does
change (checkpoints at close) on a disposable fixture. Never timing.
"""
from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from product import learning_observations as lo
from product import sqlite_runtime

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _no_keepers_left():
    sqlite_runtime.close_keepers()
    yield
    sqlite_runtime.close_keepers()


def _wal(db: Path) -> Path:
    return Path(str(db) + "-wal")


def _key(db: Path) -> tuple[int, str]:
    return (os.getpid(), str(db.resolve()))


def _workload(db: Path, n: int) -> list[str]:
    """One settlement-shaped sequence per unit: enqueue -> claim(payload) -> mark -> finish.

    Returns, per call, "ckpt" when the WAL was gone after the call returned (its close was
    the last close and checkpointed + deleted the WAL) or "kept" when it survived.
    """
    seen = []

    def note():
        seen.append("kept" if _wal(db).exists() else "ckpt")

    for i in range(n):
        lo.enqueue_event(db, f"ev{i}", "COUNTERFACTUAL", {"i": i}); note()
        lo.claim(db, "COUNTERFACTUAL", f"k{i}", "2026-12-07", payload={"i": i}); note()
        lo.mark_applied(db, "COUNTERFACTUAL", f"k{i}"); note()
        lo.finish_event(db, f"ev{i}", result="ok"); note()
    return seen


def _rows(db: Path) -> tuple[int, int, str]:
    with closing(sqlite3.connect(db)) as con:
        obs = con.execute("SELECT count(*) FROM observations").fetchone()[0]
        box = con.execute("SELECT count(*) FROM outbox").fetchone()[0]
        ok = con.execute("PRAGMA integrity_check").fetchone()[0]
    return obs, box, ok


# ── the keeper exists, for this store only ─────────────────────────────────────

def test_a_call_registers_one_keeper_for_the_store(tmp_path):
    db = tmp_path / "learning_policies.observations.sqlite3"
    assert lo.claim(db, "S", "k", "2026-12-07")
    assert _key(db) in sqlite_runtime._KEEPERS
    lo.claim(db, "S", "k2", "2026-12-07")
    assert sum(1 for k in sqlite_runtime._KEEPERS if k == _key(db)) == 1


def test_normal_sync_stores_get_no_keeper_from_this_change(tmp_path):
    """The keeper is opted into by FULL stores only; plain sqlite_runtime.connect never keeps."""
    db = tmp_path / "normal.db"
    con = sqlite_runtime.connect(db)
    con.execute("CREATE TABLE t (x)")
    con.commit()
    assert con.execute("PRAGMA synchronous").fetchone()[0] == 1          # NORMAL
    con.close()
    assert _key(db) not in sqlite_runtime._KEEPERS
    src = (ROOT / "product" / "sqlite_runtime.py").read_text()
    connect_body = src.split("def connect(", 1)[1].split("\ndef ", 1)[0]
    assert "keep_open" not in connect_body


# ── durability of every commit is unchanged ────────────────────────────────────

def test_every_writing_connection_is_still_full_sync(tmp_path, monkeypatch):
    db = tmp_path / "obs.sqlite3"
    levels = []
    real = lo._connect

    def spy(path):
        conn = real(path)
        levels.append(conn.execute("PRAGMA synchronous").fetchone()[0])
        if sys.platform == "darwin":
            assert conn.execute("PRAGMA fullfsync").fetchone()[0] == 1
            assert conn.execute("PRAGMA checkpoint_fullfsync").fetchone()[0] == 1
        return conn

    monkeypatch.setattr(lo, "_connect", spy)
    _workload(db, 3)
    assert levels and set(levels) == {2}                                  # FULL on every call


@pytest.mark.skipif(sys.platform != "darwin", reason="F_FULLFSYNC exists only on macOS")
def test_the_keeper_checkpoints_behind_the_barrier(tmp_path):
    db = tmp_path / "obs.sqlite3"
    lo.claim(db, "S", "k", "s")
    assert sqlite_runtime._KEEPERS[_key(db)].execute("PRAGMA checkpoint_fullfsync").fetchone()[0] == 1


def _child(code: str, db: Path, tmp_path: Path) -> subprocess.CompletedProcess:
    rt = tmp_path / "child-runtime"
    rt.mkdir(exist_ok=True)
    env = {**os.environ, "QT_RUNTIME_ROOT": str(rt)}                      # never the checkout's pointer
    prog = f"import os, sys\nsys.path.insert(0, {str(ROOT)!r})\nfrom product import learning_observations as lo\n" + code
    return subprocess.run([sys.executable, "-c", prog, str(db)], capture_output=True, text=True, env=env, timeout=120)


def test_committed_rows_survive_a_hard_process_death_before_any_close(tmp_path):
    """Kill without atexit (no keeper close, no checkpoint): the next opener recovers every commit."""
    db = tmp_path / "obs.sqlite3"
    r = _child(
        "db = sys.argv[1]\n"
        "for i in range(25):\n"
        "    lo.enqueue_event(db, f'ev{i}', 'K', {'i': i})\n"
        "    lo.claim(db, 'S', f'k{i}', '2026-12-07', payload={'i': i})\n"
        "    if i % 2 == 0:\n"
        "        lo.mark_applied(db, 'S', f'k{i}')\n"
        "os._exit(9)\n", db, tmp_path)
    assert r.returncode == 9, r.stderr[-800:]
    assert _wal(db).exists() and _wal(db).stat().st_size > 0              # nothing checkpointed it
    assert _rows(db) == (25, 25, "ok")
    assert lo.outbox_counts(db) == {lo.PENDING: 25}
    unapplied = lo.claimed_unapplied(db)
    assert sorted(u["observation_key"] for u in unapplied) == sorted(f"k{i}" for i in range(1, 25, 2))
    assert all(u["payload"] == {"i": int(u["observation_key"][1:])} for u in unapplied)


def test_sigkill_mid_workload_loses_at_most_the_call_in_flight(tmp_path):
    db = tmp_path / "obs.sqlite3"
    marker = tmp_path / "progress"
    rt = tmp_path / "child-runtime"
    rt.mkdir()
    prog = (f"import os, sys\nsys.path.insert(0, {str(ROOT)!r})\nfrom product import learning_observations as lo\n"
            "db, mark = sys.argv[1], sys.argv[2]\n"
            "i = 0\n"
            "while True:\n"
            "    lo.claim(db, 'S', f'k{i}', 's')\n"
            "    with open(mark + '.tmp', 'w') as fh:\n"       # atomic: never an empty marker
            "        fh.write(str(i))\n"
            "    os.replace(mark + '.tmp', mark)\n"
            "    i += 1\n")
    p = subprocess.Popen([sys.executable, "-c", prog, str(db), str(marker)],
                         env={**os.environ, "QT_RUNTIME_ROOT": str(rt)})
    import time
    deadline = time.time() + 60
    while time.time() < deadline:
        seen = marker.read_text().strip() if marker.exists() else ""
        if seen and int(seen) >= 30:
            break
        time.sleep(0.05)
    p.kill()
    p.wait(timeout=30)
    done = int(marker.read_text())                                        # claim(done) had returned
    obs, _box, ok = _rows(db)
    assert ok == "ok"
    assert done + 1 <= obs <= done + 2                                    # every returned claim is there
    assert not lo.claim(db, "S", f"k{done}", "s")                         # ... and still deduplicates


# ── idempotency of claims / apply / outbox is unchanged ────────────────────────

def test_claims_apply_and_outbox_stay_idempotent_with_the_keeper(tmp_path):
    db = tmp_path / "obs.sqlite3"
    assert lo.claim(db, "S", "k", "s", payload={"x": 1}) is True
    assert lo.claim(db, "S", "k", "s", payload={"x": 2}) is False
    assert lo.claim_payload(db, "S", "k") == {"x": 1}
    assert lo.claim_state(db, "S", "k") == lo.CLAIMED
    lo.mark_applied(db, "S", "k")
    lo.mark_applied(db, "S", "k")
    assert lo.claim_state(db, "S", "k") == lo.APPLIED
    assert lo.claimed_unapplied(db) == []
    assert lo.enqueue_event(db, "e", "K", {"a": 1}) is True
    assert lo.enqueue_event(db, "e", "K", {"a": 2}) is False
    assert lo.upsert_pending_event(db, "e", "K", {"a": 3}) == "REPLACED"
    assert lo.finish_event(db, "e", result="ok") == lo.DONE
    assert lo.finish_event(db, "e", result="again") == lo.DONE          # no-op on a finished event
    assert lo.upsert_pending_event(db, "e", "K", {"a": 4}) == lo.DONE
    assert lo.outbox_counts(db) == {lo.DONE: 1}
    assert lo.pending_events(db) == []


def test_a_second_process_sees_every_commit_and_dedupes_against_it(tmp_path):
    """Two processes, two keepers: a claim committed in one is a duplicate in the other."""
    db = tmp_path / "obs.sqlite3"
    for i in range(10):
        assert lo.claim(db, "S", f"k{i}", "s")
    r = _child("db = sys.argv[1]\n"
               "dups = sum(1 for i in range(10) if not lo.claim(db, 'S', f'k{i}', 's'))\n"
               "new = lo.claim(db, 'S', 'child', 's')\n"
               "os._exit(0 if (dups == 10 and new) else 5)\n", db, tmp_path)
    assert r.returncode == 0, r.stderr[-800:]
    assert lo.count(db, "S") == 11
    assert not lo.claim(db, "S", "child", "s")


# ── fork safety ────────────────────────────────────────────────────────────────

def test_a_forked_child_never_uses_its_parents_keeper_and_its_commits_survive(tmp_path):
    db = tmp_path / "obs.sqlite3"
    lo.claim(db, "S", "parent", "s")
    parent_keeper = sqlite_runtime._KEEPERS[_key(db)]
    pid = os.fork()
    if pid == 0:            # child: the parent's keeper is parked; the child writes through its own
        code = 4
        try:
            ok = len(sqlite_runtime._KEEPERS) == 0 and parent_keeper in sqlite_runtime._INHERITED
            ok = ok and lo.claim(db, "S", "child", "s")
            ok = ok and (os.getpid(), str(db.resolve())) in sqlite_runtime._KEEPERS
            ok = ok and sqlite_runtime._KEEPERS[(os.getpid(), str(db.resolve()))] is not parent_keeper
            code = 0 if ok else 3
        finally:
            os._exit(code)  # no atexit: neither keeper is closed by the child
    _pid, status = os.waitpid(pid, 0)
    assert os.WEXITSTATUS(status) == 0
    assert sqlite_runtime._KEEPERS[_key(db)] is parent_keeper
    assert parent_keeper.execute("SELECT count(*) FROM observations").fetchone()[0] == 2
    assert lo.seen(db, "S", "child") and not lo.claim(db, "S", "child", "s")
    sqlite_runtime.close_keepers()
    assert _rows(db) == (2, 0, "ok")


# ── what changes: checkpoints at close, counted on a fixture workload ──────────

def test_checkpoint_at_close_count_before_and_after_the_keeper(tmp_path, monkeypatch):
    """Before: every call's close is the last close (checkpoint + WAL delete). After: none is.

    20 settlement units = 80 calls. The row content and integrity are identical either way.
    """
    before_db = tmp_path / "before" / "obs.sqlite3"
    after_db = tmp_path / "after" / "obs.sqlite3"
    opens = {"n": 0}
    real_connect = sqlite3.connect

    def counting_connect(*a, **k):
        opens["n"] += 1
        return real_connect(*a, **k)

    monkeypatch.setattr(sqlite_runtime, "keep_open", lambda path: None)      # the code before this change
    monkeypatch.setattr(lo.sqlite3, "connect", counting_connect)
    before = _workload(before_db, 20)
    before_opens = opens["n"]
    monkeypatch.undo()
    monkeypatch.setattr(lo.sqlite3, "connect", counting_connect)
    opens["n"] = 0
    after = _workload(after_db, 20)
    after_opens = opens["n"]
    monkeypatch.undo()

    assert len(before) == len(after) == 80
    assert before.count("ckpt") == 80                                      # a checkpoint per close
    assert after.count("ckpt") == 0                                        # none at close
    # connections: one per call either way, plus ONE keeper for the process after
    assert before_opens == 80 and after_opens == 81
    assert _rows(before_db) == _rows(after_db) == (20, 20, "ok")
    sqlite_runtime.close_keepers()                                         # the deferred, barriered checkpoint
    assert not _wal(after_db).exists() or _wal(after_db).stat().st_size == 0
    assert _rows(after_db) == (20, 20, "ok")
