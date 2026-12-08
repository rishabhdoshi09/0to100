"""8 Dec perf: live_edge reuses closed rows only while the outcomes DB and its WAL are unchanged."""
import importlib

import pytest


@pytest.fixture()
def db(tmp_path, monkeypatch):
    import core.signal_outcome_tracker as tr
    from scan import live_edge as LE
    monkeypatch.setattr(tr, "_DB_PATH", str(tmp_path / "outcomes.db"))
    LE._ROWS_MEMO.update(key=None, at=0.0, rows=None)
    LE._PROFILE_MEMO.update(key=None, at=0.0, value=None)
    conn = tr._get_conn()
    conn.close()
    return tr, LE


def _insert(tr, sym, pct, worked):
    conn = tr._get_conn()
    conn.execute("INSERT INTO signal_log (symbol, logged_at, signal_type, archetype, regime, entry_price, stop_price, "
                 "quality_score, outcome_pct, worked) VALUES (?, '2026-11-02T10:00:00', 'BUY', 'BREAKOUT_52W', 'RISK_ON', "
                 "100, 95, 60, ?, ?)", (sym, pct, worked))
    conn.commit()
    conn.close()


def test_rows_are_reused_while_unchanged_and_refreshed_after_a_write(db, monkeypatch):
    tr, LE = db
    _insert(tr, "AAA", 2.0, 1)
    calls = {"n": 0}
    real = LE._read_closed_rows

    def counting():
        calls["n"] += 1
        return real()
    monkeypatch.setattr(LE, "_read_closed_rows", counting)
    assert len(LE._closed_rows()) == 1 and len(LE._closed_rows()) == 1
    assert calls["n"] == 1                                   # second call served from the memo
    _insert(tr, "BBB", -1.0, 0)                              # a committed write changes the DB/WAL
    assert len(LE._closed_rows()) == 2 and calls["n"] == 2   # fresh read, never stale


def test_memo_can_be_disabled_and_failed_reads_are_not_cached(db, monkeypatch):
    tr, LE = db
    _insert(tr, "AAA", 2.0, 1)
    monkeypatch.setenv("QT_LIVE_EDGE_CACHE", "0")
    calls = {"n": 0}
    real = LE._read_closed_rows
    monkeypatch.setattr(LE, "_read_closed_rows", lambda: (calls.__setitem__("n", calls["n"] + 1), real())[1])
    LE._closed_rows(); LE._closed_rows()
    assert calls["n"] == 2
    monkeypatch.delenv("QT_LIVE_EDGE_CACHE")
    monkeypatch.setattr(LE, "_read_closed_rows", lambda: None)
    assert LE._closed_rows() == [] and LE._ROWS_MEMO["rows"] is None


def test_profile_edge_unchanged_by_the_memo(db):
    tr, LE = db
    for i in range(3):
        _insert(tr, f"S{i}", 1.0 + i, 1)
    a = LE.profile_edge()
    b = LE.profile_edge()
    assert a == b and a["signals"]["BREAKOUT_52W"]["n"] == 3


def test_profile_memo_refreshes_after_a_write_and_returns_copies(db):
    tr, LE = db
    _insert(tr, "AAA", 2.0, 1)
    a = LE.profile_edge()
    a["signals"]["BREAKOUT_52W"]["n"] = 999                  # a caller mutating its copy
    assert LE.profile_edge()["signals"]["BREAKOUT_52W"]["n"] == 1
    _insert(tr, "BBB", 1.0, 1)
    assert LE.profile_edge()["signals"]["BREAKOUT_52W"]["n"] == 2
