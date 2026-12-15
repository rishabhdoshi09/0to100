"""Owner switch: no NEW F&O paper entries while existing positions stay managed.

Network-free. Each runtime test uses its own QT_RUNTIME_ROOT, so the switch
file and the shared account books are the test's own.
"""
import json
from datetime import datetime, timedelta, timezone

import pytest

from product import fo_entry_suspension as S
from product.fo_paper_runtime import run_fo_paper_cycle
from product.fo_paper_store import FoPaperStore
from tests.test_fo_paper_runtime import _QuoteClient, _directional

IST = timezone(timedelta(hours=5, minutes=30))
OPEN_AT = datetime(2026, 9, 29, 10, 15, tzinfo=IST)


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_RUNTIME_ROOT", str(tmp_path / "runtime"))
    monkeypatch.delenv(S.ENV, raising=False)
    return tmp_path


def _cycle(store, *, now=OPEN_AT, directional=None, client=None, allow=True):
    return run_fo_paper_cycle(
        directional if directional is not None else _directional(),
        client=client or _QuoteClient(last=50, high=50, low=50, bid=49),
        now_ist=now, allow_new_entries=allow, store=store, capital=200_000,
    )


def test_no_state_file_means_not_suspended_and_nothing_is_created(root):
    state = S.read_state()
    assert state["suspended"] is False and state["source"] == "none"
    assert not S.state_path().exists()


def test_suspend_resume_round_trip_keeps_history(root):
    with pytest.raises(ValueError):
        S.suspend("  ")
    state = S.suspend("F&O audit pending", by="owner")
    assert state["suspended"] is True and state["source"] == "file"
    assert state["reason"] == "F&O audit pending" and state["since"]
    state = S.resume(by="owner", note="audit done")
    assert state["suspended"] is False
    body = json.loads(S.state_path().read_text())
    assert [h["action"] for h in body["history"]] == ["SUSPEND", "RESUME"]


@pytest.mark.parametrize("text", ["{not json", json.dumps({"schema": "other", "suspended": False}),
                                  json.dumps({"schema": S.SCHEMA, "suspended": "no"})])
def test_unreadable_state_file_suspends_new_entries(root, text):
    path = S.state_path()
    path.parent.mkdir(parents=True)
    path.write_text(text)
    state = S.read_state()
    assert state["suspended"] is True and state["source"] == "unreadable"


def test_environment_can_suspend_but_never_lift_a_file_suspension(root, monkeypatch):
    monkeypatch.setenv(S.ENV, "suspended")
    assert S.read_state()["source"] == "env"
    S.suspend("audit")
    monkeypatch.setenv(S.ENV, "allowed")
    assert S.read_state()["suspended"] is True
    S.resume()
    assert S.read_state()["suspended"] is False


def test_suspended_cycle_opens_nothing_and_names_the_reason(root):
    S.suspend("F&O audit pending")
    with FoPaperStore(root / "fo.sqlite3") as store:
        result = _cycle(store)
        assert store.load_positions() == []
    assert result["opened_count"] == 0
    assert result["new_entries_allowed"] is False
    assert result["entry_block_reason"] == S.REASON_CODE
    assert result["skipped"] == [{"symbol": "RELIANCE", "reason": S.REASON_CODE}]
    assert result["entry_suspension"]["reason"] == "F&O audit pending"


def test_suspension_still_manages_and_stops_out_an_open_position(root):
    path = root / "fo.sqlite3"
    with FoPaperStore(path) as store:
        assert _cycle(store)["opened_count"] == 1          # opened before the suspension
    S.suspend("F&O audit pending")
    # Next session: the option trades through its stop (40). Management must
    # still settle it while suspended, and must not open a replacement.
    with FoPaperStore(path) as store:
        result = _cycle(store, now=OPEN_AT + timedelta(days=1),
                        client=_QuoteClient(last=35, high=51, low=30, bid=34))
        assert store.load_positions() == []
        assert store.status()["closed_trades"] == 1
    assert result["settled_count"] == 1 and result["open_count"] == 0
    assert result["settled"][0]["exit_reason"]
    assert result["opened_count"] == 0
    assert result["skipped"][-1]["reason"] == S.REASON_CODE


def test_resume_restores_entries(root):
    S.suspend("audit")
    S.resume()
    with FoPaperStore(root / "fo.sqlite3") as store:
        result = _cycle(store)
    assert result["opened_count"] == 1
    assert result["entry_block_reason"] == ""


def test_outside_the_entry_window_the_suspension_is_not_reported_as_the_blocker(root):
    S.suspend("audit")
    with FoPaperStore(root / "fo.sqlite3") as store:
        result = _cycle(store, allow=False)
    assert result["entry_block_reason"] == ""
    assert result["skipped"] == []


def test_desk_shows_the_suspension_first():
    from product import fo_desk

    now = datetime(2026, 9, 29, 10, 0, tzinfo=IST)
    scan = {"available": True, "status": "READY", "as_of": "2026-09-29", "candidates": [],
            "generated_at": now.timestamp()}
    book = {"available": True, "open_positions": [],
            "entry_suspension": {"suspended": True, "reason": "F&O audit pending",
                                 "reason_code": S.REASON_CODE}}
    desk = fo_desk.build_fo_desk(scan, book, now=now)
    assert desk["new_entries_suspended"] is True
    assert desk["blockers"][0]["reason"] == S.REASON_CODE
    assert fo_desk.build_fo_desk(scan, {"available": True}, now=now)["new_entries_suspended"] is False


def test_cli_status_suspend_resume(root, capsys):
    assert S.main(["suspend", "--reason", "audit"]) == 0
    assert json.loads(capsys.readouterr().out)["suspended"] is True
    assert S.main(["status"]) == 0
    assert json.loads(capsys.readouterr().out)["reason"] == "audit"
    assert S.main(["resume"]) == 0
    assert json.loads(capsys.readouterr().out)["suspended"] is False
