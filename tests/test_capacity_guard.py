import json

import pytest
from product import paper_autopilot as pa
from product import fo_paper_runtime as fo
from product.adaptive import service


@pytest.mark.parametrize("bad", ["", "null", '{"2026-12-18":null}', '{"2026-12-18":42}', '{"2026-12-18":[""]}'])
def test_corrupt_daily_limit_blocks_both_books(tmp_path, monkeypatch, bad):
    path = tmp_path / "q.json"
    path.write_text(bad)
    monkeypatch.setattr(pa, "_exploration_path", lambda: path)
    assert len(pa._exploration_taken("2026-12-18")) >= 8
    assert not fo._reserve_exploration_slot("2026-12-18", "FNO:NIFTY")
    assert not pa._record_exploration("2026-12-18", "A")
    assert path.read_text() == bad


def test_caps_cannot_be_disabled_or_exceeded(tmp_path, monkeypatch):
    day = "2026-12-18"
    monkeypatch.setattr(pa, "_exploration_path", lambda: tmp_path / "quota.json")
    monkeypatch.setenv("QT_FNO_SHARED_EXPLORATION_CAP", "0")
    monkeypatch.setenv("QT_PAPER_EXPLORATION_MAX_PER_DAY", "20")
    assert pa.exploration_max_per_day() == 8
    for i in range(7):
        assert pa._record_exploration(day, f"S{i}")
    assert fo._reserve_exploration_slot(day, "FUT:NIFTY")
    assert not fo._reserve_exploration_slot(day, "FNO:BANKNIFTY")
    assert not pa._record_exploration(day, "EXTRA")
    assert len(pa._exploration_taken(day)) == 8
    monkeypatch.setenv("QT_PAPER_EXPLORATION_MAX_PER_DAY", "0")
    assert not pa._record_exploration("2026-12-19", "A")


def test_last_account_gate_cannot_burn_slot(tmp_path, monkeypatch):
    from tests.test_paper_autopilot_money_path import _cycle, _eligible_card
    from research.auto_research.paper_book import PaperBook
    from risk import portfolio_risk
    from contextlib import contextmanager
    locked = []
    @contextmanager
    def lock():
        locked.append(1)
        try:
            yield
        finally:
            locked.pop()
    def gate(*a, **kw):
        if locked:
            return {"ok": False, "reason_code": "BOOK_CHANGED", "detail": "capacity exhausted"}
        return {"ok": True}
    monkeypatch.setattr(portfolio_risk, "account_mutation_lock", lock)
    monkeypatch.setattr(portfolio_risk, "account_exposure_gate", gate)
    monkeypatch.setattr(pa, "_exploration_path", lambda: tmp_path / "quota.json")
    out = _cycle(PaperBook(capital=100000.), [_eligible_card(reco_tier="watch")])
    assert not out["taken"] and any(r.get("reason_code") == "BOOK_CHANGED" for r in out["rejections"])
    assert pa._exploration_taken("2026-09-01") == []


def test_conflicts_block_forward_verdict(tmp_path, monkeypatch):
    spec = tmp_path / "registration.json"
    spec.write_text(json.dumps({"id": "fixture"}))
    monkeypatch.setattr(service, "LEAD", spec)
    ledger = tmp_path / "forward.jsonl"
    ledger.write_text("".join(json.dumps({"session": "same", "arms": {"lead": y}})+"\n" for y in [1, -1]))
    svc = service.Service(tmp_path)
    assert svc.forward()["error"] == "CONFLICTING_SESSION"
    assert svc.lead_status()["verdict"] == "BLOCKED"
