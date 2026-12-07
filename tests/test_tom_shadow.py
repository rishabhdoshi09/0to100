"""H-TOM-01 forward shadow ledger: registration before entry, idempotent settlement, no double credit."""
from __future__ import annotations

from datetime import date

from research import tom_shadow as TS


def _setup(tmp_path, monkeypatch):
    monkeypatch.setattr(TS, "_ledger_path", lambda: tmp_path / "shadow.jsonl")


def test_window_dates_respect_weekends_and_holidays():
    w = TS.window_for(date(2027, 1, 1), {"2026-12-25"})
    assert w == {"window_id": "TOM-2027-01", "entry_date": "2026-12-30", "exit_date": "2027-01-05"}


def test_registered_before_entry_then_settled_once(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    calls = []

    def closes(a, b):
        calls.append((a, b))
        return {a: 100.0, b: 101.0}

    r1 = TS.run(date(2026, 12, 8), holidays=set(), closes=closes)
    assert "TOM-2027-01" in r1["registered"] and not r1["settled"]
    assert TS.run(date(2026, 12, 9), holidays=set(), closes=closes)["registered"] == []     # idempotent
    r3 = TS.run(date(2027, 1, 6), holidays=set(), closes=closes)
    assert r3["settled"] == ["TOM-2027-01"]
    assert TS.run(date(2027, 1, 7), holidays=set(), closes=closes)["settled"] == []          # no double credit
    s = TS.summary()
    assert s["n_settled"] == 1 and abs(s["mean_net"] - (0.01 - TS.COST)) < 1e-12
    assert s["claim"].startswith("none")


def test_window_whose_entry_has_passed_is_never_registered_late(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    out = TS.run(date(2026, 12, 31), holidays=set(), closes=lambda a, b: {})
    assert "TOM-2027-01" not in out["registered"]


def test_missing_closes_stay_pending_not_zero(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    TS.run(date(2026, 12, 8), holidays=set(), closes=lambda a, b: {})
    out = TS.run(date(2027, 1, 6), holidays=set(), closes=lambda a, b: {})
    assert out["settled"] == [] and any("DATA_UNAVAILABLE" in p for p in out["pending"])
