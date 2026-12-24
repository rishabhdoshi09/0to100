"""research.calendar_vendor: candidate-only, parity-checked (fake client, network-free)."""
from datetime import date

from research import calendar_vendor as CV


class Fake:
    def __init__(self, year_holidays, list_2026):
        self.h, self.l = year_holidays, list_2026

    def holidays(self, d=None):
        if d is None:
            return {"data": self.l}
        return {"data": [x for x in self.h if x["date"] == d]}


def _h(d, t="TRADING_HOLIDAY"):
    return {"date": d, "holiday_type": t, "closed_exchanges": ["NSE", "BSE"] if t == "TRADING_HOLIDAY" else []}


def test_not_published(tmp_path, monkeypatch):
    monkeypatch.setattr(CV, "parity_2026", lambda c: {"equal": True})
    r = CV.probe(2027, tmp_path, client=Fake([], []))
    assert r["status"] == "NOT_PUBLISHED" and (tmp_path / "candidate_2027.json").exists()


def test_candidate_built_and_never_verified(tmp_path, monkeypatch):
    monkeypatch.setattr(CV, "parity_2026", lambda c: {"equal": True})
    hs = [_h("2027-01-26"), _h("2027-03-22"), _h("2027-10-02", "SETTLEMENT_HOLIDAY"), _h("2027-11-08", "SPECIAL_TIMING")]
    r = CV.probe(2027, tmp_path, client=Fake(hs, []))
    assert r["status"] == "CANDIDATE_VENDOR_UPSTOX"
    assert r["weekday_holidays"] == ["2027-01-26", "2027-03-22"]
    assert r["manifest_entry"]["status"] != "VERIFIED_COMPLETE" and r["manifest_entry"]["weekday_holidays"] == 2


def test_no_parity_rejects(tmp_path, monkeypatch):
    monkeypatch.setattr(CV, "parity_2026", lambda c: {"equal": False})
    r = CV.probe(2027, tmp_path, client=Fake([_h("2027-01-26")], []))
    assert r["status"] == "CANDIDATE_REJECTED_NO_2026_PARITY"
