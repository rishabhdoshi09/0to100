"""Upstox history: bounded, resumable, content-addressed; conflicts and adjustments surfaced. No network."""
from __future__ import annotations

from datetime import date

import pytest

from data import upstox_client as U
from research.sources import upstox_history as H


def test_windows_respect_the_per_request_limits():
    days = H.plan_chunks("NSE_EQ|X", "days", 1, date(2000, 1, 1), date(2026, 11, 30))
    assert len(days) == 3 and days[0].from_date == "2000-01-01" and days[-1].to_date == "2026-11-30"
    assert all((date.fromisoformat(c.to_date) - date.fromisoformat(c.from_date)).days < 3650 for c in days)
    mins = H.plan_chunks("NSE_EQ|X", "minutes", 1, date(2026, 1, 1), date(2026, 3, 31))
    assert all((date.fromisoformat(c.to_date) - date.fromisoformat(c.from_date)).days < 28 for c in mins)


class FakeClient:
    def __init__(self, by_window):
        self.by_window, self.calls = by_window, []

    def historical_candles(self, key, unit, interval, to_date, from_date=None):
        self.calls.append((key, from_date, to_date))
        candles = self.by_window.get((key, from_date, to_date), [])
        if candles == "429":
            raise U.UpstoxError("rate limited", status=429, code="RATE_LIMITED")
        return U.Response({"candles": candles}, {"source_id": "upstox_api", "body_sha256": "x" * 64})


def _c(d, close):
    return [f"{d}T00:00:00+05:30", close, close + 1, close - 1, close, 100, 0]


def test_acquisition_resumes_and_never_refetches(tmp_path):
    chunks = [H.Chunk("NSE_EQ|X", "days", 1, "2020-01-01", "2020-01-31"), H.Chunk("NSE_EQ|X", "days", 1, "2020-02-01", "2020-02-29")]
    fc = FakeClient({("NSE_EQ|X", "2020-01-01", "2020-01-31"): [_c("2020-01-02", 10)]})
    st = H.Store(tmp_path / "s")
    rep = H.acquire(fc, st, chunks, max_requests=1)
    assert rep["requested"] == 1 and rep["stopped"] == "MAX_REQUESTS"
    rep2 = H.acquire(fc, st, chunks)
    assert rep2["already_done"] == 1 and rep2["empty"] == 1 and len(fc.calls) == 2
    assert {r["status"] for r in st.records()} == {"OK", "EMPTY"}
    rec = [r for r in st.records() if r["status"] == "OK"][0]
    assert st.get_raw(rec["raw_sha256"])["provenance"]["source_id"] == "upstox_api"


def test_rate_limit_stops_the_run_and_is_recorded(tmp_path):
    chunks = [H.Chunk("NSE_EQ|X", "days", 1, "2020-01-01", "2020-01-31"), H.Chunk("NSE_EQ|X", "days", 1, "2020-02-01", "2020-02-29")]
    fc = FakeClient({("NSE_EQ|X", "2020-01-01", "2020-01-31"): "429"})
    st = H.Store(tmp_path / "s")
    rep = H.acquire(fc, st, chunks)
    assert rep["stopped"] == "RATE_LIMITED" and len(fc.calls) == 1 and st.records()[0]["status"] == "ERROR"


def test_bulk_is_refused_off_the_archive(tmp_path):
    chunks = [H.Chunk(f"NSE_EQ|K{i}", "days", 1, "2020-01-01", "2020-01-31") for i in range(H.PILOT_MAX_REQUESTS + 1)]
    with pytest.raises(U.UpstoxRefused):
        H.acquire(FakeClient({}), H.Store(tmp_path / "s"), chunks)
    with pytest.raises(U.UpstoxRefused):
        H.acquire(FakeClient({}), H.Store(tmp_path / "s"), chunks, allow_bulk=True)     # not under /Volumes/Expansion


def test_assembly_flags_disagreeing_overlaps(tmp_path):
    a = H.Chunk("NSE_EQ|X", "days", 1, "2020-01-01", "2020-01-05")
    b = H.Chunk("NSE_EQ|X", "days", 1, "2020-01-05", "2020-01-09")
    fc = FakeClient({("NSE_EQ|X", "2020-01-01", "2020-01-05"): [_c("2020-01-02", 10), _c("2020-01-05", 11)],
                     ("NSE_EQ|X", "2020-01-05", "2020-01-09"): [_c("2020-01-05", 12), _c("2020-01-08", 13)]})
    st = H.Store(tmp_path / "s")
    H.acquire(fc, st, [a, b])
    rows, conflicts = H.assemble(st, "NSE_EQ|X")
    assert [r["date"] for r in rows] == ["2020-01-02", "2020-01-05", "2020-01-08"] and len(conflicts) == 1


def test_validation_reveals_adjustment_and_gaps(tmp_path):
    bhav = tmp_path / "bhav"
    bhav.mkdir()
    hdr = "SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE\n"
    for d, dd, close in (("02-Jan-2020", "02012020", 200.0), ("03-Jan-2020", "03012020", 202.0), ("06-Jan-2020", "06012020", 101.0)):
        (bhav / f"{dd}.csv").write_text(hdr + f"ABC, EQ, {d}, 0, 0, 0, 0, 0, {close}\n")
    bh = H._bhav_closes(bhav, "ABC")
    assert bh["2020-01-02"][0] == 200.0 and len(bh) == 3
    rows = [{"date": "2020-01-02", "close": 100.0}, {"date": "2020-01-06", "close": 101.0}]   # split-adjusted back-history
    v = H.validate_against_bhav(rows, bh)
    assert v["common_dates"] == 2 and v["close_match_share"] == 0.5
    assert v["mismatch_ratios"] == [2.0] and v["adjusted_suspected"] is True and v["missing_in_upstox"] == 1


def test_pilot_is_small_and_fixed():
    assert len(H.pilot_chunks(end=date(2026, 11, 30))) <= 40
    assert all("|" in key for _, key, _ in H.PILOT_INSTRUMENTS)
