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


# ---------------------------------------------------------------- review 9 (QT-03/09/12)
def test_missing_candle_field_stays_retryable(tmp_path, monkeypatch):
    """QT-03: a 200 without a candle array is not evidence of an empty window."""
    chunk = H.Chunk("NSE_EQ|X", "days", 1, "2020-01-01", "2020-01-31")
    store = H.Store(tmp_path / "s")
    client = FakeClient({})
    monkeypatch.setattr(client, "historical_candles", lambda *a: U.Response({}, {}))
    rep = H.acquire(client, store, [chunk])
    assert [r["status"] for r in store.records()] == ["ERROR"] and rep["errors"] == {"MALFORMED_RESPONSE": 1}
    assert chunk.chunk_id not in store.completed()
    assert store.records()[0]["raw_sha256"]                      # the raw body is kept for diagnosis


def test_unusable_candle_rows_stay_retryable(tmp_path):
    chunk = H.Chunk("NSE_EQ|X", "days", 1, "2020-01-01", "2020-01-31")
    store = H.Store(tmp_path / "s")
    H.acquire(FakeClient({(chunk.instrument_key, chunk.from_date, chunk.to_date): [["2020-01-02"], ["x", 1]]}),
              store, [chunk])
    assert [r["status"] for r in store.records()] == ["ERROR"] and chunk.chunk_id not in store.completed()


def test_explicit_empty_array_is_empty(tmp_path):
    chunk = H.Chunk("NSE_EQ|X", "days", 1, "2020-01-01", "2020-01-31")
    store = H.Store(tmp_path / "s")
    H.acquire(FakeClient({}), store, [chunk])
    assert [r["status"] for r in store.records()] == ["EMPTY"] and chunk.chunk_id in store.completed()


def test_assembly_reports_open_interest_conflict(tmp_path):
    """QT-09: every retained field, open interest included, must agree on overlaps."""
    a = H.Chunk("NSE_EQ|X", "days", 1, "2020-01-01", "2020-01-05")
    b = H.Chunk("NSE_EQ|X", "days", 1, "2020-01-05", "2020-01-09")
    first = _c("2020-01-05", 10)
    second = first[:-1] + [1]
    client = FakeClient({
        (a.instrument_key, a.from_date, a.to_date): [first],
        (b.instrument_key, b.from_date, b.to_date): [second],
    })
    store = H.Store(tmp_path / "s")
    H.acquire(client, store, [a, b])
    assert H.assemble(store, a.instrument_key)[1]


def test_bhav_conflicting_content_date_is_rejected(tmp_path):
    for name, close in [("a.csv", 10), ("b.csv", 11)]:
        (tmp_path / name).write_text(
            f"SYMBOL, SERIES, DATE1, PREV_CLOSE, CLOSE_PRICE\n"
            f"ABC, EQ, 02-Jan-2020, 9, {close}\n"
        )
    with pytest.raises(ValueError):
        H._bhav_closes(tmp_path, "ABC")


def test_bhav_identical_duplicate_is_fine(tmp_path):
    for name in ("a.csv", "b.csv"):
        (tmp_path / name).write_text("SYMBOL, SERIES, DATE1, PREV_CLOSE, CLOSE_PRICE\nABC, EQ, 02-Jan-2020, 9, 10\n")
    assert H._bhav_closes(tmp_path, "ABC") == {"2020-01-02": (10.0, 9.0)}


def test_close_within_tick_does_not_suggest_adjustment():
    result = H.validate_against_bhav(
        [{"date": "2020-01-02", "close": 1.0}],
        {"2020-01-02": (1.05, 1.0)},
    )
    assert result["close_match_share"] == 1.0
    assert result["adjusted_suspected"] is False


def test_bulk_refuses_unmounted_directory_with_matching_prefix(tmp_path, monkeypatch):
    """QT-12: a plain directory at the mount path is not the archive volume; nothing is created."""
    archive = tmp_path / "Expansion"
    archive.mkdir()
    monkeypatch.setattr(H, "BULK_ROOT_PREFIX", str(archive) + "/")
    store = H.Store(archive / "history")
    chunks = [
        H.Chunk(f"NSE_EQ|K{i}", "days", 1, "2020-01-01", "2020-01-31")
        for i in range(H.PILOT_MAX_REQUESTS + 1)
    ]
    client = FakeClient({})
    with pytest.raises(U.UpstoxRefused):
        H.acquire(client, store, chunks, allow_bulk=True)
    assert client.calls == [] and not (archive / "history").exists()


def test_bulk_runs_only_when_the_volume_check_passes(tmp_path, monkeypatch):
    chunks = [H.Chunk(f"NSE_EQ|K{i}", "days", 1, "2020-01-01", "2020-01-31") for i in range(H.PILOT_MAX_REQUESTS + 1)]
    monkeypatch.setattr(H, "on_archive_volume", lambda root: True)
    client = FakeClient({})
    with pytest.raises(U.UpstoxRefused):
        H.acquire(client, H.Store(tmp_path / "s"), chunks)          # the volume alone is not consent
    rep = H.acquire(client, H.Store(tmp_path / "s"), chunks, allow_bulk=True, max_requests=len(chunks))
    assert rep["requested"] == len(chunks) and rep["stopped"] == ""


def test_pilot_stops_before_any_request_without_held_bhavcopy(tmp_path, monkeypatch, capsys):
    """CI guard follow-up: the --bhav default is resolved through core.runtime_paths, and an empty one is refused."""
    def no_client(*a, **k):
        raise AssertionError("no client may be built when there is nothing to validate against")

    monkeypatch.setattr(U, "UpstoxClient", no_client)
    (tmp_path / "empty").mkdir()
    assert H.main(["--root", str(tmp_path / "s"), "--bhav", str(tmp_path / "empty")]) == 2
    assert "NO_HELD_BHAVCOPY" in capsys.readouterr().out
    monkeypatch.setenv("QT_RUNTIME_ROOT", str(tmp_path / "rt"))
    assert H.main(["--root", str(tmp_path / "s")]) == 2
    assert str(tmp_path / "rt" / "logs" / "bhav") in capsys.readouterr().out
    assert not (tmp_path / "s").exists()
