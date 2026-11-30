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
    """CI guard follow-up: in cross-source mode the --bhav default is resolved through core.runtime_paths, and an
    empty one is refused before any client exists."""
    def no_client(*a, **k):
        raise AssertionError("no client may be built when there is nothing to validate against")

    monkeypatch.setattr(U, "UpstoxClient", no_client)
    (tmp_path / "empty").mkdir()
    base = ["--root", str(tmp_path / "s"), "--cross-source", "--d2-confirmed"]
    assert H.main(base + ["--bhav", str(tmp_path / "empty")]) == 2
    assert "NO_HELD_BHAVCOPY" in capsys.readouterr().out
    monkeypatch.setenv("QT_RUNTIME_ROOT", str(tmp_path / "rt"))
    assert H.main(base) == 2
    assert str(tmp_path / "rt" / "logs" / "bhav") in capsys.readouterr().out
    assert not (tmp_path / "s").exists()


# ------------------------------------------------- Upstox-only vs cross-source (D2)
class PilotClient:
    """Fake for main(): health, candles, corporate actions and one quote, all counted."""
    calls: list = []

    def __init__(self, *a, **k):
        PilotClient.calls = []

    def health(self):
        PilotClient.calls.append("health")
        return {"ok": True}

    def historical_candles(self, key, unit, interval, to_date, from_date=None):
        PilotClient.calls.append(("candles", key, from_date))
        if key == "NSE_EQ|INE018I01017" or from_date != "2019-12-27":
            return U.Response({"candles": []}, {"source_id": "upstox_api"})
        return U.Response({"candles": [_c("2020-01-02", 100.0), _c("2020-01-03", 101.0)]}, {"source_id": "upstox_api"})

    def fundamentals(self, isin, kind):
        PilotClient.calls.append(("ca", isin))
        return U.Response([], {"source_id": "upstox_api"})

    def quotes(self, keys, kind="quotes", interval=None):
        PilotClient.calls.append(("quote", len(keys)))
        return U.Response({}, {"source_id": "upstox_api"})


def test_default_pilot_is_upstox_only_and_never_reads_held_files(tmp_path, monkeypatch):
    monkeypatch.setattr(U, "UpstoxClient", PilotClient)
    monkeypatch.setattr(H, "_bhav_closes", lambda *a, **k: (_ for _ in ()).throw(AssertionError("held file read")))
    monkeypatch.delenv("QT_RUNTIME_ROOT", raising=False)
    assert H.main(["--root", str(tmp_path / "s"), "--max-requests", "33", "--corporate-actions", "--quote-check"]) == 0
    rep = __import__("json").loads((tmp_path / "s" / "pilot_report.json").read_text())
    assert rep["cross_source"]["status"] == "NOT_RUN_D2_UNRESOLVED"
    assert rep["requests"] == {"health": 1, "historical_candles": 33, "corporate_actions": 8, "market_quote": 1}
    assert rep["upstox_only"]["summary"]["served"]["large Reliance"] is True
    assert rep["upstox_only"]["summary"]["served"]["delisted Mindtree (merged 2022)"] is False
    # a same-day rerun resumes: only the 11 windows ending today are provisional and re-requested
    assert H.main(["--root", str(tmp_path / "s"), "--corporate-actions", "--quote-check"]) == 0
    rep2 = __import__("json").loads((tmp_path / "s" / "pilot_report.json").read_text())
    assert rep2["requests"] == {"health": 1, "historical_candles": 11, "corporate_actions": 0, "market_quote": 0}
    assert H.main(["--root", str(tmp_path / "s"), "--max-requests", "0"]) == 0
    rep3 = __import__("json").loads((tmp_path / "s" / "pilot_report.json").read_text())
    assert rep3["requests"]["historical_candles"] == 0


def test_cross_source_needs_the_d2_confirmation_before_any_request(tmp_path, monkeypatch, capsys):
    def no_client(*a, **k):
        raise AssertionError("no request may be made before D2 is confirmed")

    monkeypatch.setattr(U, "UpstoxClient", no_client)
    bhav = tmp_path / "bhav"
    bhav.mkdir()
    (bhav / "a.csv").write_text("SYMBOL, SERIES, DATE1, PREV_CLOSE, CLOSE_PRICE\n")
    assert H.main(["--root", str(tmp_path / "s"), "--cross-source", "--bhav", str(bhav)]) == 2
    assert "D2_UNRESOLVED" in capsys.readouterr().out and not (tmp_path / "s").exists()


def test_offline_reanalysis_builds_no_client(tmp_path, monkeypatch):
    monkeypatch.setattr(U, "UpstoxClient", lambda *a, **k: (_ for _ in ()).throw(AssertionError("client built")))
    assert H.main(["--root", str(tmp_path / "s"), "--offline"]) == 0
    rep = __import__("json").loads((tmp_path / "s" / "pilot_report.json").read_text())
    assert rep["requests"]["health"] == 0 and rep["mode"] == "offline"


def test_auxiliary_requests_are_bounded(tmp_path):
    with pytest.raises(U.UpstoxRefused):
        H.fetch_corporate_actions(PilotClient(), H.Store(tmp_path / "s"), ["INE002A01018"],
                                  max_requests=H.CA_MAX_REQUESTS + 1)
    with pytest.raises(U.UpstoxRefused):
        H.fetch_quote_check(PilotClient(), H.Store(tmp_path / "s"), [f"NSE_EQ|K{i}" for i in range(501)])


def test_daily_rows_merge_by_session_date_whatever_the_time_stamp(tmp_path):
    """Upstox stamps some daily candles T09:15 instead of T00:00 (measured 30 Nov: 719 per equity, 2016-18).
    Overlapping windows must yield ONE row per session, and different values on one date are a conflict."""
    a = H.Chunk("NSE_EQ|X", "days", 1, "2020-01-01", "2020-01-05")
    b = H.Chunk("NSE_EQ|X", "days", 1, "2020-01-05", "2020-01-09")
    late = ["2020-01-05T09:15:00+05:30", 11, 12, 10, 11, 100, 0]
    fc = FakeClient({(a.instrument_key, a.from_date, a.to_date): [_c("2020-01-02", 10), _c("2020-01-05", 11)],
                     (b.instrument_key, b.from_date, b.to_date): [late, _c("2020-01-08", 13)]})
    st = H.Store(tmp_path / "s")
    H.acquire(fc, st, [a, b])
    rows, conflicts = H.assemble(st, "NSE_EQ|X")
    assert [r["date"] for r in rows] == ["2020-01-02", "2020-01-05", "2020-01-08"] and conflicts == []
    c = H.Chunk("NSE_EQ|X", "days", 1, "2020-01-08", "2020-01-10")
    fc.by_window[(c.instrument_key, c.from_date, c.to_date)] = [["2020-01-08T09:15:00+05:30", 13, 14, 12, 13.5, 100, 0]]
    H.acquire(fc, st, [c])
    rows, conflicts = H.assemble(st, "NSE_EQ|X")
    assert len(rows) == 3 and len(conflicts) == 1 and "2020-01-08" in conflicts[0]
    assert rows[-1].get("conflict") is True and not rows[0].get("conflict")


def test_two_bars_for_one_session_inside_one_response_are_a_conflict(tmp_path):
    """Measured 30 Nov: Upstox served one 2015 session twice in one window, stamped T09:15 and T00:00, with
    low and close a paisa apart. The values below are synthetic (raw Upstox data is never committed)."""
    a = H.Chunk("NSE_EQ|X", "days", 1, "2015-12-01", "2016-01-05")
    fc = FakeClient({(a.instrument_key, a.from_date, a.to_date): [
        ["2015-12-31T09:15:00+05:30", 50.0, 51.0, 49.0, 50.5, 1000, 0],
        ["2015-12-31T00:00:00+05:30", 50.0, 51.0, 48.99, 50.49, 1000, 0]]})
    st = H.Store(tmp_path / "s")
    H.acquire(fc, st, [a])
    rows, conflicts = H.assemble(st, "NSE_EQ|X")
    assert len(rows) == 1 and rows[0]["conflict"] is True and len(conflicts) == 1


def test_pilot_end_is_pinned_once_planned(tmp_path):
    st = H.Store(tmp_path / "s")
    assert H.pilot_end(st) == date.today()
    st.append({"chunk_id": "x", "instrument_key": "NSE_INDEX|Nifty 50", "unit": "days", "interval": 1,
               "from_date": "2019-12-27", "to_date": "2026-11-30", "status": "OK"})
    assert H.pilot_end(st) == date(2026, 11, 30)
    assert H.pilot_chunks(end=H.pilot_end(st))[-1].to_date == "2026-11-30"


def test_recent_probe_is_one_short_window_per_key():
    chunks = H.recent_probe_chunks(date(2026, 11, 30), ["NSE_INDEX|Nifty 50", "NSE_EQ|INE002A01018"])
    assert [(c.from_date, c.to_date) for c in chunks] == [("2026-11-24", "2026-11-30")] * 2


def test_unrecognised_instrument_key_is_terminal_not_retried(tmp_path):
    """Measured 30 Nov: delisted ISINs answer UDAPI100011 ('doesn't match any of the recognized keys'). A rerun
    re-sent all 9 such windows; the answer is definitive, so it is recorded NOT_SERVED and never re-requested
    unless the caller asks for it explicitly."""
    chunk = H.Chunk("NSE_EQ|INE018I01017", "days", 1, "2020-01-01", "2020-01-31")

    class Gone(FakeClient):
        def historical_candles(self, key, unit, interval, to_date, from_date=None):
            self.calls.append(key)
            raise U.UpstoxError("Upstox error", status=400, code="UDAPI100011")

    client, st = Gone({}), H.Store(tmp_path / "s")
    rep = H.acquire(client, st, [chunk])
    assert rep["not_served"] == 1 and st.records()[0]["status"] == "NOT_SERVED"
    rep2 = H.acquire(client, st, [chunk])
    assert rep2["requested"] == 0 and len(client.calls) == 1
    H.acquire(client, st, [chunk], retry_not_served=True)
    assert len(client.calls) == 2
    # any other error stays retryable
    class Flaky(FakeClient):
        def historical_candles(self, *a, **k):
            self.calls.append(a)
            raise U.UpstoxError("x", status=500, code="HTTP_500")
    f, st2 = Flaky({}), H.Store(tmp_path / "t")
    H.acquire(f, st2, [chunk])
    H.acquire(f, st2, [chunk])
    assert len(f.calls) == 2


def test_legacy_error_record_with_the_not_served_code_is_terminal(tmp_path):
    st = H.Store(tmp_path / "s")
    st.append({"chunk_id": "k", "status": "ERROR", "code": "UDAPI100011"})
    st.append({"chunk_id": "j", "status": "ERROR", "code": "HTTP_500"})
    assert st.completed() == {"k"} and st.completed(retry_not_served=True) == set()


def test_window_reaching_its_fetch_date_is_provisional_and_refetched(tmp_path):
    """Measured 30 Nov 20:37 IST: the day's candle is not yet served, so a window ending on its fetch date is
    incomplete by construction. It stays retryable; a fetch made after its end date completes it."""
    st = H.Store(tmp_path / "s")
    base = {"chunk_id": "k", "instrument_key": "NSE_EQ|X", "unit": "days", "interval": 1, "from_date": "2026-11-24",
            "to_date": "2026-11-30", "status": "OK"}
    st.append({**base, "recorded_at": "2026-11-30T15:07:00+00:00"})            # 20:37 IST on the end date
    assert "k" not in st.completed()
    # Review UPX-06: midnight alone is no evidence of coverage. Without a settled reference window covering
    # it, a fetch at 00:30 IST the next day stays retryable; one two days after the end date settles it.
    st.append({**base, "recorded_at": "2026-11-30T19:00:00+00:00", "last": "2026-11-27"})   # 00:30 IST 1 Dec
    assert "k" not in st.completed()
    st.append({**base, "recorded_at": "2026-12-02T03:00:00+00:00", "last": "2026-11-30"})
    assert "k" in st.completed()


def test_restatement_compares_fetches_of_one_window(tmp_path):
    a = H.Chunk("NSE_EQ|X", "days", 1, "2020-01-01", "2020-01-09")
    fc = FakeClient({(a.instrument_key, a.from_date, a.to_date): [_c("2020-01-02", 10), _c("2020-01-03", 11)]})
    st = H.Store(tmp_path / "s")
    H.acquire(fc, st, [a])
    fc.by_window[(a.instrument_key, a.from_date, a.to_date)] = [_c("2020-01-02", 10), _c("2020-01-03", 11.5),
                                                                 _c("2020-01-06", 12)]
    H.acquire(fc, st, [a], max_requests=1, refetch=True)
    rs = H.restatement(st, "NSE_EQ|X")
    assert rs["windows_refetched"] == 1 and rs["sessions_compared"] == 2 and rs["sessions_changed"] == 1
    assert rs["changed_sample"][0]["date"] == "2020-01-03" and rs["sessions_added"] == 1


# ------------------------------------------------ Codex review (UPX-06/07/09)
def test_upx06_after_midnight_window_with_missing_final_session_stays_retryable(tmp_path):
    store = H.Store(tmp_path)
    ref = H.Chunk("NSE_INDEX|Nifty 50", "days", 1, "2020-01-02", "2020-01-03")
    equity = H.Chunk("NSE_EQ|X", "days", 1, ref.from_date, ref.to_date)
    client = FakeClient({(ref.instrument_key, ref.from_date, ref.to_date): [_c("2020-01-02", 10), _c("2020-01-03", 11)],
                         (equity.instrument_key, equity.from_date, equity.to_date): [_c("2020-01-02", 10)]})
    H.acquire(client, store, [ref, equity])
    assert equity.chunk_id not in store.completed()


def test_upx07_recent_probe_cannot_spend_past_the_candle_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(U, "UpstoxClient", PilotClient)
    args = ["--root", str(tmp_path / "s")]
    assert H.main(args) == 0
    assert H.main(args + ["--max-requests", "0", "--recent-probe", "2026-11-30", "--probe-keys", "1"]) == 0
    assert not any(call[0] == "candles" for call in PilotClient.calls if isinstance(call, tuple))


def test_upx07_failed_quote_attempt_consumes_the_daily_slot(tmp_path):
    from datetime import datetime, timezone

    class Down(PilotClient):
        def quotes(self, *args, **kwargs):
            self.calls.append("quote")
            raise U.UpstoxError("unavailable", status=500, code="HTTP_500")

    client, store = Down(), H.Store(tmp_path)
    now = datetime(2026, 11, 30, 12, tzinfo=timezone.utc)
    for _ in range(2):
        H.fetch_quote_check(client, store, ["NSE_INDEX|Nifty 50"], now=now)
    assert client.calls == ["quote"]


def test_upx09_online_pilot_does_not_store_raw_payloads_in_checkout(tmp_path, monkeypatch):
    import subprocess
    repo = tmp_path / "checkout"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    monkeypatch.chdir(repo)
    monkeypatch.setattr(U, "UpstoxClient", PilotClient)
    try:
        H.main(["--root", "upstox-pilot"])
    except U.UpstoxRefused:
        pass
    assert not list(repo.rglob("*.json.gz"))
