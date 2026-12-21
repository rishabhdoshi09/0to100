"""Dual-stage EOD (owner directive 20 Dec 2026): provisional evening prices rank, confirmed closes trade.

Synthetic values and a fake Upstox client only; no network, no production runtime.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from data import eod_failover as EF

IST = timezone(timedelta(hours=5, minutes=30))
PREV, S, NEXT = date(2025, 3, 3), date(2025, 3, 4), date(2025, 3, 5)
N = 250


def _ts(d, hh=15, mm=30):
    return int(datetime(d.year, d.month, d.day, hh, mm, tzinfo=IST).timestamp() * 1000)


def _official(logs: Path, d: date, close=lambda i: 100.0 + i, n=N):
    (logs / "bhav").mkdir(parents=True, exist_ok=True)
    rows = ["SYMBOL, SERIES, DATE1, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, CLOSE_PRICE, LAST_PRICE, TTL_TRD_QNTY, DELIV_PER"]
    for i in range(n):
        c = close(i)
        rows.append(f"S{i:03d}, EQ, {d.strftime('%d-%b-%Y')}, {c}, {c * 1.02:.2f}, {c * 0.98:.2f}, {c}, {c}, 1000, 50")
    (logs / "bhav" / f"{d.strftime('%d%m%Y')}.csv").write_text("\n".join(rows) + "\n")


class FakeUpstox:
    """instrument master + quotes (evening live bar, next-morning prev_close) + daily candles (official close)."""

    def __init__(self, *, evening=lambda i: 100.5 + i, official=lambda i: 100.0 + i, live_day=S, candles_for=()):
        self.master = [{"isin": f"INE{i:07d}", "trading_symbol": f"S{i:03d}", "instrument_type": "EQ",
                        "segment": "NSE_EQ"} for i in range(N)]
        self.evening, self.official, self.live_day, self.candles_for = evening, official, live_day, set(candles_for)
        self.calls = {"quotes": 0, "candles": 0}

    def instrument_file(self, name, keep=None):
        return [r for r in self.master if keep is None or keep(r)], {}

    def quotes(self, keys, kind="quotes", interval=None):
        self.calls["quotes"] += 1
        data = {}
        for k in keys:
            i = int(k.split("INE")[1])
            if kind == "ohlc":
                c = self.evening(i)
                data[k] = {"instrument_token": k, "live_ohlc": {"ts": _ts(self.live_day), "open": c, "high": c * 1.02,
                                                                "low": c * 0.98, "close": c, "volume": 1000}}
            else:
                # the real v3 FULL quote shape: the bar is "ohlc" (no "live_ohlc"), dated by ohlc.ts
                data[k] = {"instrument_token": k, "ohlc": {"ts": _ts(self.live_day, 9, 25)},
                           "prev_close_price": self.official(i)}
        return SimpleNamespace(data=data, provenance={})

    def historical_candles(self, key, unit, n, to_date, from_date=None):
        self.calls["candles"] += 1
        i = int(key.split("INE")[1])
        d = date.fromisoformat(to_date)
        c = self.official(i)
        candles = [[f"{d.isoformat()}T00:00:00+05:30", c, c * 1.02, c * 0.98, c, 1000, 0]] if d in self.candles_for else []
        return SimpleNamespace(data={"candles": candles}, provenance={})


def _sessions_kw():
    days = [PREV, S, NEXT]
    return {"sessions": [PREV, S], "next_session_of": lambda d: days[days.index(d) + 1]}


def test_scheduler_evening_provisional_then_morning_final_and_pit(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_EOD_VENDOR_FAILOVER", "1")
    _official(tmp_path, PREV)
    up = FakeUpstox()
    evening = datetime(2025, 3, 4, 18, 0, tzinfo=IST)
    out = EF.run_scheduled(tmp_path, now=evening, client=up, **_sessions_kw())
    assert out["states"] == {PREV.isoformat(): EF.OFFICIAL, S.isoformat(): EF.PROVISIONAL}
    assert [a["action"] for a in out["actions"]] == ["acquire_quotes"]
    # entries wait; the scan ranks on provisional closes (preliminary)
    up.live_day = NEXT
    morning = datetime(2025, 3, 5, 9, 25, tzinfo=IST)
    out = EF.run_scheduled(tmp_path, now=morning, client=up, **_sessions_kw())
    assert out["states"][S.isoformat()] == EF.FINAL and out["actions"][0]["action"] == "finalize_prev_close"
    # point in time: a decision on the evening of S sees the provisional close, one after finalization the official
    assert EF.close_as_of(tmp_path, S, "S010", evening) == (pytest.approx(110.5), "PROVISIONAL")
    assert EF.close_as_of(tmp_path, S, "S010", morning + timedelta(minutes=5)) == (pytest.approx(110.0), "OFFICIAL")
    assert EF.close_as_of(tmp_path, PREV, "S010", evening) == (pytest.approx(110.0), "OFFICIAL")


def test_scheduler_repairs_an_older_gap_from_candles_and_respects_retry_limits(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_EOD_VENDOR_FAILOVER", "1")
    monkeypatch.setattr(EF, "CANDLE_WIRE_CAP", 100)
    _official(tmp_path, date(2025, 2, 28))
    up = FakeUpstox(candles_for={PREV})
    now = datetime(2025, 3, 6, 10, 0, tzinfo=IST)
    days = [date(2025, 2, 28), PREV, S, NEXT, date(2025, 3, 6)]
    kw = {"sessions": [PREV], "next_session_of": lambda d: days[days.index(d) + 1]}
    monkeypatch.setattr(EF, "repair_from_candles",
                        lambda logs, d, client=None, wire_cap=100, _real=EF.repair_from_candles: _real(logs, d, client=client, wire_cap=100))
    first = EF.run_scheduled(tmp_path, now=now, client=up, **kw)
    assert first["actions"][0]["action"] == "repair_candles_partial"          # 100 of 250 keys, resumes later
    assert EF.run_scheduled(tmp_path, now=now + timedelta(minutes=5), client=up, **kw)["actions"] == []   # spacing
    later = now
    for _ in range(3):
        later += timedelta(minutes=16)
        res = EF.run_scheduled(tmp_path, now=later, client=up, **kw)
    assert res["states"][PREV.isoformat()] == EF.FINAL
    assert up.calls["candles"] == N
    # strict PIT: a repaired session is unknown to any decision before its repair time
    assert EF.close_as_of(tmp_path, PREV, "S001", datetime(2025, 3, 3, 18, 0, tzinfo=IST))[1] == "UNKNOWN_AT_AS_OF"


def test_scheduler_is_off_without_the_host_setting(tmp_path, monkeypatch):
    monkeypatch.delenv("QT_EOD_VENDOR_FAILOVER", raising=False)
    assert EF.run_scheduled(tmp_path, now=datetime.now(IST), client=FakeUpstox(), **_sessions_kw()) == {
        "enabled": False, "actions": [], "states": {}}


def test_store_merges_vendor_day_only_when_enabled_and_finalization_replaces_rows(tmp_path, monkeypatch):
    from data import bhavcopy_store as BS
    logs = tmp_path
    _official(logs, PREV)
    monkeypatch.setattr(BS, "_BHAV_DIR", logs / "bhav")
    monkeypatch.setattr(BS, "_save_pkl", lambda: None)
    up = FakeUpstox()
    monkeypatch.setenv("QT_EOD_VENDOR_FAILOVER", "1")
    EF.acquire(logs, S, client=up)
    monkeypatch.delenv("QT_EOD_VENDOR_FAILOVER")
    assert BS._read_day(S) is None and BS._vendor_candidates([S]) == ([], [])     # off: official only
    monkeypatch.setenv("QT_EOD_VENDOR_FAILOVER", "1")
    assert BS._vendor_candidates([S]) == ([S], [S])                                # unknown to the store yet
    BS.reset_in_memory_store()
    BS._incremental_append([PREV, S])
    assert BS._store["S010"].loc[str(S), "close"] == pytest.approx(110.5) and BS._store_sessions == 2
    assert BS._vendor_candidates([S]) == ([S], [])                                 # applied.json matches
    up.live_day = NEXT
    EF.finalize_session(logs, S, NEXT, client=up, now=datetime(2025, 3, 5, 9, 25, tzinfo=IST))
    assert BS._vendor_candidates([S]) == ([S], [S])                                # changed: re-merge
    BS._incremental_append([S])
    assert BS._store["S010"].loc[str(S), "close"] == pytest.approx(110.0)
    assert BS._store_sessions == 2                                                  # replaced, not a new session
    assert BS._store["S010"]["deliv_per"].isna().iloc[-1]                          # unavailable, never zero
    BS.reset_in_memory_store()


def test_readiness_reports_the_level_and_a_vendor_latest_is_not_invalid(tmp_path, monkeypatch):
    from data import bhavcopy_runtime as RT, bhavcopy_store as BS
    monkeypatch.setenv("QT_EOD_VENDOR_FAILOVER", "1")
    monkeypatch.setattr(BS, "_dates_on_disk", lambda: [PREV])
    monkeypatch.setattr(EF, "accepted_vendor_sessions", lambda logs: {S: EF.PROVISIONAL})
    monkeypatch.setattr(BS, "_store", {"S000": object()})
    monkeypatch.setattr(BS, "_store_last_day", S)
    snap = RT._snapshot(BS)
    assert snap["session_integrity"] == "OK" and snap["latest_level"] == EF.PROVISIONAL and snap["confirmed"] is False
    assert snap["vendor_latest_date"] == S.isoformat() and snap["csv_latest_date"] == PREV.isoformat()
    fresh = RT.official_history_freshness(dict(snap, ready=True), now=datetime(2025, 3, 4, 20, 0),
                                          holidays=set(), require_store=False)
    assert fresh["level"] == EF.PROVISIONAL and fresh["confirmed"] is False and fresh["available_session"] == S.isoformat()


@pytest.mark.parametrize("level,scan_level,allowed,code", [
    ("VENDOR_PROVISIONAL", "", False, "PREVIOUS_CLOSE_UNCONFIRMED"),
    ("REJECTED", "", False, "PREVIOUS_CLOSE_UNCONFIRMED"),
    ("VENDOR_FINAL", "VENDOR_PROVISIONAL", False, "PRELIMINARY_RANKING"),
    ("VENDOR_FINAL", "VENDOR_FINAL", True, ""),
    ("OFFICIAL", "", True, ""),
    ("MISSING", "", True, ""),            # missing/stale history is the readiness gates' job, not this one
])
def test_new_entries_need_confirmed_closes(monkeypatch, level, scan_level, allowed, code):
    from data import bhavcopy_runtime as RT
    from product import paper_autopilot as PA
    monkeypatch.setattr(RT, "official_history_freshness", lambda **kw: {"level": level})
    gate = PA.previous_close_gate({"provenance": {"history_level": scan_level}})
    assert gate["entries_allowed"] is allowed and gate["reason"].startswith(code)


def test_written_vendor_file_keeps_both_closes_and_parses_in_the_store(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_EOD_VENDOR_FAILOVER", "1")
    _official(tmp_path, PREV)
    up = FakeUpstox()
    EF.acquire(tmp_path, S, client=up)
    up.live_day = NEXT
    EF.finalize_session(tmp_path, S, NEXT, client=up, now=datetime(2025, 3, 5, 9, 30, tzinfo=IST))
    header = (EF.vendor_dir(tmp_path) / "04032025.csv").read_text().splitlines()[0].split(",")
    assert header[-3:] == ["CLOSE_BASIS", "PROVISIONAL_CLOSE", "FINALIZED_AT"]
    dec = json.loads((EF.vendor_dir(tmp_path) / "04032025.decision.json").read_text())
    assert dec["level"] == EF.FINAL and dec["finalized"] == N and dec["still_provisional"] == 0


def test_outcome_settlement_and_learning_wait_for_confirmed_closes():
    from research.autonomy import jobs as J

    class Deps:
        def __init__(self, level):
            self.level, self.resolved = level, False

        def now_ist(self):
            return datetime(2025, 3, 4, 20, 0)

        def holidays(self):
            return set()

        def official_history(self):
            return {"current": True, "available_session": S.isoformat(), "level": self.level}

        def resolve_outcomes(self, session_date, failures):
            self.resolved = True
            return {}

    for level, blocked in (("VENDOR_PROVISIONAL", True), ("REJECTED", True)):
        deps = Deps(level)
        res = J.run_outcome_resolution(SimpleNamespace(deps=deps, active_failures=()))
        assert (res.status == J.JS.BLOCKED) is blocked and "confirmed closes" in res.summary and not deps.resolved


def test_unknown_or_stale_price_state_blocks_new_entries(monkeypatch):
    from data import bhavcopy_runtime as RT
    from product import paper_autopilot as PA

    def boom(**kw):
        raise OSError("runtime volume gone")
    monkeypatch.setattr(RT, "official_history_freshness", boom)
    g = PA.previous_close_gate({})
    assert not g["entries_allowed"] and g["level"] == "UNKNOWN"
    monkeypatch.setattr(RT, "official_history_freshness", lambda **kw: {
        "level": "OFFICIAL", "usable_for_scan": False, "available_session": "2025-03-03",
        "expected_latest_completed_session": "2025-03-05"})
    g = PA.previous_close_gate({})
    assert not g["entries_allowed"] and g["level"] == "STALE" and "2025-03-03 < 2025-03-05" in g["reason"]
    monkeypatch.setattr(RT, "official_history_freshness", lambda **kw: {"level": "OFFICIAL", "usable_for_scan": True})
    assert not PA.previous_close_gate({"provenance": {"history_level": "UNKNOWN"}})["entries_allowed"]


def test_confirmed_prices_queue_an_automatic_rescan_before_entries():
    from operations import market_ops as MO
    cls = next(v for v in vars(MO).values() if isinstance(v, type) and hasattr(v, "_rescan_on_confirmed"))
    calls = []
    fake = SimpleNamespace(store=SimpleNamespace(enqueue=lambda kind, **kw: calls.append((kind, kw)) or ({}, True)))
    assert cls._rescan_on_confirmed(fake, {"actions": [{"session": "2025-03-04", "outcome": "accepted VENDOR_PROVISIONAL"}]}) is False
    assert calls == []
    assert cls._rescan_on_confirmed(fake, {"actions": [{"session": "2025-03-04", "outcome": "accepted VENDOR_FINAL"}]}) is True
    kind, kw = calls[0]
    assert kind == MO.MARKET_SCAN and kw["deduplicate"] is True and kw["payload"]["reason"] == "CONFIRMED_PRICES_RESCAN"


class _Dying(FakeUpstox):
    """Raises after ``limit`` calls of ``kind`` (an interrupted acquisition or a power cut mid-pass)."""

    def __init__(self, kind, limit, exc=RuntimeError, **kw):
        super().__init__(**kw)
        self.kind, self.limit, self.exc, self.n = kind, limit, exc, 0

    def _tick(self, kind):
        if kind == self.kind:
            self.n += 1
            if self.n > self.limit:
                raise self.exc("connection lost")

    def quotes(self, keys, kind="quotes", interval=None):
        self._tick("quotes")
        return super().quotes(keys, kind, interval)

    def historical_candles(self, key, unit, n, to_date, from_date=None):
        self._tick("candles")
        return super().historical_candles(key, unit, n, to_date, from_date)


def test_interrupted_acquisition_leaves_only_an_attempt_and_a_later_pass_completes(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_EOD_VENDOR_FAILOVER", "1")
    _official(tmp_path, PREV)
    evening = datetime(2025, 3, 4, 18, 0, tzinfo=IST)
    out = EF.run_scheduled(tmp_path, now=evening, client=_Dying("quotes", 0), **_sessions_kw())
    assert out["actions"][0]["action"] == "error" and out["states"][S.isoformat()] == "MISSING"
    assert not (EF.vendor_dir(tmp_path) / "04032025.csv").exists()
    assert json.loads((EF.vendor_dir(tmp_path) / "attempts.json").read_text())[S.isoformat()]["n"] == 1
    out = EF.run_scheduled(tmp_path, now=evening + timedelta(minutes=16), client=FakeUpstox(), **_sessions_kw())
    assert out["states"][S.isoformat()] == EF.PROVISIONAL


def test_power_cut_mid_candle_repair_resumes_to_the_same_result(tmp_path, monkeypatch):
    _official(tmp_path, PREV)
    monkeypatch.setattr(EF, "CANDLE_WIRE_CAP", 10_000)
    with pytest.raises(KeyboardInterrupt):                          # the process dies after 230 requests
        EF.repair_from_candles(tmp_path, S, client=_Dying("candles", 230, exc=KeyboardInterrupt, candles_for={S}))
    partial = json.loads((EF.vendor_dir(tmp_path) / "04032025.candles.partial.json").read_text())
    assert len(partial["tried"]) == 200                             # the last checkpoint survived
    dec = EF.repair_from_candles(tmp_path, S, client=FakeUpstox(candles_for={S}))
    assert dec.accepted and dec.level == EF.FINAL and dec.present == N
    clean = tmp_path / "clean"
    clean.mkdir()
    _official(clean, PREV)
    ref = EF.repair_from_candles(clean, S, client=FakeUpstox(candles_for={S}))
    strip = lambda p: [line.rsplit(",", 1)[0] for line in p.read_text().splitlines()]   # FINALIZED_AT differs
    assert strip(EF.vendor_dir(tmp_path) / "04032025.csv") == strip(EF.vendor_dir(clean) / "04032025.csv")
    assert ref.present == dec.present


def test_a_damaged_decision_is_quarantined_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_EOD_VENDOR_FAILOVER", "1")
    _official(tmp_path, PREV)
    root = EF.vendor_dir(tmp_path)
    root.mkdir()
    (root / "04032025.decision.json").write_text('{"accepted": tr')     # torn by a power cut
    EF.acquire(tmp_path, S, client=FakeUpstox())
    kept = list((root / "quarantine").iterdir())
    assert len(kept) == 1 and kept[0].read_text() == '{"accepted": tr'
    assert EF.session_level(tmp_path, S) == EF.PROVISIONAL


def test_a_disconnected_volume_creates_nothing_and_is_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_EOD_VENDOR_FAILOVER", "1")
    gone = tmp_path / "Volumes" / "QuantTermStorage" / "runtime" / "logs"
    out = EF.run_scheduled(gone, now=datetime(2025, 3, 4, 18, 0, tzinfo=IST), client=FakeUpstox(), **_sessions_kw())
    assert any(a["action"] == "error" for a in out["actions"])
    assert not (tmp_path / "Volumes").exists()                          # no fallback directory, ever
    with pytest.raises(EF.StorageUnavailable):
        EF.write_session(gone, S, {}, EF.Decision(session=S.isoformat(), source="x", accepted=False, level=EF.PROVISIONAL))


def test_a_pickle_ending_on_an_accepted_vendor_day_loads_without_a_full_rebuild(tmp_path, monkeypatch):
    from data import bhavcopy_store as BS
    monkeypatch.setattr(BS, "_BHAV_DIR", tmp_path / "bhav")
    _official(tmp_path, PREV)
    monkeypatch.setenv("QT_EOD_VENDOR_FAILOVER", "1")
    EF.acquire(tmp_path, S, client=FakeUpstox())
    monkeypatch.setattr(BS, "_dates_on_disk", lambda: [PREV])
    assert BS._vendor_day_path(S) is not None                       # the check _load_pkl now also accepts
    monkeypatch.delenv("QT_EOD_VENDOR_FAILOVER")
    assert BS._vendor_day_path(S) is None                           # off: official archives only, as before


def test_a_due_finalization_is_queued_when_a_scan_finds_provisional_history(monkeypatch):
    from operations import market_ops as MO
    calls = []
    fake = SimpleNamespace(store=SimpleNamespace(enqueue=lambda kind, **kw: calls.append((kind, kw)) or ({}, True)))
    monkeypatch.setattr(EF, "finalization_due", lambda session, now=None, holidays=None: session == S)
    W = MO.MarketOperationsWorker
    assert W._queue_finalization_if_due(fake, {"level": "OFFICIAL", "available_session": S.isoformat()}) is False
    assert W._queue_finalization_if_due(fake, {"level": "VENDOR_PROVISIONAL", "available_session": NEXT.isoformat()}) is False
    assert W._queue_finalization_if_due(fake, {"level": "VENDOR_PROVISIONAL", "available_session": S.isoformat()}) is True
    assert calls[0][0] == MO.DATA_PREPARE and calls[0][1]["payload"]["reason"] == "VENDOR_FINALIZATION_DUE"


def test_finalization_is_due_from_0920_ist_of_the_next_session():
    fri, mon = date(2025, 3, 7), date(2025, 3, 10)
    assert not EF.finalization_due(fri, datetime(2025, 3, 8, 12, 0, tzinfo=IST), holidays=set())
    assert not EF.finalization_due(fri, datetime(2025, 3, 10, 9, 19, tzinfo=IST), holidays=set())
    assert EF.finalization_due(fri, datetime(2025, 3, 10, 9, 20, tzinfo=IST), holidays=set())


def test_candle_repair_abandons_a_permanently_failing_key_and_stops_on_systemic_errors(tmp_path):
    _official(tmp_path, PREV)

    class OneBad(FakeUpstox):
        def historical_candles(self, key, unit, n, to_date, from_date=None):
            if key.endswith("INE0000007"):
                raise RuntimeError("instrument not found")
            return super().historical_candles(key, unit, n, to_date, from_date)

    up = OneBad(candles_for={S})
    dec = None
    for _ in range(3):                                            # three passes: the bad key is tried three times
        dec = EF.repair_from_candles(tmp_path, S, client=up) or dec
    assert dec is not None and dec.accepted and dec.present == N - 1   # coverage shows the abandoned key

    class AllDown(FakeUpstox):
        def historical_candles(self, *a, **k):
            self.calls["candles"] += 1
            raise RuntimeError("HTTP 503")
    down = AllDown()
    other = date(2025, 3, 6)
    assert EF.repair_from_candles(tmp_path, other, client=down) is None
    assert down.calls["candles"] == 20                            # stopped after 20 consecutive errors



def test_finalize_reads_the_full_quote_bar_and_keeps_suspect_or_ca_names_provisional():
    """21 Dec 2026 real proof: the full quote has ohlc.ts, not live_ohlc; nothing was finalized before the fix."""
    master = {f"NSE_EQ|INE{i:07d}": {"symbol": f"S{i:03d}", "series": "EQ"} for i in range(3)}
    bars = {f"S{i:03d}": EF.Bar(f"S{i:03d}", "EQ", 100.0, 102.0, 98.0, 100.0, 1000) for i in range(3)}
    full = {k: {"ohlc": {"ts": _ts(NEXT, 9, 25)}, "prev_close_price": 100.2} for k in master}
    full["NSE_EQ|INE0000001"]["prev_close_price"] = 50.0                  # a 1:1 bonus base: suspect
    final, n = EF.finalize(bars, full, master, S, NEXT, exclude={"S002"})
    assert n == 1 and final["S000"].close == 100.2 and final["S000"].close_basis == "OFFICIAL"
    assert final["S001"].close_basis == "LAST_TRADE" and final["S002"].close_basis == "LAST_TRADE"


def test_morning_finalization_tops_up_untraded_names_from_candles_and_drops_ca_names(tmp_path, monkeypatch):
    """21 Dec 2026 real proof: 9 names had not traded at 09:23 and kept the whole session provisional."""
    monkeypatch.setenv("QT_EOD_VENDOR_FAILOVER", "1")
    _official(tmp_path, PREV)

    class Morning(FakeUpstox):
        def quotes(self, keys, kind="quotes", interval=None):
            out = super().quotes(keys, kind, interval)
            if kind == "quotes":
                for k in list(out.data)[:7]:                       # 7 names not traded yet: bar not dated today
                    out.data[k]["ohlc"]["ts"] = _ts(S)
            return out

    up = Morning(candles_for={S})
    EF.acquire(tmp_path, S, client=up)
    up.live_day = NEXT
    ca = tmp_path / "ca_events.json"
    ca.write_text(json.dumps([{"symbol": "S010", "ex_date": NEXT.isoformat(), "factor": 2.0}]))
    dec = EF.finalize_session(tmp_path, S, NEXT, client=up, now=datetime(2025, 3, 5, 9, 25, tzinfo=IST))
    assert dec.level == EF.FINAL and dec.still_provisional == 0
    assert up.calls["candles"] == 7                                   # only the untraded names, never the CA name
    rows = (EF.vendor_dir(tmp_path) / "04032025.csv").read_text()
    assert "\nS010," not in rows                                      # CA ex next session: dropped, not traded on
    assert "S010" in dec.ca_flagged
