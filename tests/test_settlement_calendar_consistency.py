"""Adaptive-learning settlement calendar (25 Dec 2026, owner requirement 2).

A missing trading day inside a 10-session horizon must never stretch the window or teach the learner; provisional
closes must never settle a window; vendor-final sessions after the last official archive must not stall learning;
windows into an unverified year stay pending (as on every verified-calendar path)."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from product.adaptive.service import MISSING_DATA, _withhold, bars_window, settlement_calendar, window_sessions
import research.intelligence.data.nse_calendar as CAL

H = CAL.load_holidays()


class Store:
    def __init__(self, official):
        self._d = [date.fromisoformat(x) for x in official]

    def _dates_on_disk(self):
        return list(self._d)


def sessions(a, b):
    out, d = [], date.fromisoformat(a)
    while d <= date.fromisoformat(b):
        if CAL.is_session(d, H):
            out.append(d.isoformat())
        d = date.fromordinal(d.toordinal() + 1)
    return out


def frame(days):
    idx = pd.to_datetime(days)
    v = np.linspace(100, 110, len(days))
    return pd.DataFrame({"open": v, "high": v * 1.01, "low": v * 0.99, "close": v}, index=idx)


NOV_DEC = sessions("2026-11-02", "2026-12-24")


def test_old_observed_calendar_would_stretch_over_a_missing_day():
    missing = "2026-12-09"
    observed = [d for d in NOV_DEC if d != missing]          # the whole market lost one session
    w = window_sessions(observed, "2026-12-01")
    assert missing not in w and w[-1] == NOV_DEC[NOV_DEC.index("2026-12-01") + 11]   # one session too far


def test_missing_trading_day_inside_the_horizon_is_missing_data_not_stretched():
    missing = "2026-12-09"
    official = [d for d in NOV_DEC if d != missing]
    cal, unconfirmed, diag = settlement_calendar(Store(official), today=date(2026, 12, 24),
                                                 level=lambda d: "MISSING")
    assert missing in cal and missing in unconfirmed                 # verified session kept in the calendar
    w = window_sessions(cal, "2026-12-01")
    assert missing in w and len(w) == 10 and w[-1] == NOV_DEC[NOV_DEC.index("2026-12-01") + 10]
    bars, status = bars_window(frame(official), "2026-12-01", w)
    assert bars is None and status == MISSING_DATA                   # the cohort teaches nothing for this name


def test_provisional_tail_waits_and_vendor_final_sessions_do_not_stall():
    official = sessions("2026-11-02", "2026-12-18")                  # official archives stop (nse_web refused)
    vendor = {"2026-12-21": "VENDOR_FINAL", "2026-12-22": "VENDOR_FINAL", "2026-12-23": "VENDOR_FINAL",
              "2026-12-24": "VENDOR_PROVISIONAL"}
    cal, unconfirmed, diag = settlement_calendar(Store(official), today=date(2026, 12, 24),
                                                 level=lambda d: vendor.get(d.isoformat(), "MISSING"))
    assert cal[-1] == "2026-12-23" and "2026-12-24" not in cal       # provisional tail excluded: waits
    assert diag["pending_tail"] == 1 and not unconfirmed
    assert window_sessions(cal, "2026-12-08") == sessions("2026-12-09", "2026-12-22")[:10]   # learning continues
    assert window_sessions(cal, "2026-12-10") is None                # would need the provisional 24 Dec


def test_old_unconfirmed_interior_session_is_withheld():
    official = [d for d in NOV_DEC if d != "2026-12-03"]
    level = lambda d: "VENDOR_PROVISIONAL" if d.isoformat() == "2026-12-03" else "MISSING"   # never finalised
    cal, unconfirmed, _ = settlement_calendar(Store(official + []), today=date(2026, 12, 24), level=level)
    assert "2026-12-03" in cal and unconfirmed == {"2026-12-03"}
    f = frame(NOV_DEC)                                               # the store HAS a provisional bar for 3 Dec
    bars, status = bars_window(_withhold(f, unconfirmed), "2026-12-01", window_sessions(cal, "2026-12-01"))
    assert status == MISSING_DATA                                    # provisional close never reaches the learner


def test_unverified_year_stays_pending():
    official = sessions("2026-11-02", "2026-12-24")
    cal, _, diag = settlement_calendar(Store(official), today=date(2027, 1, 15), level=lambda d: "VENDOR_FINAL")
    assert diag["first_uncovered_year"] == 2027 and cal[-1] <= "2026-12-31"
    assert window_sessions(cal, "2026-12-24") is None                # needs January 2027 sessions


def test_archives_starting_years_before_the_verified_year_do_not_empty_the_calendar():
    """Production archives start in 2019 while only 2026 is verified: the calendar must not be empty (25 Dec bug)."""
    early = ["2019-01-01", "2019-01-02", "2025-12-30", "2025-12-31"]
    official = early + sessions("2026-01-01", "2026-12-24")
    cal, unconfirmed, diag = settlement_calendar(Store(official), today=date(2026, 12, 24), level=lambda d: "MISSING")
    assert cal[:4] == early and cal[-1] == "2026-12-24" and not unconfirmed
    assert window_sessions(cal, "2026-12-08") == sessions("2026-12-09", "2026-12-22")[:10]
    assert window_sessions(cal, "2025-12-30") == ["2025-12-31"] + sessions("2026-01-01", "2026-01-20")[:9]


def test_recent_unconfirmed_session_waits_for_repair_instead_of_being_withheld():
    """Review M2/N-M3: within the vendor repair window (+1) the calendar waits; beyond it the session is withheld."""
    from product.adaptive.service import REPAIR_HORIZON
    official = sessions("2026-10-01", "2026-11-19")
    later = sessions("2026-11-23", "2026-12-24")
    lv = {"2026-11-20": "VENDOR_PROVISIONAL", **{d: "VENDOR_FINAL" for d in later[:REPAIR_HORIZON - 1]}}
    cal, unconfirmed, diag = settlement_calendar(Store(official), today=date(2026, 12, 24),
                                                 level=lambda d: lv.get(d.isoformat(), "MISSING"))
    assert cal[-1] == "2026-11-19" and not unconfirmed and diag["awaiting_repair"] == ["2026-11-20"]
    lv2 = {"2026-11-20": "VENDOR_PROVISIONAL", **{d: "VENDOR_FINAL" for d in later[:REPAIR_HORIZON + 2]}}
    cal2, unconfirmed2, _ = settlement_calendar(Store(official), today=date(2026, 12, 24),
                                                level=lambda d: lv2.get(d.isoformat(), "MISSING"))
    assert "2026-11-20" in unconfirmed2 and cal2[-1] == later[REPAIR_HORIZON + 1]   # past the window: withheld
    assert REPAIR_HORIZON >= 11                                      # matches eod_failover's 10-session repair window


def test_calendar_never_ends_on_a_withheld_session():
    official = sessions("2026-10-01", "2026-11-19")
    later = sessions("2026-11-20", "2026-12-24")
    lv = {d: "VENDOR_FINAL" for d in later[:5]}
    lv[later[5]] = "VENDOR_PROVISIONAL"                              # one old unconfirmed, then a long outage
    cal, unconfirmed, _ = settlement_calendar(Store(official), today=date(2026, 12, 24),
                                              level=lambda d: lv.get(d.isoformat(), "MISSING"))
    assert cal[-1] == later[4]


def test_vendor_final_counts_only_when_failover_is_on_and_the_store_merged_that_file(monkeypatch, tmp_path):
    """Review M1: the decision file alone does not prove the settling process holds final bars."""
    from product.adaptive import service as SV
    from data import eod_failover as EF
    d = date(2026, 12, 22)
    f = tmp_path / "f.csv"
    f.write_text("x")
    monkeypatch.setattr(EF, "session_level", lambda lg, day: "VENDOR_FINAL")
    monkeypatch.setattr(EF, "vendor_day_file", lambda lg, day: f)
    monkeypatch.setattr(EF, "_csv_sha", lambda p: "SHA_NOW")
    monkeypatch.delenv("QT_EOD_VENDOR_FAILOVER", raising=False)
    assert SV._confirmed_vendor_level(tmp_path)(d) == "UNCONFIRMED"          # failover off
    monkeypatch.setenv("QT_EOD_VENDOR_FAILOVER", "1")
    monkeypatch.setattr(EF, "applied", lambda lg: {d.isoformat(): {"level": "VENDOR_FINAL", "sha256": "SHA_OLD"}})
    assert SV._confirmed_vendor_level(tmp_path)(d) == "UNCONFIRMED"          # store merged an older file
    monkeypatch.setattr(EF, "applied", lambda lg: {d.isoformat(): {"level": "VENDOR_PROVISIONAL", "sha256": "SHA_NOW"}})
    assert SV._confirmed_vendor_level(tmp_path)(d) == "UNCONFIRMED"          # merged while still provisional
    monkeypatch.setattr(EF, "applied", lambda lg: {d.isoformat(): {"level": "VENDOR_FINAL", "sha256": "SHA_NOW"}})
    assert SV._confirmed_vendor_level(tmp_path)(d) == "VENDOR_FINAL"


def test_on_close_wiring_persists_why_cohorts_wait(monkeypatch, tmp_path):
    """Review m3/M3: on_close uses settlement_calendar + withholding and persists the status the desk reads."""
    from product.adaptive import service as SV
    official = sessions("2026-11-02", "2026-12-24")

    class S(Store):
        def get_ohlcv(self, sym, tradable_only=False):
            return None
    monkeypatch.setattr(SV, "_store", lambda: S(official))
    monkeypatch.setattr(SV, "root", lambda: tmp_path)
    monkeypatch.setattr(SV, "_confirmed_vendor_level", lambda logs=None, store=None: (lambda d: "MISSING"))
    import core.market_clock as MC
    monkeypatch.setattr(MC, "today_ist", lambda: date(2027, 1, 6))
    out = SV.on_close()
    assert out["calendar"]["first_uncovered_year"] == 2027
    st = SV.settlement_status(tmp_path)
    assert st and any("2027" in w for w in st["why_pending"])


def test_settlement_trusts_this_stores_merge_record_not_the_shared_one(monkeypatch, tmp_path):
    """Review N-M1: another process may have advanced applied.json; only what THIS store merged counts."""
    from product.adaptive import service as SV
    from data import eod_failover as EF
    d = date(2026, 12, 22)
    f = tmp_path / "f.csv"
    f.write_text("x")
    monkeypatch.setenv("QT_EOD_VENDOR_FAILOVER", "1")
    monkeypatch.setattr(EF, "session_level", lambda lg, day: "VENDOR_FINAL")
    monkeypatch.setattr(EF, "vendor_day_file", lambda lg, day: f)
    monkeypatch.setattr(EF, "_csv_sha", lambda p: "FINAL_SHA")
    monkeypatch.setattr(EF, "applied", lambda lg: {d.isoformat(): {"level": "VENDOR_FINAL", "sha256": "FINAL_SHA"}})

    class Stale:
        def vendor_merged_sha(self, day):
            return "PROVISIONAL_SHA"
    class Fresh:
        def vendor_merged_sha(self, day):
            return "FINAL_SHA"
    assert SV._confirmed_vendor_level(tmp_path, store=Stale())(d) == "UNCONFIRMED"
    assert SV._confirmed_vendor_level(tmp_path, store=Fresh())(d) == "VENDOR_FINAL"


def test_a_stale_store_re_merges_even_if_applied_json_says_current(monkeypatch, tmp_path):
    import data.bhavcopy_store as BS
    from data import eod_failover as EF
    d = date(2026, 12, 22)
    f = tmp_path / "f.csv"
    f.write_text("x")
    monkeypatch.setenv("QT_EOD_VENDOR_FAILOVER", "1")
    monkeypatch.setattr(EF, "vendor_days", lambda logs, cands: [d])
    monkeypatch.setattr(EF, "vendor_day_file", lambda logs, day: f)
    monkeypatch.setattr(EF, "_csv_sha", lambda p: "FINAL_SHA")
    monkeypatch.setattr(EF, "stale_applied_days", lambda logs, days: [])          # shared record: "current"
    monkeypatch.setattr(BS, "_VENDOR_MERGED", {d.isoformat(): "PROVISIONAL_SHA"})
    days, stale = BS._vendor_candidates([d])
    assert days == [d] and stale == [d]
    monkeypatch.setattr(BS, "_VENDOR_MERGED", {d.isoformat(): "FINAL_SHA"})
    assert BS._vendor_candidates([d])[1] == []


def test_an_empty_calendar_is_never_silent(monkeypatch, tmp_path):
    """Review N-M2."""
    from product.adaptive import service as SV
    monkeypatch.setattr(SV, "_store", lambda: Store([]))
    monkeypatch.setattr(SV, "root", lambda: tmp_path)
    out = SV.on_close()
    assert out["settled"] == 0
    st = SV.settlement_status(tmp_path)
    assert st and any(w.startswith("SETTLEMENT STALLED") for w in st["why_pending"])


def test_official_day_counts_only_when_this_store_holds_official_rows():
    """Review A-M1: an official archive landing for a day the store merged from the vendor is not yet confirmed."""
    official = sessions("2026-11-02", "2026-12-24")

    class Held(Store):
        def __init__(self, off, vendor_days):
            super().__init__(off)
            self.v = set(vendor_days)

        def vendor_merged_sha(self, d):
            return "VSHA" if d.isoformat() in self.v else None
    cal, _, diag = settlement_calendar(Held(official, {"2026-12-23"}), today=date(2026, 12, 24),
                                       level=lambda d: "MISSING")
    assert "2026-12-23" not in cal and cal[-1] == "2026-12-22"       # store still holds vendor rows: waits
    cal2, _, _ = settlement_calendar(Held(official, set()), today=date(2026, 12, 24), level=lambda d: "MISSING")
    assert cal2[-1] == "2026-12-24"                                  # re-merged from the archive: confirmed


def test_no_verified_year_stalls_instead_of_stretching(monkeypatch):
    """Review R4-M1: without any verified year the calendar STALLS (empty, reason recorded); an official-files-only
    calendar dropped vendor-served sessions (R4a) and not-yet-re-merged official days (R4b), stretching windows."""
    monkeypatch.setattr(CAL, "covered_years", lambda hol, manifest=None: set())
    official = sessions("2026-11-02", "2026-12-18") + sessions("2026-12-28", "2026-12-31")
    cal, unconfirmed, diag = settlement_calendar(Store(official), today=date(2026, 12, 31),
                                                 level=lambda d: "VENDOR_FINAL")
    assert cal == [] and not unconfirmed and diag["stalled"] is True
    assert "EXCHANGE_CALENDAR_UNAVAILABLE" in diag["reason"]

    class Held(Store):
        def vendor_merged_sha(self, d):
            return "sha-prov" if d.isoformat() == "2026-12-10" else None
    cal2, _, _ = settlement_calendar(Held(sessions("2026-11-02", "2026-12-24")), today=date(2026, 12, 24),
                                     level=lambda d: "MISSING")
    assert cal2 == []


def test_read_day_hashes_the_parsed_bytes_and_tags_the_source(monkeypatch, tmp_path):
    """Review A-m1: the recorded sha256 is of exactly the bytes that were parsed."""
    import hashlib
    import data.bhavcopy_store as BS
    d = date(2026, 12, 22)
    body = ("SYMBOL,SERIES,DATE1,PREV_CLOSE,OPEN_PRICE,HIGH_PRICE,LOW_PRICE,LAST_PRICE,CLOSE_PRICE,AVG_PRICE,TTL_TRD_QNTY,"
            "TURNOVER_LACS,NO_OF_TRADES,DELIV_QTY,DELIV_PER\nTEST,EQ,22-Dec-2026,10,10,11,9,10.5,10.5,10.2,100,1,5,,\n")
    vp = tmp_path / "vendor.csv"
    vp.write_text(body)
    monkeypatch.setattr(BS, "_day_path", lambda day: tmp_path / "absent.csv")
    monkeypatch.setattr(BS, "_vendor_day_path", lambda day: vp)
    f = BS._read_day(d)
    assert f is not None and f.attrs["qt_source"] == "vendor"
    assert f.attrs["qt_sha256"] == hashlib.sha256(body.encode()).hexdigest()
    off = tmp_path / "official.csv"
    off.write_text(body)
    monkeypatch.setattr(BS, "_day_path", lambda day: off)
    g = BS._read_day(d)
    assert g.attrs["qt_source"] == "official" and g.attrs["qt_sha256"] is None


def test_a_trailing_wait_states_its_reason(tmp_path):
    """Review A-m2."""
    from product.adaptive import service as SV
    SV._record_settlement_status(tmp_path, {"settled": 0}, {"pending_tail": 3, "awaiting_repair": []})
    assert any("trailing session" in w for w in SV.settlement_status(tmp_path)["why_pending"])
