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
    """Review M2: one late name keeps a session provisional; within the repair horizon the calendar waits."""
    official = sessions("2026-11-02", "2026-12-18")
    lv = {"2026-12-21": "VENDOR_PROVISIONAL", "2026-12-22": "VENDOR_FINAL", "2026-12-23": "VENDOR_FINAL"}
    cal, unconfirmed, diag = settlement_calendar(Store(official), today=date(2026, 12, 23),
                                                 level=lambda d: lv.get(d.isoformat(), "MISSING"))
    assert cal[-1] == "2026-12-18" and "2026-12-21" not in unconfirmed and diag["awaiting_repair"] == ["2026-12-21"]
    later = dict(lv, **{"2026-12-24": "VENDOR_FINAL", "2026-12-28": "VENDOR_FINAL", "2026-12-29": "VENDOR_FINAL"})
    cal2, unconfirmed2, _ = settlement_calendar(Store(official), today=date(2026, 12, 29),
                                                level=lambda d: later.get(d.isoformat(), "MISSING"))
    assert "2026-12-21" in unconfirmed2 and cal2[-1] == "2026-12-29"    # past the horizon: a permanent gap, withheld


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
    monkeypatch.setattr(SV, "_confirmed_vendor_level", lambda logs=None: (lambda d: "MISSING"))
    import core.market_clock as MC
    monkeypatch.setattr(MC, "today_ist", lambda: date(2027, 1, 6))
    out = SV.on_close()
    assert out["calendar"]["first_uncovered_year"] == 2027
    st = SV.settlement_status(tmp_path)
    assert st and any("2027" in w for w in st["why_pending"])
