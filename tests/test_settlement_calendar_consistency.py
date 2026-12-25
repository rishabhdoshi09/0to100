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
