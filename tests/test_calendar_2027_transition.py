"""2027 windows: PENDING while the year is unverified, then exactly one correct window once a verified entry exists.

The 2027 holiday list below is a TEST-ONLY SYNTHETIC list (not NSE's): it only exercises the transition mechanics.
Owner item 4, 25 Dec 2026."""
from __future__ import annotations

from datetime import date

import research.intelligence.data.nse_calendar as CAL
from product.adaptive.service import window_sessions

H2026 = CAL.load_holidays()
SYNTH_2027 = {"2027-01-26", "2027-03-22"}          # synthetic weekday holidays (test only)


def _manifest_with_2027():
    m = CAL.load_manifest()
    count, digest = CAL.weekday_holiday_digest(SYNTH_2027, 2027)
    years = dict(m["years"])
    years["2027"] = {"status": CAL.VERIFIED_COMPLETE, "weekday_holidays": count, "weekday_holidays_sha256": digest,
                     "source": "TEST-ONLY synthetic", "retrieved_at": "2026-12-25T00:00:00+00:00"}
    return {**m, "years": years}


def test_window_into_2027_is_pending_without_a_verified_year():
    assert CAL.forward_sessions(date(2026, 12, 24), 10, H2026) is None
    assert CAL.calendar_gap(date(2026, 12, 24), date(2027, 1, 8), H2026) == "EXCHANGE_CALENDAR_NOT_COVERED:2027"


def test_window_settles_once_the_year_is_verified(monkeypatch):
    manifest = _manifest_with_2027()
    monkeypatch.setattr(CAL, "load_manifest", lambda path=None: manifest)
    hol = set(H2026) | SYNTH_2027
    w = CAL.forward_sessions(date(2026, 12, 24), 10, hol)
    assert w is not None and len(w) == 10
    assert w[0] == date(2026, 12, 28)                                    # 25 Dec holiday, 26/27 weekend
    assert all(d.weekday() < 5 and d.isoformat() not in hol for d in w)
    assert w == CAL.forward_sessions(date(2026, 12, 24), 10, hol)        # deterministic: one window, not two
    # a holiday list that does not match the verified digest is still not coverage
    assert CAL.forward_sessions(date(2026, 12, 24), 10, set(H2026) | {"2027-01-26"}) is None


def test_adaptive_settlement_uses_observed_sessions_across_the_year_boundary():
    observed = ["2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31",
                "2027-01-01", "2027-01-04", "2027-01-05", "2027-01-06", "2027-01-07", "2027-01-08"]
    assert window_sessions(observed[:9], "2026-12-24") is None           # not all ten sessions have happened
    w = window_sessions(observed, "2026-12-24")
    assert w == observed[2:12] and len(w) == 10
