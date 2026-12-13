"""The fixture lane cannot go stale inside one Product Acceptance run (T6 known item, 12 Dec 2026).

The independent review listed "fixture lane can go stale if a run straddles the next
session's pre-open deadline" as a flake risk. The generator writes history up to the
calendar's completed session at generation time. The scan gate (operations/market_ops.py
``_history_ready``) needs ``usable_for_scan``, not exact currency: after a session closes,
the previous session stays usable until the NEXT session's pre-open deadline. So history
written at any instant stays usable for at least 15:30 -> 09:00 next session (17.5 h),
far beyond the acceptance job's timeout. These tests pin both halves of that argument
on the real bundled holiday calendar, so a change to either one fails here first.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import re

from data.bhavcopy_runtime import official_history_freshness
from research.intelligence.data.nse_calendar import load_holidays, publication_window

ROOT = Path(__file__).resolve().parents[1]
BOUND = timedelta(hours=17, minutes=30)          # NSE close 15:30 -> next session pre-open deadline 09:00


def _generated_at(t0: datetime, holidays: set) -> dict:
    """What scripts/acceptance_fixture_history.py writes at t0 (its default --last)."""
    last = publication_window(t0, holidays)["completed_session"]
    return {"latest_date": last.isoformat(), "sessions": 520, "ready": True}


def _instants(holidays: set):
    start = datetime(2026, 10, 12)                 # seven weeks: covers 2026-10-20, 11-10, 11-24 holidays
    for step in range(0, 7 * 7 * 24 * 4):          # every 15 minutes
        yield start + timedelta(minutes=15 * step)


def _acceptance_timeout() -> timedelta:
    """timeout-minutes of the fixture job (text match: PyYAML is not a declared dependency)."""
    text = (ROOT / ".github" / "workflows" / "product-acceptance.yml").read_text(encoding="utf-8")
    job = re.search(r"^  product-acceptance:\n(.*?)(?=^  [A-Za-z0-9_-]+:\n|\Z)", text, re.M | re.S)
    assert job, "product-acceptance job not found: update this test"
    minutes = re.search(r"^    timeout-minutes:\s*(\d+)\s*$", job.group(1), re.M)
    assert minutes, "product-acceptance job has no timeout-minutes: the staleness bound is unenforced"
    return timedelta(minutes=int(minutes.group(1)))


def test_fixture_history_stays_usable_for_the_whole_acceptance_job():
    holidays = load_holidays()
    timeout = _acceptance_timeout()
    assert timeout < BOUND, f"acceptance job timeout {timeout} reaches the staleness bound {BOUND}"
    for t0 in _instants(holidays):
        hist = _generated_at(t0, holidays)
        for later in (t0 + timeout, t0 + BOUND - timedelta(minutes=1)):
            f = official_history_freshness(hist, now=later, holidays=holidays, load_cache=False)
            assert f["usable_for_scan"] is True, (t0, later, f["reason_code"])


def test_the_bound_is_tight_so_the_check_above_is_not_vacuous():
    """Negative control: history generated just before a close is stale once the next session's
    pre-open deadline passes, so freshness really does expire and the test above can fail."""
    holidays = load_holidays()
    t0 = datetime(2026, 12, 10, 15, 29)          # Thursday, before close: completed = Wednesday
    hist = _generated_at(t0, holidays)
    assert hist["latest_date"] == "2026-12-09"
    just_before = official_history_freshness(hist, now=datetime(2026, 12, 11, 8, 59), holidays=holidays,
                                             load_cache=False)
    after = official_history_freshness(hist, now=datetime(2026, 12, 11, 9, 0), holidays=holidays, load_cache=False)
    assert just_before["usable_for_scan"] is True and just_before["reason_code"] == "HISTORY_PUBLICATION_PENDING"
    assert after["usable_for_scan"] is False and after["reason_code"] == "HISTORY_STALE"
