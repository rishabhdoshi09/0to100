"""As-observed fundamentals snapshots: revisions tracked, nothing overwritten, bounded. Synthetic values only."""
from __future__ import annotations

import subprocess
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from data import upstox_client as U
from research.sources import upstox_fundamentals as F

T0 = datetime(2026, 12, 1, 18, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))


def _q(rev_q1=10.0, extra=False):
    hist = [{"period": "Jun 2026", "value": rev_q1}, {"period": "Sep 2026", "value": 12.0}]
    if extra:
        hist.insert(0, {"period": "Dec 2026", "value": 13.0})
    return {"type": "consolidated", "time_period": "quarterly", "income_statement": [{"category": "revenue",
                                                                                      "history": hist}]}


class Fake:
    def __init__(self, payloads):
        self.payloads, self.calls = payloads, []

    def fundamentals(self, isin, kind, **params):
        self.calls.append((isin, kind))
        data = self.payloads.get((isin, kind), [])
        return U.Response(data() if callable(data) else data, {"source_id": "upstox_api"})


def test_revisions_are_classified_per_period_and_never_overwritten(tmp_path):
    st = F.SnapshotStore(tmp_path / "s")
    sid = F.series_id("INE001A01011", "income-statement", {"time_period": "quarterly"})
    assert st.put(sid, "INE001A01011", "income-statement", {}, _q(), {}, T0)["change"] == "FIRST"
    assert st.put(sid, "INE001A01011", "income-statement", {}, _q(), {}, T0)["change"] == "SAME"
    assert st.put(sid, "INE001A01011", "income-statement", {}, _q(extra=True), {}, T0)["change"] == "NEW_PERIOD"
    rec = st.put(sid, "INE001A01011", "income-statement", {}, _q(rev_q1=9.5, extra=True), {}, T0)
    assert rec["change"] == "RESTATED" and rec["restated_periods"] == ["Jun 2026"]
    assert len(st.observations()) == 4 and len(list((tmp_path / "s" / "raw").glob("*.json.gz"))) == 3
    ratios = F.series_id("INE001A01011", "key-ratios", {})
    assert st.put(ratios, "INE001A01011", "key-ratios", {}, [{"name": "P/E", "company_value": "20"}], {}, T0)[
        "change"] == "FIRST"
    assert st.put(ratios, "INE001A01011", "key-ratios", {}, [{"name": "P/E", "company_value": "21"}], {}, T0)[
        "change"] == "CHANGED"


def test_runs_are_bounded_by_budget_day_cap_and_cadence(tmp_path):
    isins = [f"INE{i:03d}A01011" for i in range(100)]
    fake = Fake({})
    rep = F.run(tmp_path / "s", fake, isins, budget=1000, now=T0)
    assert rep["allowed"] == F.MAX_PER_RUN and len(fake.calls) == F.MAX_PER_RUN
    assert all(k == "income-statement" for _, k in fake.calls[:100])          # priority: quarterly first
    rep2 = F.run(tmp_path / "s", fake, isins, budget=1000, now=T0 + timedelta(hours=1))
    assert rep2["allowed"] == F.MAX_PER_DAY - F.MAX_PER_RUN                    # the day cap
    rep3 = F.run(tmp_path / "s", fake, isins, budget=1000, now=T0 + timedelta(days=1))
    assert ("INE000A01011", "income-statement") not in fake.calls[F.MAX_PER_DAY:]   # weekly cadence holds


def test_store_refuses_a_checkout(tmp_path):
    repo = tmp_path / "checkout"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    with pytest.raises(ValueError, match="checkout"):
        F.SnapshotStore(repo / "fund")


def test_f03_fundamentals_are_invisible_until_response_completion(tmp_path):
    from research.learning.features import fundamental_features
    isin = "INE001A01011"
    completed = T0 + timedelta(minutes=10)

    class Delayed:
        def fundamentals(self, *args, **kwargs):
            return U.Response(_q(), {"completed_at": completed.isoformat()})

    F.run(tmp_path, Delayed(), [isin], budget=1, now=T0)
    features = fundamental_features(tmp_path, [isin], T0 + timedelta(minutes=5))
    # not observed by as_of (completed later): not a "0", but not-yet-available (P1 information states)
    assert pd.isna(features.loc[isin, "results_seen_5d"])
    assert features.attrs["states"].loc[isin, "results_seen_5d"] == "NOT_YET_AVAILABLE"
