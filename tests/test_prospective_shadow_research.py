"""Research candidates: registered before data, never imputed, features as observed, full honest tracking."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from research.prospective import shadow_research as R
from research.sources import upstox_fundamentals as F
from tests.test_prospective_shadow_upstox import EVENING, _collector, _freeze, _outcome

IST = timezone(timedelta(hours=5, minutes=30))


def _ratios(intel, isin, pe, roce, at):
    st = F.SnapshotStore(intel / "fundamentals")
    st.put(F.series_id(isin, "key-ratios", {}), isin, "key-ratios", {},
           [{"name": "P/E", "company_value": str(pe)}, {"name": "ROCE", "company_value": f"{roce}%"}], {}, at)


def test_price_candidate_predicts_and_fundamental_candidates_wait_for_their_data(tmp_path):
    c = _collector(tmp_path)
    _freeze(c, "2026-12-01")
    rep = R.run(c, tmp_path / "ledger", now=EVENING("2026-12-01"))
    st = rep["statuses"]["2026-12-01"]
    assert st["R2_residual_momentum"] == "PREDICTED"
    assert all(st[k] == "FEATURES_UNAVAILABLE" for k in st if k != "R2_residual_momentum")
    p = json.loads((tmp_path / "ledger" / "predictions" / "2026-12-01.json").read_text())
    assert len(p["models"]["R2_residual_momentum"]["book"]) == R.TOP_K and p["spec_sha256"] == R.spec_sha256()
    assert R.run(c, tmp_path / "ledger", now=EVENING("2026-12-01"))["already"] == ["2026-12-01"]


def test_ratios_observed_after_the_freeze_are_invisible(tmp_path):
    c = _collector(tmp_path)
    _freeze(c, "2026-12-01")
    intel = tmp_path / "intel"
    early, late = EVENING("2026-11-30"), EVENING("2026-12-02")
    for i in range(40):
        _ratios(intel, f"INE{i:03d}A01011", 10 + i, 5 + i, late)          # all observed AFTER the freeze
    p = R.predict(json.loads((c / "freezes" / "2026-12-01.json").read_text()), "x", now=EVENING("2026-12-01"),
                  as_of=EVENING("2026-12-01"), intel_root=intel, outcomes_present=[])
    assert p["models"]["R1_value_profitability"]["status"] == "FEATURES_UNAVAILABLE"
    for i in range(40):
        _ratios(intel, f"INE{i:03d}A01011", 10 + i, 5 + i, early)
    p = R.predict(json.loads((c / "freezes" / "2026-12-01.json").read_text()), "x", now=EVENING("2026-12-01"),
                  as_of=EVENING("2026-12-01"), intel_root=intel, outcomes_present=[])
    assert p["models"]["R1_value_profitability"]["status"] == "PREDICTED"


def _history(c, ledger, weeks, sign):
    from datetime import date
    s = date(2026, 12, 1)
    sessions = [s + timedelta(days=21 * k) for k in range(weeks)]       # non-overlapping 20-session windows
    for d in sessions:
        _freeze(c, str(d))
    for d in sessions:
        R.run(c, ledger, now=EVENING(str(d)))
    for d in sessions:
        window = [str(d + timedelta(days=j)) for j in range(1, 21)]
        _outcome(c, str(d), 20, window, {f"INE{i:03d}A01011": sign * (i - 20) / 1000 for i in range(40)})
    return sessions


def test_candidates_are_rejected_or_advanced_by_their_registered_rules(tmp_path):
    c = _collector(tmp_path)
    _history(c, tmp_path / "ledger", 14, sign=-1)        # top residual-momentum names do worst every time
    ev = R.evaluate(c, tmp_path / "ledger")["candidates"]["R2_residual_momentum"]
    assert ev["status"] == "REJECTED" and len(ev["formations"]) >= 12
    assert all(k in R.evaluate(c, tmp_path / "ledger")["candidates"] for k in R.SPEC["candidates"])


def test_rehearsal_roots_are_never_evidence(tmp_path):
    c = _collector(tmp_path)
    cfg = json.loads((c / "CONFIG.json").read_text())
    cfg["ephemeral_test"] = True
    (c / "CONFIG.json").write_text(json.dumps(cfg))
    _history(c, tmp_path / "ledger", 6, sign=1)
    ev = R.evaluate(c, tmp_path / "ledger")
    assert ev["rehearsal"] and ev["candidates"]["R2_residual_momentum"]["formations"] == []
