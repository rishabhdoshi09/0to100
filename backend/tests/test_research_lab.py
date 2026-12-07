# QuantTerm research-lab (iteration 2): pre-registered studies, reserve boundary, TOM shadow ledger, controls origin fix.
import json
import os
import re

import pytest
import requests

BASE_URL = os.environ.get("REACT_APP_BACKEND_URL").rstrip("/")
PREVIEW_ORIGIN = os.environ.get("QT_PREVIEW_ORIGIN", BASE_URL).rstrip("/")
RESERVE = "2025-11-01"
DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})")


@pytest.fixture(scope="module")
def lab():
    r = requests.get(f"{BASE_URL}/api/research-lab", timeout=60)
    assert r.status_code == 200
    return r.json()


def _study(lab, sid):
    return next(s for s in lab["studies"] if s["id"] == sid)


# Research lab: study list and provenance
def test_studies_present(lab):
    assert [s["id"] for s in lab["studies"]] == ["H-TS-01", "H-SR-01", "H-TOM-01"]
    for s in lab["studies"]:
        assert isinstance(s.get("run_utc"), str) and s["run_utc"].startswith("2026-")
        assert s["evidence_class"] == "HISTORICAL_RESEARCH"


# H-TS-01 trend exposure: honest FAIL for all lookbacks
def test_h_ts_01_all_fail(lab):
    v = _study(lab, "H-TS-01")["primary_nifty500"]["variants"]
    assert set(v) == {"100", "150", "200"}
    assert all(v[k]["status"] == "FAIL" for k in v)


# H-SR-01 sector rotation: honest FAIL for all lookbacks
def test_h_sr_01_all_fail(lab):
    v = _study(lab, "H-SR-01")["variants"]
    assert set(v) == {"3", "6", "12"}
    assert all(v[k]["status"] == "FAIL" for k in v)


# H-TOM-01 turn-of-month: PASS with dev + holdout
def test_h_tom_01_pass(lab):
    p = _study(lab, "H-TOM-01")["primary_nifty50"]
    assert p["status"] == "PASS"
    assert isinstance(p["dev"], dict) and p["dev"]["windows"] > 0
    assert isinstance(p["holdout"], dict) and p["holdout"]["windows"] > 0
    assert p["dev"]["last"] < p["holdout"]["first"]


# Reserve boundary: no study date on/after 2025-11-01
def test_reserve_boundary(lab):
    studies = [{k: v for k, v in s.items() if k != "run_utc"} for s in lab["studies"]]
    dates = DATE_RE.findall(json.dumps(studies))
    assert dates, "expected coverage dates"
    late = sorted({d for d in dates if d >= RESERVE})
    assert not late, f"dates past reserve boundary: {late}"


# Shadow ledger: forward-only evidence, TOM-2027-01 registered, nothing settled
def test_shadow_ledger(lab):
    sh = lab["shadow"]
    assert sh["evidence_class"] == "SHADOW_FORWARD"
    w = next(x for x in sh["registered"] if x["window_id"] == "TOM-2027-01")
    assert w["entry_date"] == "2026-12-30" and w["exit_date"] == "2027-01-05"
    assert w["registered_utc"][:10] < w["entry_date"]
    ids = [x["window_id"] for x in sh["registered"]]
    assert len(ids) == len(set(ids)), "duplicate registered windows"
    assert sh["n_settled"] == 0 and sh["settled"] == []
    assert sh["claim"] == "none until at least 24 settled windows"


# Regression: source permissions enforced, upstox allowed
def test_source_permissions_upstox_allowed():
    d = requests.get(f"{BASE_URL}/api/source-permissions", timeout=30).json()
    row = next(x for x in d["sources"] if x["source_id"] == "upstox_api")
    assert row["automation_allowed"] is True
    assert d["guard"].get("installed") is True


# Regression: controls from preview origin are no longer refused as cross-site
def test_scan_control_accepted_from_preview_origin():
    r = requests.post(f"{BASE_URL}/api/controls/RUN_SCAN_NOW",
                      headers={"Origin": PREVIEW_ORIGIN, "Sec-Fetch-Site": "same-origin"}, timeout=60)
    assert r.status_code != 403, r.text[:300]
    assert r.status_code in (200, 202), r.text[:300]
    assert r.json().get("accepted") is True


# Security: foreign origin is still refused
def test_foreign_origin_still_refused():
    r = requests.post(f"{BASE_URL}/api/controls/RUN_SCAN_NOW",
                      headers={"Origin": "https://evil.example.com", "Sec-Fetch-Site": "cross-site"}, timeout=30)
    assert r.status_code == 403
    assert "CROSS_SITE_MUTATION" in r.text
