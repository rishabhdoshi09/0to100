# QuantTerm preview regression: honest DEGRADED state, source-permission egress guard, live lock, no fabricated BUYs.
import json
import os
import time

import pytest
import requests

BASE_URL = os.environ.get("REACT_APP_BACKEND_URL").rstrip("/")


@pytest.fixture(scope="module")
def s():
    return requests.Session()


# Health: lifecycle DEGRADED with reasons, not a crash
def test_health_degraded(s):
    r = s.get(f"{BASE_URL}/api/health", timeout=15)
    assert r.status_code == 200
    d = r.json()
    assert d["lifecycle"] == "DEGRADED"
    assert isinstance(d["reasons"], list) and d["reasons"]
    assert any("HISTORY" in x for x in d["reasons"])


# Source permissions: guard installed, curl_cffi guarded, nse_web blocked
def test_source_permissions(s):
    r = s.get(f"{BASE_URL}/api/source-permissions", timeout=15)
    assert r.status_code == 200
    d = r.json()
    g = d["guard"]
    assert g["installed"] is True
    assert g["curl_cffi_guarded"] is True
    assert g["blocked_requests"].get("nse_web", 0) > 0
    src = {x["source_id"]: x for x in d["sources"]}
    for sid in ("nse_web", "yahoo_finance"):
        assert src[sid]["automation_allowed"] is False
    for sid in ("kite_api", "upstox_api", "telegram_bot"):
        assert src[sid]["automation_allowed"] is True
    assert isinstance(d["capabilities"], list) and d["capabilities"]


# Evolution lab: live locked
def test_evolution_lab_live_locked(s):
    r = s.get(f"{BASE_URL}/api/evolution-lab", timeout=15)
    assert r.status_code == 200
    d = r.json()
    assert d["live_locked"] is True
    assert d.get("live_execution_authorized") is False


# Paper autopilot + dashboard respond fast (<1s server-side target; allow ingress slack)
@pytest.mark.parametrize("ep", ["paper-autopilot", "dashboard"])
def test_fast_endpoints(s, ep):
    t = time.time()
    r = s.get(f"{BASE_URL}/api/{ep}", timeout=15)
    el = time.time() - t
    assert r.status_code == 200
    assert el < 1.5, f"{ep} took {el:.2f}s"


def test_paper_autopilot_live_disabled(s):
    d = s.get(f"{BASE_URL}/api/paper-autopilot", timeout=15).json()
    assert d["live_readiness"]["live_enabled"] is False


# No fabricated BUY/ENTER recommendations while data unavailable
@pytest.mark.parametrize("ep", ["recommendations-workspace", "radar-home", "dashboard", "paper-autopilot"])
def test_no_fabricated_buy(s, ep):
    r = s.get(f"{BASE_URL}/api/{ep}", timeout=15)
    assert r.status_code == 200
    txt = json.dumps(r.json())
    for tok in ('"BUY"', '"ENTER"', '"STRONG_BUY"'):
        assert tok not in txt, f"{ep} contains {tok}"


def test_recommendations_empty(s):
    d = s.get(f"{BASE_URL}/api/recommendations-workspace", timeout=15).json()
    e = d["ensemble"]
    assert e["high_conviction_count"] == 0 and e["good_setup_count"] == 0
    assert e["empty_high_conviction"] is True


def test_radar_home_unavailable(s):
    d = s.get(f"{BASE_URL}/api/radar-home", timeout=15).json()
    assert d["market_health"] == "Unavailable"
    assert d["best_of_best"] == []
    assert d["vix"] is None
