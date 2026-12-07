# Zerodha Kite web login: /api/kite/login redirect + /api/kite/callback failure paths + regression
import os
from pathlib import Path

import pytest
import requests

BASE_URL = os.environ.get("REACT_APP_BACKEND_URL").rstrip("/")
ENV_PATH = Path("/app/.env")


def _env_has_access_token() -> bool:
    if not ENV_PATH.exists():
        return False
    return any(l.strip().startswith("KITE_ACCESS_TOKEN=") for l in ENV_PATH.read_text().splitlines())


@pytest.fixture
def s():
    return requests.Session()


# Kite login redirect
def test_kite_login_redirect(s):
    r = s.get(f"{BASE_URL}/api/kite/login", allow_redirects=False, timeout=30)
    assert r.status_code == 307
    loc = r.headers.get("location", "")
    assert loc.startswith("https://kite.zerodha.com/connect/login?api_key=")
    key = loc.split("api_key=", 1)[1].split("&", 1)[0]
    assert len(key) > 0  # present; never printed


# Callback: cancelled status
def test_callback_cancelled(s):
    before = _env_has_access_token()
    r = s.get(f"{BASE_URL}/api/kite/callback", params={"status": "cancelled", "request_token": "x"},
              allow_redirects=False, timeout=30)
    assert r.status_code == 303
    assert r.headers.get("location") == "/?kite=login_failed"
    assert _env_has_access_token() == before


# Callback: missing token
def test_callback_missing_token(s):
    r = s.get(f"{BASE_URL}/api/kite/callback", params={"status": "success"}, allow_redirects=False, timeout=30)
    assert r.status_code == 303
    assert r.headers.get("location") == "/?kite=login_failed"


# Callback: bogus token rejected by Kite
def test_callback_bogus_token(s):
    before = _env_has_access_token()
    r = s.get(f"{BASE_URL}/api/kite/callback", params={"status": "success", "request_token": "bogus"},
              allow_redirects=False, timeout=60)
    assert r.status_code == 303
    assert r.headers.get("location") == "/?kite=exchange_failed"
    assert _env_has_access_token() == before
    # backend still alive
    assert s.get(f"{BASE_URL}/api/research-lab", timeout=60).status_code == 200


# Regression: live trading stays locked
def test_evolution_lab_live_locked(s):
    r = s.get(f"{BASE_URL}/api/evolution-lab", timeout=90)
    assert r.status_code == 200
    assert r.json().get("live_locked") is True


# Regression: source permissions
def test_source_permissions(s):
    r = s.get(f"{BASE_URL}/api/source-permissions", timeout=60)
    assert r.status_code == 200
    d = r.json()
    assert isinstance(d["sources"], list) and len(d["sources"]) > 0
