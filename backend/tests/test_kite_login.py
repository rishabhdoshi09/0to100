# Zerodha Kite web login: state-bound single-use correlation (/api/kite/login + /api/kite/callback) + regression
import os
from pathlib import Path
from urllib.parse import unquote

import pytest
import requests

BASE_URL = os.environ.get("REACT_APP_BACKEND_URL").rstrip("/")
ENV_PATH = Path("/app/.env")


def _env_token_line():
    if not ENV_PATH.exists():
        return None
    for l in ENV_PATH.read_text().splitlines():
        if l.strip().startswith("KITE_ACCESS_TOKEN="):
            return l.strip()
    return None


@pytest.fixture
def s():
    return requests.Session()


def _start_login(s):
    r = s.get(f"{BASE_URL}/api/kite/login", allow_redirects=False, timeout=30)
    assert r.status_code == 307
    loc = r.headers.get("location", "")
    assert "redirect_params=state%3D" in loc
    state = unquote(loc.split("redirect_params=", 1)[1].split("&", 1)[0]).split("state=", 1)[1]
    return r, state


def _cb(s, **params):
    return s.get(f"{BASE_URL}/api/kite/callback", params=params, allow_redirects=False, timeout=60)


# Login redirect: state param + secure cookie
def test_kite_login_redirect_state_and_cookie(s):
    r, state = _start_login(s)
    assert r.headers["location"].startswith("https://kite.zerodha.com/connect/login?api_key=")
    assert len(state) >= 20
    sc = r.headers.get("set-cookie", "")
    low = sc.lower()
    assert "qt_kite_state=" in sc
    ours = low.split("qt_kite_state=", 1)[1].split(",", 1)[0]
    assert "httponly" in ours and "secure" in ours and "path=/api/kite" in ours
    # backend emits SameSite=lax; the preview ingress rewrites it to SameSite=None; Partitioned
    assert "samesite=lax" in ours or "samesite=none" in ours
    assert s.cookies.get("qt_kite_state") == state


# Callback: no state
def test_callback_no_state(s):
    r = _cb(s, status="success", request_token="x")
    assert r.status_code == 303 and r.headers["location"] == "/?kite=state_invalid"


# Callback: state without cookie
def test_callback_state_without_cookie(s):
    _, state = _start_login(s)
    r = requests.get(f"{BASE_URL}/api/kite/callback", params={"status": "success", "request_token": "x", "state": state},
                     allow_redirects=False, timeout=60)
    assert r.status_code == 303 and r.headers["location"] == "/?kite=state_invalid"


# Callback: mismatched cookie
def test_callback_state_cookie_mismatch(s):
    _, state = _start_login(s)
    r = requests.get(f"{BASE_URL}/api/kite/callback", params={"status": "success", "request_token": "x", "state": state},
                     cookies={"qt_kite_state": "other"}, allow_redirects=False, timeout=60)
    assert r.headers["location"] == "/?kite=state_invalid"


# Callback: cancelled with valid state, then replay
def test_callback_cancelled_then_replay(s):
    before = _env_token_line()
    _, state = _start_login(s)
    r = _cb(s, status="cancelled", request_token="x", state=state)
    assert r.status_code == 303 and r.headers["location"] == "/?kite=login_failed"
    r2 = _cb(s, status="cancelled", request_token="x", state=state)
    assert r2.headers["location"] == "/?kite=state_invalid"
    r3 = _cb(s, status="success", request_token="bogus", state=state)
    assert r3.headers["location"] == "/?kite=state_invalid"
    assert _env_token_line() == before


# Callback: valid state + bogus token -> exchange_failed, no token persisted, backend alive
def test_callback_bogus_token(s):
    before = _env_token_line()
    _, state = _start_login(s)
    r = _cb(s, status="success", request_token="bogus", state=state)
    assert r.status_code == 303 and r.headers["location"] == "/?kite=exchange_failed"
    assert _env_token_line() == before
    assert _cb(s, status="success", request_token="bogus", state=state).headers["location"] == "/?kite=state_invalid"
    assert s.get(f"{BASE_URL}/api/research-lab", timeout=60).status_code == 200


# Regression: live trading stays locked
def test_evolution_lab_live_locked(s):
    r = s.get(f"{BASE_URL}/api/evolution-lab", timeout=90)
    assert r.status_code == 200
    assert r.json().get("live_locked") is True
