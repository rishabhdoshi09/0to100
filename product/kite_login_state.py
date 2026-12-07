"""Single-use, short-lived correlation tokens for the Zerodha web login (replay and CSRF protection)."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import secrets
import time

from core.atomic_io import atomic_write_text
from core.runtime_paths import logs_path

TTL_SECONDS = 600
MAX_LIVE = 50
_FILE = "security/kite_login_states.json"


def _path():
    p = logs_path(_FILE)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _digest(state: str) -> str:
    return hashlib.sha256(state.encode()).hexdigest()


def _locked(fn):
    p = _path()
    with open(p.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            data = json.loads(p.read_text()) if p.exists() else {}
            now = time.time()
            data = {k: v for k, v in data.items() if v > now}          # expired states are dropped
            result = fn(data, now)
            if not p.exists():
                os.close(os.open(p, os.O_WRONLY | os.O_CREAT, 0o600))   # atomic writer keeps these perms
            atomic_write_text(p, json.dumps(data))
            return result
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def issue() -> str:
    """Return a fresh state; only its SHA-256 is stored."""
    state = secrets.token_urlsafe(24)

    def add(data, now):
        for old in sorted(data, key=data.get)[: max(0, len(data) - MAX_LIVE + 1)]:
            data.pop(old)                      # bounded: the oldest pending logins are dropped first
        data[_digest(state)] = now + TTL_SECONDS
    _locked(add)
    return state


def consume(state: str) -> bool:
    """True exactly once for a live state; replays, unknown and expired states are False."""
    if not state or len(state) > 128:
        return False
    return bool(_locked(lambda data, now: data.pop(_digest(state), None)))
