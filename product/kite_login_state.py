"""Single-use, short-lived correlation tokens for the Zerodha web login (replay and CSRF protection)."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import secrets
import time

from core.runtime_paths import logs_path

TTL_SECONDS = 600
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
            tmp = p.with_suffix(".tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as fh:
                json.dump(data, fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, p)
            return result
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def issue() -> str:
    """Return a fresh state; only its SHA-256 is stored."""
    state = secrets.token_urlsafe(24)

    def add(data, now):
        data[_digest(state)] = now + TTL_SECONDS
    _locked(add)
    return state


def consume(state: str) -> bool:
    """True exactly once for a live state; replays, unknown and expired states are False."""
    if not state or len(state) > 128:
        return False
    return bool(_locked(lambda data, now: data.pop(_digest(state), None)))
