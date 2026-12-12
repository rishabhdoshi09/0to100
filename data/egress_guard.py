"""Process-wide enforcement of the source-permission registry at the HTTP boundary.

``data.source_permissions`` records which providers may be collected automatically,
but 30+ acquisition modules call ``requests`` directly, so the registry was advisory:
an Emergent preview pod downloaded NSE bhavcopies while ``nse_web`` was UNRESOLVED
(owner decision D2 pending). Installing this guard makes every ``requests`` call to a
registered, not-permitted source fail closed as a transport error, which existing
callers already treat as "data unavailable" (never fabricated). Hosts outside the
registry are untouched. The owner re-enables a source with ``QT_SOURCE_ALLOW``.
"""
from __future__ import annotations

import os
import threading

import requests

from data import source_permissions as SP

_LOCK = threading.Lock()
_ORIGINAL = None
_CURL_ORIGINAL = None
BLOCKED: dict[str, int] = {}


class EgressPermissionBlocked(requests.exceptions.ConnectionError):
    """A registered source whose automated use is not permitted was requested."""


def _check(url) -> None:
    profile = SP.profile_for(str(url))
    if profile is not None:
        ok, sid, status, reason = SP.decision(str(url))
        if not ok:
            with _LOCK:
                BLOCKED[sid] = BLOCKED.get(sid, 0) + 1
            raise EgressPermissionBlocked(
                f"source permission blocked: {sid} is {status} ({reason}); set QT_SOURCE_ALLOW={sid} only with owner approval")


def _guarded(self, method, url, *args, **kwargs):
    _check(url)
    return _ORIGINAL(self, method, url, *args, **kwargs)


def _curl_guarded(self, method, url, *args, **kwargs):
    _check(url)
    return _CURL_ORIGINAL(self, method, url, *args, **kwargs)


#: start-up hook that installs the guard in every child interpreter (sitecustomize.py)
SITE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_egress_site")


def _export_to_children() -> None:
    """Make every descendant Python process install the guard at start-up.

    12 Dec: Python children started by guarded processes (the due-diligence
    acquisition child, the host-bootstrap history child) ran unguarded and
    reached nse_web/screener. Children inherit this environment unless a caller
    deliberately builds an empty one.
    """
    parts = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    if SITE_DIR not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([SITE_DIR, *parts])
    os.environ["QT_EGRESS_GUARD"] = "1"


def install() -> bool:
    """Idempotent. Returns True when the guard is active (here and in child interpreters)."""
    global _ORIGINAL, _CURL_ORIGINAL
    _export_to_children()
    with _LOCK:
        if _ORIGINAL is None:
            _ORIGINAL = requests.sessions.Session.request
            requests.sessions.Session.request = _guarded
        try:                                   # yfinance transports through curl_cffi, not requests
            from curl_cffi import requests as curl_requests
        except Exception:
            curl_requests = None
        if curl_requests is not None and _CURL_ORIGINAL is None:
            _CURL_ORIGINAL = curl_requests.Session.request
            curl_requests.Session.request = _curl_guarded
    return True


def status() -> dict:
    with _LOCK:
        return {"installed": _ORIGINAL is not None, "curl_cffi_guarded": _CURL_ORIGINAL is not None,
                "children_inherit": SITE_DIR in os.environ.get("PYTHONPATH", "").split(os.pathsep),
                "blocked_requests": dict(BLOCKED),
                "owner_overrides": sorted(SP.owner_overrides())}
