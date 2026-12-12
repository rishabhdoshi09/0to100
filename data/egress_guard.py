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
import urllib.error
import urllib.request

import requests

from data import source_permissions as SP

_LOCK = threading.Lock()
_ORIGINAL = None
_SEND_ORIGINAL = None
_URLLIB_ORIGINAL = None
_CURL_ORIGINAL = None
BLOCKED: dict[str, int] = {}


class EgressPermissionBlocked(requests.exceptions.ConnectionError):
    """A registered source whose automated use is not permitted was requested."""


class UrllibEgressPermissionBlocked(EgressPermissionBlocked, urllib.error.URLError):
    """The same refusal raised through urllib, so callers that catch URLError see it too."""

    def __init__(self, message: str):
        EgressPermissionBlocked.__init__(self, message)
        self.reason = message

    def __str__(self) -> str:
        return str(self.reason)


def _local_host(url) -> bool:
    import ipaddress
    from urllib.parse import urlsplit

    host = (urlsplit(str(url)).hostname or "").lower()
    if host in {"", "localhost"}:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private or ip.is_link_local


def strict() -> bool:
    """QT_EGRESS_STRICT=1: refuse hosts the registry does not know, as data/source_permissions.py
    describes. Off by default because the desk's news feeds and US universe lists are unregistered
    (owner decision, 12 Dec). Loopback and private addresses are always allowed."""
    return os.environ.get("QT_EGRESS_STRICT", "").strip() == "1"


def _check(url, exc_type=EgressPermissionBlocked) -> None:
    profile = SP.profile_for(str(url))
    if profile is None and strict() and not _local_host(url):
        with _LOCK:
            BLOCKED["unknown"] = BLOCKED.get("unknown", 0) + 1
        raise exc_type(f"source permission blocked: host not in the source registry (QT_EGRESS_STRICT=1): {url}")
    if profile is not None:
        ok, sid, status, reason = SP.decision(str(url))
        if not ok:
            with _LOCK:
                BLOCKED[sid] = BLOCKED.get(sid, 0) + 1
            raise exc_type(
                f"source permission blocked: {sid} is {status} ({reason}); set QT_SOURCE_ALLOW={sid} only with owner approval")


def _guarded(self, method, url, *args, **kwargs):
    _check(url)
    return _ORIGINAL(self, method, url, *args, **kwargs)


def _send_guarded(self, request, **kwargs):
    # Session.send carries every hop, including each redirect resolve_redirects
    # follows (12 Dec: a redirect to nse_web reached the transport adapter).
    _check(getattr(request, "url", ""))
    return _SEND_ORIGINAL(self, request, **kwargs)


def _urllib_guarded(self, fullurl, *args, **kwargs):
    # OpenerDirector.open serves urlopen, feedparser's own fetches and urllib's
    # redirect handler (12 Dec: the news fetcher's feedparser fallback fetched a
    # refused feed through urllib).
    url = fullurl.full_url if isinstance(fullurl, urllib.request.Request) else fullurl
    _check(url, UrllibEgressPermissionBlocked)
    return _URLLIB_ORIGINAL(self, fullurl, *args, **kwargs)


_REDIRECT_CODES = (301, 302, 303, 307, 308)


def _curl_guarded(self, method, url, *args, **kwargs):
    """libcurl follows redirects internally, out of Python's sight, so the guard
    follows them itself: every hop is checked before it is requested (12 Dec)."""
    from urllib.parse import urljoin

    _check(url)
    follow = kwargs.pop("allow_redirects", True)
    limit = kwargs.get("max_redirects")
    limit = 30 if limit in (None, -1) else int(limit)
    resp = _CURL_ORIGINAL(self, method, url, *args, allow_redirects=False, **kwargs)
    hops = 0
    while follow and resp.status_code in _REDIRECT_CODES and resp.headers.get("location"):
        hops += 1
        if hops > limit:
            raise requests.exceptions.TooManyRedirects(f"exceeded {limit} redirects")
        nxt = urljoin(str(getattr(resp, "url", None) or url), resp.headers.get("location"))
        _check(nxt)
        if resp.status_code == 303 or (resp.status_code in (301, 302) and str(method).upper() == "POST"):
            method = "GET"
            for body in ("data", "json", "content", "files"):
                kwargs.pop(body, None)
            args = ()
        url = nxt
        resp = _CURL_ORIGINAL(self, method, url, *args, allow_redirects=False, **kwargs)
    return resp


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
    global _ORIGINAL, _SEND_ORIGINAL, _URLLIB_ORIGINAL, _CURL_ORIGINAL
    _export_to_children()
    with _LOCK:
        if _ORIGINAL is None:
            _ORIGINAL = requests.sessions.Session.request
            requests.sessions.Session.request = _guarded
        if _SEND_ORIGINAL is None:
            _SEND_ORIGINAL = requests.sessions.Session.send
            requests.sessions.Session.send = _send_guarded
        if _URLLIB_ORIGINAL is None:
            _URLLIB_ORIGINAL = urllib.request.OpenerDirector.open
            urllib.request.OpenerDirector.open = _urllib_guarded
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
        return {"installed": _ORIGINAL is not None, "redirects_guarded": _SEND_ORIGINAL is not None,
                "urllib_guarded": _URLLIB_ORIGINAL is not None, "curl_cffi_guarded": _CURL_ORIGINAL is not None,
                "children_inherit": SITE_DIR in os.environ.get("PYTHONPATH", "").split(os.pathsep),
                "strict_unknown_hosts": strict(),
                "blocked_requests": dict(BLOCKED),
                "owner_overrides": sorted(SP.owner_overrides())}
