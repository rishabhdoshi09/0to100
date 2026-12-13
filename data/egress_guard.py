"""Process-wide enforcement of the source-permission registry at the HTTP boundary.

``data.source_permissions`` records which providers may be collected automatically,
but 30+ acquisition modules call ``requests`` directly, so the registry was advisory:
an Emergent preview pod downloaded NSE bhavcopies while ``nse_web`` was UNRESOLVED
(owner decision D2 pending). Installing this guard makes every
``requests``, urllib, curl_cffi and httpx/httpx2 request (each redirect hop included) to a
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

from . import source_permissions as SP   # relative: also loadable as a private package (sitecustomize)

_LOCK = threading.Lock()
_ORIGINAL = None
_SEND_ORIGINAL = None
_URLLIB_ORIGINAL = None
_CURL_ORIGINAL = None
_HTTPX_GUARDED: dict = {}     # httpx-family module name -> its refusal class, filled at install()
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
_CURL_BLOCKED = None          # curl_cffi-compatible refusal class, built at install()
_CURL_TOO_MANY = None


def _curl_full_url(session, url) -> str:
    from urllib.parse import urljoin, urlsplit

    base = getattr(session, "base_url", None)
    if base and not urlsplit(str(url)).scheme:
        return urljoin(str(base), str(url))
    return str(url)


def _without_auth(headers):
    """Per-request headers for a cross-host hop: Authorization removed from the caller's own
    headers and explicitly disabled (curl_cffi sends a None-valued header as ``Authorization:``,
    which stops libcurl sending the session-level header and the Basic header it builds from
    ``auth``). Re-review 12 Dec: Session(headers=...)/Session(auth=...) credentials were re-sent
    to the new host because only the per-request header was dropped."""
    kept = {k: v for k, v in dict(headers or {}).items() if str(k).lower() != "authorization"}
    kept["Authorization"] = None
    return kept


def _curl_guarded(self, method, url, *args, **kwargs):
    """libcurl follows redirects inside C, out of Python's sight, so the guard
    follows them itself and checks every hop before it is requested (12 Dec).
    Behaviour kept from libcurl/requests: session defaults for allow_redirects and
    max_redirects, base_url, params encoded once, 303 (and 301/302 after POST)
    become GET without a body (HEAD stays HEAD), Authorization dropped when the
    host changes, response.history and redirect_count filled in."""
    from urllib.parse import urljoin, urlsplit

    exc = _CURL_BLOCKED or EgressPermissionBlocked
    full = _curl_full_url(self, url)
    _check(full, exc)
    follow = kwargs.pop("allow_redirects", None)
    if follow is None:
        follow = getattr(self, "allow_redirects", True)
    limit = kwargs.get("max_redirects")
    if limit is None:
        limit = getattr(self, "max_redirects", 30)
    limit = 30 if limit in (None, -1) else int(limit)
    resp = _CURL_ORIGINAL(self, method, url, *args, allow_redirects=False, **kwargs)
    if not follow or not isinstance(getattr(resp, "status_code", None), int):
        return resp
    history = []
    while resp.status_code in _REDIRECT_CODES and resp.headers.get("location"):
        if len(history) >= limit:
            raise (_CURL_TOO_MANY or requests.exceptions.TooManyRedirects)(f"exceeded {limit} redirects")
        prev = str(getattr(resp, "url", None) or full)
        nxt = urljoin(prev, resp.headers.get("location"))
        _check(nxt, exc)
        history.append(resp)
        verb = str(method).upper()
        if (resp.status_code == 303 and verb != "HEAD") or (resp.status_code in (301, 302) and verb == "POST"):
            method = "GET"
            for body in ("data", "json", "content", "files"):
                kwargs.pop(body, None)
            args = ()
        kwargs.pop("params", None)                  # already part of the Location URL
        if (urlsplit(nxt).hostname or "") != (urlsplit(prev).hostname or ""):
            kwargs["headers"] = _without_auth(kwargs.get("headers"))
            kwargs.pop("auth", None)
        full = nxt
        resp = _CURL_ORIGINAL(self, method, nxt, *args, allow_redirects=False, **kwargs)
    if history:
        for attr, value in (("history", history), ("redirect_count", len(history))):
            try:
                setattr(resp, attr, value)
            except Exception:
                pass
    return resp


#: httpx-family clients: httpx (anthropic, qdrant) and httpx2, pydantic's fork that openai's SDK transports through
_HTTPX_MODULES = ("httpx", "httpx2")


def _httpx_wrappers(original, async_original, blocked):
    """Wrappers for one httpx-family module's network transports, which carry every hop, redirects included
    (13 Dec: httpx and httpx2 reached their connection pools for an nse_web URL with the guard installed)."""

    def handle_request(self, request):
        _check(getattr(request, "url", ""), blocked)
        return original(self, request)

    async def handle_async_request(self, request):
        _check(getattr(request, "url", ""), blocked)
        return await async_original(self, request)

    return handle_request, handle_async_request


def _httpx_blocked_class(mod):
    """Refusals on an httpx-family path are also that module's ``ConnectError``, so its callers (and the
    SDKs that map it to their own connection errors) keep handling them."""

    class HttpxEgressPermissionBlocked(EgressPermissionBlocked, mod.ConnectError):
        def __init__(self, message, *args, **kwargs):
            EgressPermissionBlocked.__init__(self, message, *args, **kwargs)
            self._request = None

    HttpxEgressPermissionBlocked.__module__ = __name__
    return HttpxEgressPermissionBlocked


def _install_httpx() -> None:
    """Called under _LOCK. Idempotent per module: each transport method is wrapped once."""
    import importlib

    for name in _HTTPX_MODULES:
        if name in _HTTPX_GUARDED:
            continue
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue                           # not installed: nothing to guard
        # Installed but not wrappable is an error, never a silent skip (review 13 Dec): an unguarded httpx
        # would otherwise read as "guard installed" everywhere except status()["httpx_guarded"].
        sync_t, async_t = mod.HTTPTransport, mod.AsyncHTTPTransport
        blocked = _httpx_blocked_class(mod)
        sync_w, async_w = _httpx_wrappers(sync_t.handle_request, async_t.handle_async_request, blocked)
        sync_t.handle_request, async_t.handle_async_request = sync_w, async_w
        _HTTPX_GUARDED[name] = blocked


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


def _build_curl_exceptions() -> None:
    """Refusals on the curl path are also curl_cffi's own exceptions, so yfinance's
    except clauses keep handling them (review 12 Dec)."""
    global _CURL_BLOCKED, _CURL_TOO_MANY
    from curl_cffi.requests import exceptions as CE

    class CurlEgressPermissionBlocked(EgressPermissionBlocked, CE.ConnectionError):
        pass

    class CurlTooManyRedirects(requests.exceptions.TooManyRedirects, CE.TooManyRedirects):
        pass

    _CURL_BLOCKED, _CURL_TOO_MANY = CurlEgressPermissionBlocked, CurlTooManyRedirects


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
        if curl_requests is not None and _CURL_BLOCKED is None:
            _build_curl_exceptions()
        if curl_requests is not None and _CURL_ORIGINAL is None:
            _CURL_ORIGINAL = curl_requests.Session.request
            curl_requests.Session.request = _curl_guarded
        _install_httpx()                       # openai/anthropic/qdrant SDKs transport through httpx/httpx2
    return True


def status() -> dict:
    with _LOCK:
        return {"installed": _ORIGINAL is not None, "redirects_guarded": _SEND_ORIGINAL is not None,
                "urllib_guarded": _URLLIB_ORIGINAL is not None, "curl_cffi_guarded": _CURL_ORIGINAL is not None,
                "httpx_guarded": sorted(_HTTPX_GUARDED),
                "children_inherit": SITE_DIR in os.environ.get("PYTHONPATH", "").split(os.pathsep),
                "strict_unknown_hosts": strict(),
                "blocked_requests": dict(BLOCKED),
                "owner_overrides": sorted(SP.owner_overrides())}


#: name under which data/_egress_site/sitecustomize.py loads this file in a child whose ``data``
#: is not QuantTerm's (or whose sys.path does not yet hold the repository)
PRIVATE_NAME = "_quantterm_egress_data.egress_guard"


def _adopt_private_instance() -> None:
    """One guard instance per process (re-review 12 Dec).

    A child started without the repository on sys.path is guarded by the private copy. If its
    entry point later imports ``data.egress_guard``, this module must *be* that installed copy:
    a second instance reported "not installed", had exception classes that did not match the
    refusals actually raised, kept its own blocked counts, and wrapped the wrappers on install().
    The import system returns whatever ``sys.modules`` holds for this name once the module body
    has run, so every importer receives the installed instance.
    """
    import sys

    private = sys.modules.get(PRIVATE_NAME)
    if __name__ != PRIVATE_NAME and private is not None and private is not sys.modules.get(__name__):
        sys.modules[__name__] = private


_adopt_private_instance()
