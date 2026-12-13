"""Fail-closed source permissions for FinTel's scrapers (standard library only).

FinTel runs in its own containers, so QuantTerm's process-wide egress guard
(``data/egress_guard.py``) never reaches it, and its Docker build context does not
contain the repository's ``data/`` package. Before this module, FinTel's Playwright
scrapers and httpx client could request www.nseindia.com, www.screener.in and the BSE
API with no permission check (found 13 Dec 2026), although QuantTerm's registry marks
all three UNRESOLVED (owner decision D2) and NSE's terms prohibit systematic
automated collection.

``SOURCES`` is a copy of the decision fields of ``data/source_permissions.SOURCES``.
``tests/test_fintel_source_gate.py`` fails if the two differ, so a registry change has
to be made here too. The same owner switch applies: ``QT_SOURCE_ALLOW=<source_id>``.

Where it is enforced:

* ``check(url)`` before every scraper navigation and in-page fetch;
* a Playwright context route that aborts any request the page makes to a refused host;
* Chromium ``--host-resolver-rules`` for refused hosts, which also covers redirect hops
  (a context route only sees the first URL of a redirect chain), with those hosts added
  to the browser's ``no_proxy`` so a proxy cannot resolve them instead;
* an httpx request hook, which httpx calls for every request it sends, redirects included.

``QT_EGRESS_STRICT=1`` also refuses hosts the registry does not know (loopback and
private addresses stay allowed), as in QuantTerm. Known gap (review 13 Dec): in the
browser, strict mode refuses an unknown host only on a first hop (``check`` and the route);
a redirect hop or a WebSocket to an unknown host is not refused, whereas QuantTerm's guard
checks every hop. The resolver rules cover registered refused hosts only.

The gate reads the process environment: put QT_SOURCE_ALLOW in the compose ``env_file``
(``fintel/.env``), not only in ``backend/.env``, which pydantic reads without exporting.
Not gated: Playwright's ``page.request``/``context.request`` (runs in the driver, outside the
browser) and SDKs with their own httpx clients; tests/test_fintel_source_gate.py forbids the
first and any httpx use outside app/utils/http.py.
"""
from __future__ import annotations

import ipaddress
import os
from urllib.parse import urlsplit

PERMITTED = "PERMITTED"
INVITED_AUTOMATION = "INVITED_AUTOMATION"
UNRESOLVED = "UNRESOLVED"
PROHIBITED = "PROHIBITED"
ALLOWED_STATUSES = frozenset({PERMITTED, INVITED_AUTOMATION})

#: (source_id, hosts, status, path_prefixes): the decision fields of data/source_permissions.SOURCES
SOURCES: tuple[tuple[str, tuple[str, ...], str, tuple[str, ...]], ...] = (
    ("nse_rss", ("nsearchives.nseindia.com", "www.nseindia.com"), INVITED_AUTOMATION, ("/content/RSS/",)),
    ("nse_web", ("www.nseindia.com", "nsearchives.nseindia.com", "archives.nseindia.com",
                 "nsearchives.nseindia.in"), UNRESOLVED, ()),
    ("nse_indices", ("www.niftyindices.com", "niftyindices.com"), UNRESOLVED, ()),
    ("bse_web", ("www.bseindia.com", "api.bseindia.com", "bseindia.com"), UNRESOLVED, ()),
    ("upstox_api", ("api.upstox.com", "api-v2.upstox.com", "assets.upstox.com"), PERMITTED, ()),
    ("kite_api", ("api.kite.trade",), PERMITTED, ()),
    ("google_finance", ("www.google.com", "google.com"), UNRESOLVED, ()),
    ("yahoo_finance", ("query1.finance.yahoo.com", "query2.finance.yahoo.com", "finance.yahoo.com",
                       "fc.yahoo.com", "guce.yahoo.com", "consent.yahoo.com"), UNRESOLVED, ()),
    ("screener", ("www.screener.in", "screener.in"), UNRESOLVED, ()),
    ("news_web", ("www.moneycontrol.com", "news.google.com", "html.duckduckgo.com", "api.marketaux.com",
                  "rbi.org.in", "www.pib.gov.in", "www.sebi.gov.in"), UNRESOLVED, ()),
    ("iima_factor_library", ("faculty.iima.ac.in", "web.iima.ac.in"), UNRESOLVED, ("/iffm/", "/~iffm/")),
    ("french_data_library", ("mba.tuck.dartmouth.edu",), UNRESOLVED, ("/pages/faculty/ken.french/",)),
    ("telegram_bot", ("api.telegram.org",), PERMITTED, ()),
    ("deepseek_api", ("api.deepseek.com",), PERMITTED, ()),
)

BLOCKED: dict[str, int] = {}


class SourcePermissionBlocked(ConnectionError):
    """A registered source whose automated use is not permitted (or, in strict mode, an unknown host)."""

    def __init__(self, url: str, source_id: str, status: str, reason: str):
        hint = ("register the host first" if source_id == "unknown"
                else f"set QT_SOURCE_ALLOW={source_id} only with owner approval")
        super().__init__(f"SOURCE_PERMISSION_{status}:{source_id}: {reason}; {hint} ({url})")
        self.url, self.source_id, self.status, self.reason = url, source_id, status, reason


def _host_path(url: str) -> tuple[str, str]:
    parts = urlsplit(str(url))
    return (parts.hostname or "").lower().rstrip("."), parts.path or "/"


def _profile(host: str, path: str, sources=None):
    best, strength = None, 0
    for profile in (SOURCES if sources is None else sources):
        sid, hosts, status, prefixes = profile
        if host not in hosts:
            continue
        s = 1 if not prefixes else (2 if any(path.startswith(p) for p in prefixes) else 0)
        if s > strength:
            best, strength = profile, s
    return best


def owner_overrides(env=None) -> frozenset[str]:
    raw = (env if env is not None else os.environ).get("QT_SOURCE_ALLOW", "")
    return frozenset(s.strip() for s in raw.split(",") if s.strip())


def strict(env=None) -> bool:
    return (env if env is not None else os.environ).get("QT_EGRESS_STRICT", "").strip() == "1"


def _local(host: str) -> bool:
    if host in {"", "localhost"}:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private or ip.is_link_local


def decision(url: str, *, env=None, sources=None) -> tuple[bool, str, str, str]:
    """(allowed, source_id, status, reason), the same answer as data.source_permissions.decision for
    registered hosts. Unknown hosts are allowed unless strict mode is on (QuantTerm's guard default)."""
    host, path = _host_path(url)
    profile = _profile(host, path, sources)
    if profile is None:
        if strict(env) and not _local(host):
            return False, "unknown", UNRESOLVED, "host not in the source registry (QT_EGRESS_STRICT=1)"
        return True, "unknown", UNRESOLVED, "host not in the source registry (not strict)"
    sid, _hosts, status, _prefixes = profile
    if status in ALLOWED_STATUSES:
        return True, sid, status, status
    if sid in owner_overrides(env):
        return True, sid, status, "owner override QT_SOURCE_ALLOW"
    return False, sid, status, "automated use not permitted"


def check(url: str, *, env=None, sources=None) -> None:
    ok, sid, status, reason = decision(url, env=env, sources=sources)
    if not ok:
        BLOCKED[sid] = BLOCKED.get(sid, 0) + 1
        raise SourcePermissionBlocked(str(url), sid, status, reason)


def refused_hosts(*, env=None, sources=None) -> list[str]:
    """Hosts with any refused registered path. The browser can only refuse whole hosts, so a host is
    refused as a whole when the root or any registered path prefix on it is refused: the nse_rss
    exemption on www.nseindia.com and the other pages of path-scoped hosts (faculty.iima.ac.in outside
    /iffm/) are over-blocked. Fail closed; FinTel uses none of them (review 13 Dec: path-scoped
    profiles were skipped, so a redirect hop into /iffm/ was not refused)."""
    srcs = SOURCES if sources is None else sources
    out: list[str] = []
    for _sid, hosts, _status, _prefixes in srcs:
        for host in hosts:
            if host in out:
                continue
            paths = ["/"] + [p for _s, hs, _st, prefixes in srcs if host in hs for p in prefixes]
            if any(not decision(f"https://{host}{p}", env=env, sources=sources)[0] for p in paths):
                out.append(host)
    return out


def chromium_args(*, env=None, sources=None, extra_rules: tuple[str, ...] = ()) -> list[str]:
    """Chromium switches that make refused hosts unresolvable in the browser (every hop, redirects too).
    ``extra_rules`` are appended after the refusals (first match wins), for tests only."""
    rules = [f"MAP {h} ~NOTFOUND" for h in refused_hosts(env=env, sources=sources)] + list(extra_rules)
    return [f"--host-resolver-rules={', '.join(rules)}"] if rules else []


def browser_env(base=None, *, sources=None) -> dict[str, str]:
    """Environment for the browser process: refused hosts go into no_proxy/NO_PROXY, so a configured
    proxy cannot resolve them and the host-resolver rules always apply (checked 13 Dec 2026: under an
    HTTP(S) proxy Chromium ignores --host-resolver-rules for proxied hosts)."""
    env = dict(os.environ if base is None else base)
    refused = refused_hosts(env=env, sources=sources)
    for key in ("no_proxy", "NO_PROXY"):
        parts = [p for p in env.get(key, "").split(",") if p.strip()]
        env[key] = ",".join(parts + [h for h in refused if h not in parts])
    return env


async def playwright_route(route) -> None:
    """Context route handler: abort a request to a refused host, let everything else through."""
    try:
        check(route.request.url)
    except SourcePermissionBlocked:
        await route.abort("blockedbyclient")
        return
    await route.continue_()


def httpx_request_hook(request) -> None:
    """httpx event hook (sync clients); httpx raises the refusal before the request is sent."""
    check(str(request.url))


async def httpx_async_request_hook(request) -> None:
    check(str(request.url))
