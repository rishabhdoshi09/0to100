"""Fail-closed source permissions for FinTel's scrapers (standard library only).

FinTel runs in its own containers, so QuantTerm's process-wide egress guard
(``data/egress_guard.py``) never reaches it, and its Docker build context does not
contain the repository's ``data/`` package. Before 13 Dec 2026 FinTel's Playwright
scrapers and httpx client could request www.nseindia.com, www.screener.in and the BSE
API with no permission check, although QuantTerm's registry marks all three UNRESOLVED
(owner decision D2) and NSE's terms prohibit systematic automated collection.

``SOURCES`` is a copy of the decision fields of ``data/source_permissions.SOURCES``.
``tests/test_fintel_source_gate.py`` fails if the two differ, so a registry change has
to be made here too. The owner switch is the same: ``QT_SOURCE_ALLOW=<source_id>``.

FinTel is ALLOWLIST-ONLY (13 Dec, owner directive to close the unknown-host gap): a host
is reachable only if the registry allows it (PERMITTED / INVITED_AUTOMATION, or an owner
override). Unknown hosts are refused whatever ``QT_EGRESS_STRICT`` says; loopback and
private addresses stay reachable for httpx (FinTel's own services). This is stricter than
QuantTerm's guard, which leaves unknown hosts open by an owner decision of 12 Dec.

Where it is enforced:

* ``check(url)`` before every scraper navigation and in-page fetch;
* a Playwright context route that aborts any request a page makes to a refused host;
* Chromium ``--host-resolver-rules``: refused hosts and refused domains (bare domain and
  every subdomain) map to NOTFOUND, allowed hosts map to themselves, and a final
  ``MAP * ~NOTFOUND`` refuses everything else. Resolution happens for every connection,
  so this also covers redirect hops (a context route sees only the first URL of a chain),
  WebSockets, popups and subresources. Only ``localhost`` and ``127.0.0.1`` are
  exempt in the browser;
* ``--no-proxy-server`` and a proxy-free browser environment: under a proxy Chromium
  hands the host name to the proxy and skips the resolver rules (verified 13 Dec);
* an httpx request hook, which httpx calls for every request it sends, redirects included.

The gate reads the process environment: put QT_SOURCE_ALLOW in the compose ``env_file``
(``fintel/.env``), not only in ``backend/.env``, which pydantic reads without exporting.
Not gated: Playwright's ``page.request``/``context.request`` (runs in the driver, outside
the browser) and SDKs with their own httpx clients; tests/test_fintel_source_gate.py
forbids the first and any httpx use outside app/utils/http.py.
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

#: (source_id, hosts, status, path_prefixes, domain_suffixes):
#: the decision fields of data/source_permissions.SOURCES
SOURCES: tuple[tuple[str, tuple[str, ...], str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("nse_rss", ("nsearchives.nseindia.com", "www.nseindia.com"), INVITED_AUTOMATION, ("/content/RSS/",), ()),
    ("nse_web", ("www.nseindia.com", "nsearchives.nseindia.com", "archives.nseindia.com",
                 "nsearchives.nseindia.in"), UNRESOLVED, (), ("nseindia.com", "nseindia.in")),
    ("nse_indices", ("www.niftyindices.com", "niftyindices.com"), UNRESOLVED, (), ("niftyindices.com",)),
    ("bse_web", ("www.bseindia.com", "api.bseindia.com", "bseindia.com"), UNRESOLVED, (), ("bseindia.com",)),
    ("upstox_api", ("api.upstox.com", "api-v2.upstox.com", "assets.upstox.com"), PERMITTED, (), ()),
    ("dalalos_api", ("mcp.dalalos.in",), PERMITTED, (), ()),
    ("kite_api", ("api.kite.trade",), PERMITTED, (), ()),
    ("kite_cli", ("api-mobile.kite.trade",), PERMITTED, (), ()),
    ("google_finance", ("www.google.com", "google.com"), UNRESOLVED, (), ()),
    ("yahoo_finance", ("query1.finance.yahoo.com", "query2.finance.yahoo.com", "finance.yahoo.com",
                       "fc.yahoo.com", "guce.yahoo.com", "consent.yahoo.com"), UNRESOLVED, (), ("yahoo.com",)),
    ("screener", ("www.screener.in", "screener.in"), UNRESOLVED, (), ("screener.in",)),
    ("news_web", ("www.moneycontrol.com", "news.google.com", "html.duckduckgo.com", "api.marketaux.com",
                  "rbi.org.in", "www.pib.gov.in", "www.sebi.gov.in"), UNRESOLVED, (), ("moneycontrol.com",)),
    ("iima_factor_library", ("faculty.iima.ac.in", "web.iima.ac.in"), UNRESOLVED, ("/iffm/", "/~iffm/"), ()),
    ("french_data_library", ("mba.tuck.dartmouth.edu",), UNRESOLVED, ("/pages/faculty/ken.french/",), ()),
    ("telegram_bot", ("api.telegram.org",), PERMITTED, (), ()),
    # zero external LLM calls (owner directive 20 Dec 2026): every provider PROHIBITED, never overridable
    ('deepseek_api', ('api.deepseek.com',), PROHIBITED, (), ('deepseek.com',)),
    ('anthropic_api', ('api.anthropic.com',), PROHIBITED, (), ('anthropic.com', 'claude.ai')),
    ('openai_api', ('api.openai.com',), PROHIBITED, (), ('openai.com', 'chatgpt.com')),
    ('google_ai_api', ('generativelanguage.googleapis.com', 'aiplatform.googleapis.com'), PROHIBITED, (), ()),
    ('groq_api', ('api.groq.com',), PROHIBITED, (), ('groq.com',)),
    ('mistral_api', ('api.mistral.ai',), PROHIBITED, (), ('mistral.ai',)),
    ('openrouter_api', ('openrouter.ai',), PROHIBITED, (), ('openrouter.ai',)),
    ('together_api', ('api.together.xyz',), PROHIBITED, (), ('together.xyz', 'together.ai')),
    ('cohere_api', ('api.cohere.ai', 'api.cohere.com'), PROHIBITED, (), ('cohere.ai', 'cohere.com')),
    ('perplexity_api', ('api.perplexity.ai',), PROHIBITED, (), ('perplexity.ai',)),
    ('xai_api', ('api.x.ai',), PROHIBITED, (), ('x.ai',)),
    ('huggingface_api', ('api-inference.huggingface.co', 'router.huggingface.co'), PROHIBITED, (), ('huggingface.co', 'hf.co')),
)

#: browser exemptions from the final catch-all (FinTel's own local services only)
BROWSER_LOOPBACK = ("localhost", "127.0.0.1")
_PROXY_KEYS = ("http_proxy", "https_proxy", "all_proxy", "no_proxy", "ftp_proxy")

BLOCKED: dict[str, int] = {}


class SourcePermissionBlocked(ConnectionError):
    """A registered source whose automated use is not permitted, or a host the registry does not know."""

    def __init__(self, url: str, source_id: str, status: str, reason: str):
        hint = ("register the host with its terms first" if source_id == "unknown"
                else f"set QT_SOURCE_ALLOW={source_id} only with owner approval")
        super().__init__(f"SOURCE_PERMISSION_{status}:{source_id}: {reason}; {hint} ({url})")
        self.url, self.source_id, self.status, self.reason = url, source_id, status, reason


def _sources(sources=None):
    return SOURCES if sources is None else sources


def _host_path(url: str) -> tuple[str, str]:
    parts = urlsplit(str(url))
    return (parts.hostname or "").lower().rstrip("."), parts.path or "/"


def _strength(profile, host: str, path: str) -> float:
    _sid, hosts, _status, prefixes, suffixes = profile
    if host in hosts:
        if not prefixes:
            return 1
        return 2 if any(path.startswith(p) for p in prefixes) else 0
    if any(host == d or host.endswith("." + d) for d in suffixes):
        return 0.5
    return 0


def _profile(host: str, path: str, sources=None):
    best, strength = None, 0
    for profile in _sources(sources):
        s = _strength(profile, host, path)
        if s > strength:
            best, strength = profile, s
    return best


def owner_overrides(env=None) -> frozenset[str]:
    raw = (env if env is not None else os.environ).get("QT_SOURCE_ALLOW", "")
    return frozenset(s.strip() for s in raw.split(",") if s.strip())


def _local(host: str) -> bool:
    if host in {"", "localhost"}:
        return True
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private or ip.is_link_local


def _allowed_profile(profile, env=None) -> bool:
    sid, _hosts, status, _prefixes, _suffixes = profile
    return status in ALLOWED_STATUSES or (status != PROHIBITED and sid in owner_overrides(env))


def decision(url: str, *, env=None, sources=None) -> tuple[bool, str, str, str]:
    """(allowed, source_id, status, reason). Registered hosts: the same answer as
    data.source_permissions.decision. Unknown hosts: refused unless loopback/private."""
    host, path = _host_path(url)
    profile = _profile(host, path, sources)
    if profile is None:
        if _local(host):
            return True, "local", UNRESOLVED, "loopback or private address"
        return False, "unknown", UNRESOLVED, "host not in the source registry (FinTel is allowlist-only)"
    sid, hosts, status, _prefixes, _suffixes = profile
    if status in ALLOWED_STATUSES:
        return True, sid, status, status
    if status == PROHIBITED:
        # PROHIBITED is final: no override re-enables it (every external LLM provider, 20 Dec 2026)
        return False, sid, status, "prohibited: never overridable"
    if host not in hosts:
        # matched by domain suffix only: refused even under an override (overrides cover listed hosts only)
        return False, sid, status, "unregistered host in the source's domain (overrides cover listed hosts only)"
    if sid in owner_overrides(env):
        return True, sid, status, "owner override QT_SOURCE_ALLOW"
    return False, sid, status, "automated use not permitted"


def check(url: str, *, env=None, sources=None) -> None:
    ok, sid, status, reason = decision(url, env=env, sources=sources)
    if not ok:
        BLOCKED[sid] = BLOCKED.get(sid, 0) + 1
        raise SourcePermissionBlocked(str(url), sid, status, reason)


def refused_hosts(*, env=None, sources=None) -> list[str]:
    """Registered hosts with any refused registered path. The browser can only refuse whole hosts, so a
    host is refused as a whole when the root or any registered path prefix on it is refused: the nse_rss
    exemption on www.nseindia.com and the other pages of path-scoped hosts are over-blocked (fail closed;
    FinTel uses none of them)."""
    srcs = _sources(sources)
    out: list[str] = []
    for profile in srcs:
        for host in profile[1]:
            if host in out:
                continue
            paths = ["/"] + [p for q in srcs if host in q[1] for p in q[3]]
            if any(not decision(f"https://{host}{p}", env=env, sources=sources)[0] for p in paths):
                out.append(host)
    return out


def allowed_hosts(*, env=None, sources=None) -> list[str]:
    refused = set(refused_hosts(env=env, sources=sources))
    out: list[str] = []
    for profile in _sources(sources):
        for host in profile[1]:
            if host not in refused and host not in out and decision(f"https://{host}/", env=env, sources=sources)[0]:
                out.append(host)
    return out


def refused_domains(*, sources=None) -> list[str]:
    """Domain suffixes of refused sources. Hosts under them that are not listed are refused even under an
    owner override, so these rules never depend on QT_SOURCE_ALLOW (and no global EXCLUDE is ever needed)."""
    out: list[str] = []
    for profile in _sources(sources):
        if profile[2] not in ALLOWED_STATUSES:
            out += [d for d in profile[4] if d not in out]
    return out


def host_resolver_rules(*, env=None, sources=None) -> list[str]:
    """First matching rule wins (EXCLUDE would apply globally, so none is used). Order: refused listed hosts,
    allowed listed hosts, refused domains, loopback, catch-all refusal."""
    allowed = allowed_hosts(env=env, sources=sources)
    rules = [f"MAP {h} ~NOTFOUND" for h in refused_hosts(env=env, sources=sources)]
    # allowed (overridden) listed hosts come before their domain's refusal: first match wins
    rules += [f"MAP {h} {h}" for h in allowed]
    for d in refused_domains(sources=sources):
        rules += [f"MAP {d} ~NOTFOUND", f"MAP *.{d} ~NOTFOUND"]
    rules += [f"MAP {h} {h}" for h in BROWSER_LOOPBACK]
    rules.append("MAP * ~NOTFOUND")
    return rules


def chromium_args(*, env=None, sources=None) -> list[str]:
    """Chromium switches for FinTel's browser: allowlist-only name resolution on every hop, no proxy."""
    return [f"--host-resolver-rules={', '.join(host_resolver_rules(env=env, sources=sources))}",
            "--no-proxy-server"]


def browser_env(base=None) -> dict[str, str]:
    """Environment for the browser process without proxy variables: a proxy would resolve host names
    itself and skip the resolver rules (verified 13 Dec 2026)."""
    env = dict(os.environ if base is None else base)
    for key in list(env):
        if key.lower() in _PROXY_KEYS:
            del env[key]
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
