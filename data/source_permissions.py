"""Capability and permission profile of every external data source, with a fail-closed check.

Each profile states what a source can supply and what its owner's terms allow,
with the evidence file the status rests on
(docs/research/f1_data_routes_2026-11-30.md; pages preserved with SHA-256 in
/Users/apple/QuantTermResearch/source-terms-20261130b/).

Automated requests are allowed only to sources whose status is PERMITTED or
INVITED_AUTOMATION. UNRESOLVED and PROHIBITED sources are refused, and so is
any host this registry does not know. The only way through for an UNRESOLVED
source is an explicit, deploy-time owner override: ``QT_SOURCE_ALLOW=<source_id>,...``,
visible in the service definition. PROHIBITED (every external language model,
20 Dec 2026) is never overridable. A refusal names the source and its status, so a caller can
record the precise blocked-source condition rather than a network error.

This module only decides; it does not fetch.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from urllib.parse import urlsplit

PERMITTED = "PERMITTED"                    # the provider's terms allow this automated use
INVITED_AUTOMATION = "INVITED_AUTOMATION"  # the provider publishes it for automatic retrieval (RSS)
UNRESOLVED = "UNRESOLVED"                  # permission not established: paused
PROHIBITED = "PROHIBITED"                  # the terms forbid it

ALLOWED_STATUSES = frozenset({PERMITTED, INVITED_AUTOMATION})


class SourcePermissionBlocked(RuntimeError):
    def __init__(self, url: str, source_id: str, status: str, reason: str):
        super().__init__(f"SOURCE_PERMISSION_{status}:{source_id}: {reason}")
        self.url, self.source_id, self.status, self.reason = url, source_id, status, reason


@dataclass(frozen=True)
class SourceProfile:
    source_id: str
    hosts: tuple[str, ...]
    status: str
    capabilities: tuple[str, ...]
    retention: str
    use: str
    cost: str
    evidence: str
    path_prefixes: tuple[str, ...] = field(default=())     # empty: the whole host
    #: registrable domains whose other hosts (the bare domain, unlisted subdomains) belong to this source.
    #: Only for sources that are NOT allowed, and such hosts stay refused even under QT_SOURCE_ALLOW: a suffix
    #: must never widen a permission (13 Dec 2026: bare nseindia.com and unlisted *.nseindia.com hosts read as
    #: "unknown" and were not refused).
    domain_suffixes: tuple[str, ...] = field(default=())

    def matches(self, host: str, path: str) -> float:
        """Match strength (0 = no match); a path-prefix match beats a host match, which beats a domain match."""
        if host in self.hosts:
            if not self.path_prefixes:
                return 1
            return 2 if any(path.startswith(p) for p in self.path_prefixes) else 0
        if any(host == d or host.endswith("." + d) for d in self.domain_suffixes):
            return 0.5
        return 0


SOURCES: tuple[SourceProfile, ...] = (
    SourceProfile(
        "nse_rss", ("nsearchives.nseindia.com", "www.nseindia.com"), INVITED_AUTOMATION,
        ("announcement_clocks", "financial_result_clocks", "board_meetings", "insider_disclosures",
         "sast", "corporate_action_notices", "shareholding_notices"),
        retention="not stated", use="not stated", cost="free",
        evidence="static_rss-feed.html: 'RSS subscriptions enable users to automatically receive content'",
        path_prefixes=("/content/RSS/",)),
    SourceProfile(
        # nsearchives.nseindia.in serves the PIT/XBRL filing XML the collector links to (review QT-06).
        "nse_web", ("www.nseindia.com", "nsearchives.nseindia.com", "archives.nseindia.com",
                    "nsearchives.nseindia.in"), UNRESOLVED,
        ("historical_prices", "daily_market_data", "financial_statements", "corporate_actions",
         "corporate_announcements", "insider_disclosures", "index_data", "intraday_quotes"),
        retention="personal download allowed (copyright clause); automated storage not",
        use="personal, non-commercial (copyright clause)", cost="free",
        evidence="nse-terms-of-use: 'prohibited to conduct any systematic or automated data collection'",
        domain_suffixes=("nseindia.com", "nseindia.in")),
    SourceProfile(
        "nse_indices", ("www.niftyindices.com", "niftyindices.com"), UNRESOLVED, ("index_data",),
        retention="not reviewed", use="not reviewed", cost="free", evidence="terms not reviewed",
        domain_suffixes=("niftyindices.com",)),
    SourceProfile(
        "bse_web", ("www.bseindia.com", "api.bseindia.com", "bseindia.com"), UNRESOLVED,
        ("corporate_announcements", "corporate_actions", "financial_statements"),
        retention="not reviewed", use="not reviewed", cost="free; bulk corporate data is licensed",
        evidence="no public bulk-download licence found", domain_suffixes=("bseindia.com",)),
    SourceProfile(
        "upstox_api", ("api.upstox.com", "api-v2.upstox.com", "assets.upstox.com"), PERMITTED,
        ("historical_prices", "daily_market_data", "index_data", "intraday_quotes", "market_depth",
         "instrument_master", "trading_calendar", "corporate_actions", "shareholding", "news",
         "financial_statements_current_undated"),
        retention="long term, no limit, private use",
        use="private, single-user analysis, backtesting, ML research, paper trading; NO redistribution, NO display "
            "to others, raw data never sent to external AI services; fundamentals are current/undated (not PIT); "
            "corporate actions cover only about the trailing 12 months (pilot); no delivery %; delisted history "
            "largely absent (docs/research/eod_source_verification_2026-12-13.md)",
        cost="free (standard plan); Upstox account required",
        evidence="upstox_api_usage_policy.html: 'You do not need a separate NSE, BSE or exchange market data "
                 "licence for private use through Upstox APIs'"),
    SourceProfile(
        "dalalos_api", ("mcp.dalalos.in",), PERMITTED,
        ("financial_statements_versioned", "filing_versions", "corporate_actions", "shareholding", "promoter_pledge",
         "index_events", "price_band_hits", "fo_ban_list_current", "bulk_block_deals", "security_history",
         "identity_history", "market_cap_daily"),
        retention="permanent, private (terms: 'There is no expiry on data you have already retrieved')",
        use="private research, internal tools and models only; NO redistribution or public display (Business+ only, "
            "filings data only); exchange-derived data stays internal; never ground truth for a competing dataset; no "
            "bulk requests outside normal API use or beyond plan limits. V3 (13 Dec 2026): fundamentals UNSUITABLE for "
            "historical research (R1b 88.9% < 98%, R2 78.6% < 95%, delisted 0/40); history is backfill from Sep 2026",
        cost="Rs 699/month Pro: 20,000 REST credits, 120 req/min, 10 years of history",
        evidence="dalalos.in/terms (10 Dec 2026): 'You may use DalalOS's output for your own private research, and "
                 "inside your organisation'; redistribution 'outside your organisation in any form' prohibited; "
                 "results_register V3"),
    SourceProfile(
        "kite_api", ("api.kite.trade",), PERMITTED,
        ("historical_prices", "intraday_quotes", "daily_market_data", "index_data"),
        retention="NO permanent database unless Zerodha expressly permits (terms 4(b))",
        use="personal trading interface; not fully automated trading (2(e))", cost="Rs 500/month (Connect)",
        evidence="kite_terms.html 4(b): 'build databases, or otherwise create permanent copies'"),
    SourceProfile(
        # Official Kite CLI (MIT, 22 Dec 2026), used only through data/kite_cli.py (read-only allowlist).
        # Zerodha's announcement invites scripted reads ("use the output in your own scripts and
        # applications") without a Kite Connect subscription; the Kite API terms on permanent copies
        # still apply to the same content, so retention stays ephemeral.
        "kite_cli", ("api-mobile.kite.trade",), PERMITTED,
        ("intraday_quotes", "market_depth", "historical_prices", "option_chains", "instrument_master"),
        retention="EPHEMERAL: no permanent database unless Zerodha expressly permits (Kite terms 4(b))",
        use="on-demand personal reads via the owner's own interactive session; never orders",
        cost="free (no Kite Connect subscription)",
        evidence="z-connect 'Introducing Kite CLI' 22 Dec 2026 + kite_terms.html 4(b); "
                 "docs/research/kite_cli_evaluation_2026-12-24.md"),
    SourceProfile(
        "google_finance", ("www.google.com", "google.com"), UNRESOLVED, ("intraday_quotes",),
        retention="not reviewed", use="not reviewed", cost="free", evidence="scrape fallback; terms not reviewed"),
    SourceProfile(
        "yahoo_finance", ("query1.finance.yahoo.com", "query2.finance.yahoo.com", "finance.yahoo.com",
                          # yfinance's cookie/consent endpoints (seen 12 Dec from an unguarded process)
                          "fc.yahoo.com", "guce.yahoo.com", "consent.yahoo.com"),
        UNRESOLVED, ("historical_prices", "intraday_quotes"),
        retention="not reviewed", use="not reviewed", cost="free", evidence="terms not reviewed",
        domain_suffixes=("yahoo.com",)),
    SourceProfile(
        "screener", ("www.screener.in", "screener.in"), UNRESOLVED, ("financial_statements",),
        retention="not reviewed", use="not reviewed", cost="free", evidence="terms not reviewed",
        domain_suffixes=("screener.in",)),
    SourceProfile(
        "news_web", ("www.moneycontrol.com", "news.google.com", "html.duckduckgo.com", "api.marketaux.com",
                     "rbi.org.in", "www.pib.gov.in", "www.sebi.gov.in"),
        UNRESOLVED, ("news",), retention="not reviewed", use="not reviewed", cost="varies",
        evidence="terms not reviewed", domain_suffixes=("moneycontrol.com",)),
    SourceProfile(
        # Terms read 12 Dec 2026 (docs/research/cloud_cycle2_research.md). The library page carries only a
        # citation request; the methodology paper speaks of making the factors available "to academics and
        # practitioners". Neither states that automated download for private trading research is allowed.
        "iima_factor_library", ("faculty.iima.ac.in", "web.iima.ac.in"), UNRESOLVED, ("factor_returns",),
        retention="not stated", use="not stated (citation requested; no licence on the page or FAQ)", cost="free",
        evidence="library page: 'Please cite the source of the data as follows'; no terms of use or licence",
        path_prefixes=("/iffm/", "/~iffm/")),
    SourceProfile(
        # Terms read 12 Dec 2026: the data library page states a copyright and no licence or permitted use.
        "french_data_library", ("mba.tuck.dartmouth.edu",), UNRESOLVED, ("factor_returns",),
        retention="not stated", use="not stated", cost="free",
        evidence="data_library.html: 'Copyright Eugene F. Fama and Kenneth R. French'; no terms of use or licence",
        path_prefixes=("/pages/faculty/ken.french/",)),
    SourceProfile(
        "telegram_bot", ("api.telegram.org",), PERMITTED, ("message_delivery",),
        retention="n/a", use="owner's own bot", cost="free", evidence="owner's bot token; not a data source"),
    # Zero external LLM calls in QuantTerm (owner directive 20 Dec 2026, core/llm_policy.py). Every language-model
    # provider is PROHIBITED with its registrable domains, and PROHIBITED is never overridable (decision()).
    *(SourceProfile(
        sid, hosts, PROHIBITED, ("language_model",), retention="n/a",
        use="none: QuantTerm makes no external language-model calls (desk, JARVIS, coach, reports, legacy, jobs)",
        cost="n/a", evidence="owner directive 20 Dec 2026: zero external LLM calls inside QuantTerm",
        domain_suffixes=suffixes)
      for sid, hosts, suffixes in (
        ("deepseek_api", ("api.deepseek.com",), ("deepseek.com",)),
        ("anthropic_api", ("api.anthropic.com",), ("anthropic.com", "claude.ai")),
        ("openai_api", ("api.openai.com",), ("openai.com", "chatgpt.com")),
        ("google_ai_api", ("generativelanguage.googleapis.com", "aiplatform.googleapis.com"), ()),
        ("groq_api", ("api.groq.com",), ("groq.com",)),
        ("mistral_api", ("api.mistral.ai",), ("mistral.ai",)),
        ("openrouter_api", ("openrouter.ai",), ("openrouter.ai",)),
        ("together_api", ("api.together.xyz",), ("together.xyz", "together.ai")),
        ("cohere_api", ("api.cohere.ai", "api.cohere.com"), ("cohere.ai", "cohere.com")),
        ("perplexity_api", ("api.perplexity.ai",), ("perplexity.ai",)),
        ("xai_api", ("api.x.ai",), ("x.ai",)),
        ("huggingface_api", ("api-inference.huggingface.co", "router.huggingface.co"), ("huggingface.co", "hf.co")),
      )),
)


def _match(url: str) -> tuple[SourceProfile | None, float]:
    parts = urlsplit(url)
    # "www.nseindia.com." is the same host as "www.nseindia.com" (review 12 Dec: a trailing dot bypassed the registry)
    host, path = (parts.hostname or "").lower().rstrip("."), parts.path or "/"
    best, strength = None, 0
    for p in SOURCES:
        s = p.matches(host, path)
        if s > strength:
            best, strength = p, s
    return best, strength


def profile_for(url: str) -> SourceProfile | None:
    return _match(url)[0]


def owner_overrides(env: dict | None = None) -> frozenset[str]:
    raw = (env if env is not None else os.environ).get("QT_SOURCE_ALLOW", "")
    return frozenset(s.strip() for s in raw.split(",") if s.strip())


def decision(url: str, *, allow: frozenset[str] | None = None) -> tuple[bool, str, str, str]:
    """(allowed, source_id, status, reason) for one automated request."""
    p, strength = _match(url)
    if p is None:
        return False, "unknown", UNRESOLVED, "host not in the source registry (fail closed)"
    if p.status in ALLOWED_STATUSES:
        return True, p.source_id, p.status, p.evidence
    if p.status == PROHIBITED:
        # PROHIBITED is final: no owner override re-enables it (every external LLM provider, 20 Dec 2026).
        return False, p.source_id, p.status, p.evidence
    if strength < 1:
        # matched only by domain suffix: refused even under an owner override, which covers the registered
        # hosts only (review 13 Dec: an override must not widen to every *.yahoo.com / *.nseindia.com host)
        return False, p.source_id, p.status, "unregistered host in the source's domain (overrides cover listed hosts only)"
    if p.source_id in (owner_overrides() if allow is None else allow):
        return True, p.source_id, p.status, "owner override QT_SOURCE_ALLOW"
    return False, p.source_id, p.status, p.evidence


def require(url: str, *, allow: frozenset[str] | None = None) -> SourceProfile:
    """Raise SourcePermissionBlocked unless ``url`` may be fetched automatically; never fetches.

    Also the defence-in-depth check fetchers call before their own request (25 Dec 2026), so a refused source fails
    even if the process-wide egress guard is absent; refusals feed the guard's counter (status / health)."""
    ok, sid, status, reason = decision(url, allow=allow)
    if not ok:
        try:
            from data import egress_guard as _G
            with _G._LOCK:
                _G.BLOCKED[sid] = _G.BLOCKED.get(sid, 0) + 1
        except Exception:
            pass
        raise SourcePermissionBlocked(url, sid, status, reason)
    return profile_for(url)  # type: ignore[return-value]


def capability_table() -> list[dict]:
    """Which sources can supply each capability, and whether automation is currently allowed."""
    caps = sorted({c for p in SOURCES for c in p.capabilities})
    return [{"capability": c,
             "allowed_sources": [p.source_id for p in SOURCES if c in p.capabilities and p.status in ALLOWED_STATUSES],
             "paused_sources": [p.source_id for p in SOURCES if c in p.capabilities and p.status not in ALLOWED_STATUSES]}
            for c in caps]
