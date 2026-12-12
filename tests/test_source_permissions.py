"""Source permission registry: fail closed, explicit overrides, collector never contacts a paused source."""
from __future__ import annotations

import pytest

from data import source_permissions as SP


def test_nse_rss_is_invited_but_the_nse_website_is_paused():
    ok, sid, status, _ = SP.decision("https://nsearchives.nseindia.com/content/RSS/Financial_Results.xml", allow=frozenset())
    assert (ok, sid, status) == (True, "nse_rss", SP.INVITED_AUTOMATION)
    ok, sid, status, _ = SP.decision("https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_20261130_F_0000.csv.zip",
                                     allow=frozenset())
    assert (ok, sid, status) == (False, "nse_web", SP.UNRESOLVED)
    ok, sid, _, _ = SP.decision("https://www.nseindia.com/api/corporates-pit-gg", allow=frozenset())
    assert (ok, sid) == (False, "nse_web")


def test_unknown_hosts_fail_closed_and_overrides_are_explicit():
    assert SP.decision("https://example-data-vendor.test/x", allow=frozenset())[:3] == (False, "unknown", SP.UNRESOLVED)
    assert SP.decision("https://www.nseindia.com/api/x", allow=frozenset({"nse_web"}))[0] is True
    assert SP.owner_overrides({"QT_SOURCE_ALLOW": " nse_web , bse_web "}) == {"nse_web", "bse_web"}
    assert SP.owner_overrides({}) == frozenset()
    with pytest.raises(SP.SourcePermissionBlocked) as e:
        SP.require("https://www.screener.in/company/TCS/", allow=frozenset())
    assert e.value.source_id == "screener" and "SOURCE_PERMISSION_UNRESOLVED" in str(e.value)


def test_permitted_apis_pass_and_every_capability_has_a_profile():
    assert SP.decision("https://api.upstox.com/v3/historical-candle/x", allow=frozenset())[:3] == (True, "upstox_api", SP.PERMITTED)
    assert SP.decision("https://api.kite.trade/quote", allow=frozenset())[0] is True
    caps = {row["capability"]: row for row in SP.capability_table()}
    for c in ("historical_prices", "daily_market_data", "financial_statements", "corporate_actions",
              "corporate_announcements", "insider_disclosures", "index_data", "intraday_quotes"):
        assert c in caps
    assert caps["financial_statements"]["allowed_sources"] == []           # stated gap: no permitted source today
    assert "upstox_api" in caps["historical_prices"]["allowed_sources"]


def test_collector_http_source_never_contacts_a_paused_source(monkeypatch):
    from research.prospective import collector as c

    monkeypatch.delenv("QT_SOURCE_ALLOW", raising=False)
    src = c.HttpSource(pace_s=0)

    def boom(*a, **k):
        raise AssertionError("network must not be touched for a paused source")

    monkeypatch.setattr(src._r, "get", boom)
    got = src.archive("https://nsearchives.nseindia.com/content/cm/x.zip")
    assert got.status is None and got.error == "SOURCE_PERMISSION_UNRESOLVED:nse_web"
    got = src.api("https://www.nseindia.com/api/corporates-pit-gg", {"index": "equities"})
    assert got.error == "SOURCE_PERMISSION_UNRESOLVED:nse_web"


# ---------------------------------------------------------------- review 9 (QT-06/13)
def test_pit_archive_follows_nse_web_override():
    """QT-06: the collector's own PIT XML host is registered, paused by default, released by the override."""
    from research.prospective import collector as c

    url = c.PIT_XML_PREFIX + "IT_WebXMLFile_1000.xml"
    assert SP.decision(url, allow=frozenset())[:2] == (False, "nse_web")
    assert SP.decision(url, allow=frozenset({"nse_web"}))[:2] == (True, "nse_web")


def test_route_docs_qualify_permission_and_coverage():
    """QT-13: the route documents claim no more than their quoted evidence."""
    from pathlib import Path

    docs = Path(__file__).resolve().parents[1] / "docs" / "research"
    f1 = (docs / "f1_data_routes_2026-11-30.md").read_text()
    upstox = (docs / "upstox_integration_2026-11-30.md").read_text()
    assert "**Allowed:** continued private, non-redistributed analysis" not in f1
    assert "back to 2000 for every ISIN" not in upstox


# ---------------------------------------------------------------- cloud cycle 2 (12 Dec 2026)
def test_factor_libraries_are_registered_and_refused_until_permission_is_settled(monkeypatch):
    """Both public factor libraries publish no licence for automated private use: refused by name."""
    monkeypatch.delenv("QT_SOURCE_ALLOW", raising=False)
    iima = ("https://faculty.iima.ac.in/iffm/Indian-Fama-French-Momentum/DATA/"
            "2025-12_FourFactors_and_Market_Returns_Daily_SurvivorshipBiasAdjusted.csv")
    french = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
              "F-F_Momentum_Factor_daily_CSV.zip")
    assert SP.decision(iima)[:3] == (False, "iima_factor_library", SP.UNRESOLVED)
    assert SP.decision("https://web.iima.ac.in/~iffm/Indian-Fama-French-Momentum/")[:2] == (False, "iima_factor_library")
    assert SP.decision(french)[:3] == (False, "french_data_library", SP.UNRESOLVED)
    # Other pages on the same hosts are not these libraries: unknown, still fail closed.
    assert SP.decision("https://faculty.iima.ac.in/some-other-page")[:2] == (False, "unknown")
    assert SP.decision("https://mba.tuck.dartmouth.edu/admissions")[:2] == (False, "unknown")
    # Only an explicit owner override releases one library, never the other.
    assert SP.decision(iima, allow=frozenset({"iima_factor_library"}))[0] is True
    assert SP.decision(french, allow=frozenset({"iima_factor_library"}))[0] is False
    caps = {row["capability"]: row for row in SP.capability_table()}
    assert caps["factor_returns"]["allowed_sources"] == []
    assert set(caps["factor_returns"]["paused_sources"]) == {"iima_factor_library", "french_data_library"}
