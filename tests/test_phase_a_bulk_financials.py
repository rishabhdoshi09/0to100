from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from research import registry
from scripts import phase_a_bulk_financials as bulk

SYMBOL = "HDFCBANK"
URL = "https://archives.nseindia.com/corporate/xbrl/example.xml"
XML = b"""<xbrl xmlns:iso4217="http://www.xbrl.org/2003/iso4217">
<Symbol>HDFCBANK</Symbol>
<NatureOfReportStandaloneConsolidated>Consolidated</NatureOfReportStandaloneConsolidated>
<context id="OneD"><period><startDate>2024-10-01</startDate><endDate>2024-12-31</endDate></period></context>
<unit id="INR"><measure>iso4217:INR</measure></unit>
<RevenueFromOperations contextRef="OneD" unitRef="INR">700000000</RevenueFromOperations>
</xbrl>"""


def listing(**changes):
    return {
        "symbol": SYMBOL, "period": "Quarterly", "consolidated": "Consolidated",
        "cumulative": "Non-Cumulative", "toDate": "31-Dec-2024",
        "broadCastDate": "17-Jan-2025 18:30:00", "xbrl": URL, **changes,
    }


def test_xbrl_requires_issuer_quarter_basis_and_currency():
    assert bulk._qualified(XML, SYMBOL, "2024-12-31")["revenue_crore"] == 70
    for change in (
        XML.replace(b"HDFCBANK", b"WRONG"),
        XML.replace(b"iso4217:INR", b"iso4217:USD"),
        XML.replace(b"2024-10-01", b"2024-04-01"),
        XML.replace(b"Consolidated", b"Standalone"),
        b"<!DOCTYPE xbrl>" + XML,
    ):
        with pytest.raises(ValueError):
            bulk._qualified(change, SYMBOL, "2024-12-31")


def test_exchange_row_requires_broadcast_and_exact_allowed_attachment():
    days = ["2025-01-17", "2025-01-20"]
    entry = list(bulk._listing_entries([listing()], SYMBOL, days, set()))[0][2]
    assert entry["earliest_actionable_daily_session"] == "2025-01-20"
    for change in (
        {"broadCastDate": None, "filingDate": "17-Jan-2025 18:30:00"},
        {"broadCastDate": "01-Nov-2025 08:00:00"},
        {"xbrl": URL.replace("archives.nseindia.com", "example.com")},
        {"cumulative": "Cumulative"},
    ):
        assert not list(bulk._listing_entries([listing(**change)], SYMBOL, days, set()))


def test_checkpoint_stops_on_rate_limit_and_resumes_cached_listing(monkeypatch):
    import json

    with TemporaryDirectory(dir="/tmp") as scratch:
        root = Path(scratch).resolve()
        monkeypatch.setenv("QT_RUNTIME_ROOT", str(root))
        monkeypatch.setattr(registry, "_DB_PATH", root / "experiments.sqlite")
        cohort = {"symbols": [SYMBOL]}
        binding = {"sessions": ["2025-01-17", "2025-01-20", "2025-11-01"], "calendar_manifest": {}}
        monkeypatch.setattr(bulk, "frozen_cohort", lambda *_: (cohort, binding))
        monkeypatch.setattr(bulk.readiness, "documented_special_sessions", lambda _: set())
        missing = URL.replace("example", "absent")
        calls = []

        def fetch(_, url, _size):
            calls.append(url)
            if url == missing:
                raise bulk.ArtifactUnavailable("HTTP 404")
            if url == URL:
                if calls.count(URL) == 1:
                    raise bulk.SourceBlocked("HTTP 429")
                return XML
            return json.dumps([listing(xbrl=missing), listing()]).encode()

        monkeypatch.setattr(bulk, "_fetch", fetch)
        base, frontier = root / "base", root / "frontier"
        blocked = bulk.run(base, frontier)
        assert blocked["attempts"][SYMBOL]["filings"][0]["quarantined"] == "HTTP 404"
        assert "429" in blocked["source_blocked"]
        assert bulk.run(base, frontier) == blocked
        finished = bulk.run(base, frontier, retry_source=True)
        assert finished["attempts"][SYMBOL]["complete"]
        assert calls.count(missing) == 1
        assert len(calls) == 4
        rows = bulk.warehouse.get_evidence_raw(SYMBOL, path=root / "financial-pit.db")
        assert len(rows) == 1
        assert rows[0]["pit_status"] == "PIT_UNVERIFIED"
        assert rows[0]["reason_code"] == "HISTORICAL_ATTACHMENT_VERSION_UNVERIFIED"
        assert not rows[0]["available_from"]
        assert bulk.run(base, frontier) == finished
