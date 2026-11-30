"""pit_xbrl v3: defects found by the 30 Nov held-filing pilot (878 official filings).

Fixtures copy the structure of real NSE instances: Integrated Filing (in-capmkt,
2025+) and the legacy in-bse-fin quarterly format.
"""
from __future__ import annotations

import pytest

from product.pit_xbrl import PARSER_VERSION, parse_xbrl

NS = ('xmlns:xbrli="http://www.xbrl.org/2003/instance" '
      'xmlns:in-capmkt="http://www.sebi.gov.in/xbrl/2025-01-31/in-capmkt"')


def _ctx(cid, start=None, end=None, instant=None):
    period = (f"<xbrli:instant>{instant}</xbrli:instant>" if instant
              else f"<xbrli:startDate>{start}</xbrli:startDate><xbrli:endDate>{end}</xbrli:endDate>")
    return (f'<xbrli:context id="{cid}"><xbrli:entity><xbrli:identifier scheme="x">1</xbrli:identifier>'
            f"</xbrli:entity><xbrli:period>{period}</xbrli:period></xbrli:context>")


def _fact(tag, ctx, value, unit="INR"):
    return f'<in-capmkt:{tag} contextRef="{ctx}" unitRef="{unit}" decimals="-5">{value}</in-capmkt:{tag}>'


def _doc(*parts):
    return f'<?xml version="1.0"?><xbrli:xbrl {NS}>' + "".join(parts) + "</xbrli:xbrl>"


# Integrated Filing, Q2 FY26: OneD = Jul-Sep quarter, FourD = Apr-Sep YTD. The
# FourD declaration comes AFTER the OneD one, as in the real files.
IF_Q2 = _doc(
    _ctx("OneD", "2025-07-01", "2025-09-30"), _ctx("FourD", "2025-04-01", "2025-09-30"),
    _ctx("OneI", instant="2025-09-30"),
    '<in-capmkt:DateOfStartOfFinancialYear contextRef="OneD">2025-04-01</in-capmkt:DateOfStartOfFinancialYear>',
    '<in-capmkt:DateOfEndOfFinancialYear contextRef="OneD">2026-03-31</in-capmkt:DateOfEndOfFinancialYear>',
    '<in-capmkt:DateOfStartOfReportingPeriod contextRef="OneD">2025-07-01</in-capmkt:DateOfStartOfReportingPeriod>',
    '<in-capmkt:DateOfEndOfReportingPeriod contextRef="OneD">2025-09-30</in-capmkt:DateOfEndOfReportingPeriod>',
    '<in-capmkt:DateOfStartOfReportingPeriod contextRef="FourD">2025-04-01</in-capmkt:DateOfStartOfReportingPeriod>',
    '<in-capmkt:DateOfEndOfReportingPeriod contextRef="FourD">2025-09-30</in-capmkt:DateOfEndOfReportingPeriod>',
    '<in-capmkt:NatureOfReportStandaloneConsolidated contextRef="OneD">Consolidated'
    '</in-capmkt:NatureOfReportStandaloneConsolidated>',
    _fact("RevenueFromOperations", "OneD", "1000000000"), _fact("ProfitLossForPeriod", "OneD", "120000000"),
    _fact("RevenueFromOperations", "FourD", "1900000000"), _fact("ProfitLossForPeriod", "FourD", "230000000"),
    _fact("CashFlowsFromUsedInOperatingActivities", "FourD", "310000000"),
    _fact("CashFlowsFromUsedInInvestingActivities", "FourD", "-90000000"),
)


def test_version_is_v3():
    assert PARSER_VERSION == "pit_xbrl.v3"


def test_period_dates_come_from_the_current_context_not_the_ytd_declaration():
    p = parse_xbrl(IF_Q2)
    # v2 returned 2025-04-01 (the FourD declaration overwrote OneD's).
    assert (p["period_start"], p["period_end"]) == ("2025-07-01", "2025-09-30")
    assert (p["fiscal_year_start"], p["fiscal_year_end"]) == ("2025-04-01", "2026-03-31")
    assert p["current_context"] == "OneD"


def test_ytd_facts_are_separate_and_carry_integrated_filing_cash_flows():
    p = parse_xbrl(IF_Q2)
    assert p["facts"]["revenue"] == pytest.approx(100.0)          # the quarter, crore
    assert p["ytd_facts"]["revenue"] == pytest.approx(190.0)      # Apr-Sep
    assert p["ytd_facts"]["cfo"] == pytest.approx(31.0)
    assert p["ytd_facts"]["cfi"] == pytest.approx(-9.0)
    assert "cfo" not in p["facts"]                                # never a quarterly cash flow
    assert (p["ytd_start"], p["ytd_end"]) == ("2025-04-01", "2025-09-30")


def test_several_tags_for_one_field_resolve_by_priority_not_document_order():
    # Consolidated bank (UNIONBANK pattern): the after-associates figure is
    # written FIRST in the document; v2 kept whichever came last.
    tags = ["ProfitLossAfterTaxesMinorityInterestAndShareOfProfitLossOfAssociates", "ProfitLossForThePeriod"]
    vals = ["50726900000", "50288200000"]
    for order in ((0, 1), (1, 0)):
        doc = _doc(_ctx("OneD", "2025-07-01", "2025-09-30"),
                   _fact("InterestEarned", "OneD", "300000000000"),
                   *[_fact(tags[i], "OneD", vals[i]) for i in order])
        assert parse_xbrl(doc)["facts"]["pat"] == pytest.approx(5028.82)   # TAG_MAP priority
        assert parse_xbrl(doc)["source_tags"]["pat"] == "ProfitLossForThePeriod"


LEGACY_FOURD_ONLY = _doc(
    # Real legacy quirk: the FourD context carries the QUARTER's dates while the
    # declaration and the values are year-to-date.
    _ctx("FourD", "2024-10-01", "2024-12-31"),
    '<in-capmkt:DateOfStartOfReportingPeriod contextRef="OneD">2024-10-01</in-capmkt:DateOfStartOfReportingPeriod>',
    '<in-capmkt:DateOfEndOfReportingPeriod contextRef="OneD">2024-12-31</in-capmkt:DateOfEndOfReportingPeriod>',
    '<in-capmkt:DateOfStartOfReportingPeriod contextRef="FourD">2024-04-01</in-capmkt:DateOfStartOfReportingPeriod>',
    '<in-capmkt:DateOfEndOfReportingPeriod contextRef="FourD">2024-12-31</in-capmkt:DateOfEndOfReportingPeriod>',
    _fact("RevenueFromOperations", "FourD", "13181630000"), _fact("ProfitLossForPeriod", "FourD", "1500000000"),
)


def test_year_to_date_values_are_never_reported_as_the_quarter():
    p = parse_xbrl(LEGACY_FOURD_ONLY)
    # v2 fell back to FourD and reported nine months as the December quarter.
    assert "revenue" not in p["facts"] and not p["ok"]
    assert any("no_current_period_context" in e for e in p["errors"])


def test_fourd_is_used_only_when_its_declared_span_is_the_current_period():
    doc = _doc(
        _ctx("FourD", "2024-10-01", "2024-12-31"),
        '<in-capmkt:DateOfStartOfReportingPeriod contextRef="OneD">2024-10-01</in-capmkt:DateOfStartOfReportingPeriod>',
        '<in-capmkt:DateOfEndOfReportingPeriod contextRef="OneD">2024-12-31</in-capmkt:DateOfEndOfReportingPeriod>',
        '<in-capmkt:DateOfStartOfReportingPeriod contextRef="FourD">2024-10-01</in-capmkt:DateOfStartOfReportingPeriod>',
        '<in-capmkt:DateOfEndOfReportingPeriod contextRef="FourD">2024-12-31</in-capmkt:DateOfEndOfReportingPeriod>',
        _fact("RevenueFromOperations", "FourD", "5481780000"),
    )
    p = parse_xbrl(doc)
    assert p["current_context"] == "FourD" and p["facts"]["revenue"] == pytest.approx(548.178)
    assert (p["period_start"], p["period_end"]) == ("2024-10-01", "2024-12-31")
    assert p["ytd_facts"] == {}


# ---------------------------------------------------------------- review QT-C5 (cycle 5)
def test_partial_fourd_declaration_cannot_promote_ytd():
    """QT-C5-01: a FourD declaration missing its end must not let context dates stand in."""
    end = ('<in-capmkt:DateOfEndOfReportingPeriod contextRef="FourD">'
           '2024-12-31</in-capmkt:DateOfEndOfReportingPeriod>')
    p = parse_xbrl(LEGACY_FOURD_ONLY.replace(end, ""))
    assert not p["numbers_parsed"] and "revenue" not in p["facts"]
    assert p["ytd_facts"]["revenue"] == pytest.approx(1318.163)
