"""research.fundamentals.pit_facts: clocks, lineage, checks; never a stand-in revision."""
from __future__ import annotations

from datetime import date, datetime

import pytest

from research.fundamentals import pit_facts as pf

NS = ('xmlns:xbrli="http://www.xbrl.org/2003/instance" '
      'xmlns:in-capmkt="http://www.sebi.gov.in/xbrl/2025-01-31/in-capmkt"')


def _xml(start="2025-07-01", end="2025-09-30", nature="Standalone", **facts):
    base = {"RevenueFromOperations": 1_000_000_000, "OtherIncome": 50_000_000, "Income": 1_050_000_000,
            "Expenses": 900_000_000, "ProfitBeforeExceptionalItemsAndTax": 150_000_000,
            "ExceptionalItemsBeforeTax": 0, "ProfitBeforeTax": 150_000_000, "CurrentTax": 30_000_000,
            "DeferredTax": 8_000_000, "TaxExpense": 38_000_000,
            "ProfitLossForPeriodFromContinuingOperations": 112_000_000, "ProfitLossForPeriod": 112_000_000}
    base.update(facts)
    body = "".join(f'<in-capmkt:{k} contextRef="OneD" unitRef="INR" decimals="-5">{v}</in-capmkt:{k}>'
                   for k, v in base.items() if v is not None)
    eps = base.get("eps", 11.2)
    return (f'<?xml version="1.0"?><xbrli:xbrl {NS}>'
            f'<xbrli:context id="OneD"><xbrli:entity><xbrli:identifier scheme="x">1</xbrli:identifier></xbrli:entity>'
            f'<xbrli:period><xbrli:startDate>{start}</xbrli:startDate><xbrli:endDate>{end}</xbrli:endDate></xbrli:period>'
            f'</xbrli:context>'
            f'<in-capmkt:NatureOfReportStandaloneConsolidated contextRef="OneD">{nature}</in-capmkt:NatureOfReportStandaloneConsolidated>'
            f'<in-capmkt:BasicEarningsLossPerShareFromContinuingAndDiscontinuedOperations contextRef="OneD" '
            f'unitRef="INRPerShare" decimals="2">{eps}</in-capmkt:BasicEarningsLossPerShareFromContinuingAndDiscontinuedOperations>'
            f'{body}</xbrli:xbrl>').encode()


def _legacy(seq="1", dis="05-Nov-2025 17:03:35", to="30-Sep-2025", frm="01-Jul-2025", basis="Non-Consolidated", **kw):
    r = {"symbol": "ABC", "isin": "INE000A01019", "fromDate": frm, "toDate": to, "consolidated": basis,
         "exchdisstime": dis, "broadCastDate": "05-Nov-2025 17:00:23", "filingDate": "05-Nov-2025 17:01",
         "seqNumber": seq, "xbrl": f"https://nsearchives.nseindia.com/corporate/xbrl/X_{seq}.xml"}
    r.update(kw)
    return pf.legacy_listing_row(r)


def test_legacy_clock_is_exchange_dissemination():
    row = _legacy()
    assert row.public_time == datetime(2025, 11, 5, 17, 3, 35) and row.public_time_source == "exchdisstime"
    assert row.basis == "Standalone" and row.flagged_revision is None


def test_legacy_row_without_dissemination_is_excluded_not_backdated():
    row = _legacy(dis=None)
    assert row.public_time == datetime(2025, 11, 5, 17, 1)          # the LATER of broadcast and filing
    rec = pf.filing_record(row, _xml())
    assert rec["status"] == pf.EXCLUDED and "CLOCK_NOT_DISSEMINATION" in rec["reasons"]


def test_placeholder_xbrl_link_is_empty():
    assert _legacy(xbrl="https://nsearchives.nseindia.com/corporate/xbrl/-").xbrl_url == ""


def test_integrated_revision_clock_is_revised_date():
    row = pf.integrated_listing_row({"symbol": "eimcoeleco", "qe_Date": "31-MAR-2025", "type_Sub": "Revision",
                                     "broadcast_Date": None, "revised_Date": "07-JUL-2025 11:43:40",
                                     "consolidated": "Standalone", "seq_Id": "9"})
    assert row.flagged_revision is True and row.public_time == datetime(2025, 7, 7, 11, 43, 40)
    assert row.public_time_source == "revised_Date" and row.symbol == "EIMCOELECO"


def test_good_filing_is_ok_in_crore_with_period_length():
    rec = pf.filing_record(_legacy(), _xml())
    assert rec["status"] == pf.OK, rec["reasons"]
    assert rec["facts"]["revenue"] == pytest.approx(100.0) and rec["months"] == 3
    assert all(rec["identity_checks"].values()) and len(rec["identity_checks"]) >= 4


def test_identity_failure_excludes_the_first_release():
    # SKIPPER pattern: PAT from continuing operations above PBT in the instance.
    rec = pf.filing_record(_legacy(), _xml(ProfitLossForPeriodFromContinuingOperations=1_260_130_000))
    assert rec["status"] == pf.EXCLUDED and "IDENTITY_FAILED" in rec["reasons"]
    assert rec["identity_checks"]["continuing=pbt-tax"] is False


def test_period_and_basis_must_match_the_listing():
    rec = pf.filing_record(_legacy(to="30-Jun-2025"), _xml())
    assert "PERIOD_END_MISMATCH" in rec["reasons"]
    rec = pf.filing_record(_legacy(basis="Consolidated"), _xml(nature="Standalone"))
    assert "BASIS_MISMATCH" in rec["reasons"]


def test_eps_written_as_zero_is_missing_not_zero():
    rec = pf.filing_record(_legacy(), _xml(eps=0.0))
    assert "basic_eps" not in rec["facts"] and "EPS_ZERO_WITH_PROFIT" in rec["flags"]
    assert rec["facts"]["pat"] == pytest.approx(11.2)                # other facts untouched


def _rec(seq, dis, xml=None, **kw):
    return pf.filing_record(_legacy(seq=seq, dis=dis, **kw), xml or _xml())


def test_later_legacy_row_is_a_version_and_identical_bytes_are_not():
    first = _rec("1", "05-Nov-2025 17:03:35")
    refile = _rec("2", "05-Nov-2025 18:00:00")                         # same bytes
    revised = _rec("3", "20-Nov-2025 10:00:00", _xml(RevenueFromOperations=1_100_000_000,
                                                     Income=1_150_000_000, Expenses=1_000_000_000))
    entry = pf.first_release_table([revised, refile, first])[("ABC", date(2025, 9, 30), "Standalone")]
    assert entry["original"]["seq"] == "1" and entry["status"] == pf.OK
    assert [v["seq"] for v in entry["versions"]] == ["3"] and entry["n_refiles_identical"] == 1


def test_excluded_original_is_never_replaced_by_a_clean_revision():
    bad = _rec("1", "05-Nov-2025 17:03:35", _xml(ProfitLossForPeriodFromContinuingOperations=1_260_130_000))
    fixed = _rec("2", "20-Nov-2025 10:00:00")
    entry = pf.first_release_table([fixed, bad])[("ABC", date(2025, 9, 30), "Standalone")]
    assert entry["status"] == pf.EXCLUDED and entry["original"]["seq"] == "1"
    assert pf.known_at({("ABC", date(2025, 9, 30), "Standalone"): entry}, "ABC", "Standalone",
                       datetime(2026, 1, 1)) == []


def test_two_different_originals_at_one_clock_are_ambiguous():
    a = _rec("1", "05-Nov-2025 17:03:35")
    b = _rec("2", "05-Nov-2025 17:03:35", _xml(RevenueFromOperations=900_000_000, Income=950_000_000,
                                                Expenses=800_000_000))
    assert pf.first_release_table([a, b])[("ABC", date(2025, 9, 30), "Standalone")]["status"] == "AMBIGUOUS"


def test_revision_without_its_original_gives_no_value():
    row = pf.integrated_listing_row({"symbol": "ABC", "qe_Date": "30-SEP-2025", "type_Sub": "Revision",
                                     "revised_Date": "20-NOV-2025 10:00:00", "consolidated": "Standalone",
                                     "seq_Id": "5"})
    t = pf.first_release_table([pf.filing_record(row, _xml())])
    assert t[("ABC", date(2025, 9, 30), "Standalone")]["status"] == "NO_ORIGINAL"
    assert pf.known_at(t, "ABC", "Standalone", datetime(2026, 1, 1)) == []


def test_known_at_is_strictly_before_the_clock_and_history_keeps_gaps():
    recs = [_rec("1", "05-Aug-2025 17:00:00", _xml("2025-04-01", "2025-06-30"), frm="01-Apr-2025", to="30-Jun-2025"),
            _rec("2", "05-Feb-2026 17:00:00", _xml("2025-10-01", "2025-12-31"), frm="01-Oct-2025", to="31-Dec-2025")]
    t = pf.first_release_table(recs)
    assert [r["seq"] for r in pf.known_at(t, "ABC", "Standalone", datetime(2026, 2, 5, 17, 0, 0))] == ["1"]
    rows = pf.known_at(t, "ABC", "Standalone", datetime(2026, 3, 1))
    hist = pf.seasonal_history(rows, "revenue")
    assert [v for _, v in hist] == [pytest.approx(100.0), None, pytest.approx(100.0)]   # Sep-25 quarter missing


def _q(seq, dis, start, end, ytd_start=None, ytd=None, **facts):
    xml = _xml(start, end, **facts).decode()
    if ytd is not None:
        ctx = (f'<xbrli:context id="FourD"><xbrli:entity><xbrli:identifier scheme="x">1</xbrli:identifier>'
               f'</xbrli:entity><xbrli:period><xbrli:startDate>{ytd_start}</xbrli:startDate>'
               f'<xbrli:endDate>{end}</xbrli:endDate></xbrli:period></xbrli:context>')
        vals = "".join(f'<in-capmkt:{k} contextRef="FourD" unitRef="INR" decimals="-5">{v}</in-capmkt:{k}>'
                       for k, v in ytd.items())
        fy = (f'<in-capmkt:DateOfStartOfFinancialYear contextRef="OneD">{ytd_start}'
              f'</in-capmkt:DateOfStartOfFinancialYear>')
        xml = xml.replace("</xbrli:xbrl>", ctx + fy + vals + "</xbrli:xbrl>")
    else:
        xml = xml.replace("</xbrli:xbrl>", f'<in-capmkt:DateOfStartOfFinancialYear contextRef="OneD">{start}'
                                           f'</in-capmkt:DateOfStartOfFinancialYear></xbrli:xbrl>')
    d = lambda s: datetime.strptime(s, "%Y-%m-%d").strftime("%d-%b-%Y")
    return pf.filing_record(_legacy(seq=seq, dis=dis, frm=d(start), to=d(end)), xml.encode())


def test_ytd_continuity_uses_previous_quarter_and_flags_disagreement():
    q1 = _q("1", "05-Aug-2025 17:00:00", "2025-04-01", "2025-06-30")                          # Q1: quarter = YTD
    q2 = _q("2", "05-Nov-2025 17:00:00", "2025-07-01", "2025-09-30", "2025-04-01",
            {"RevenueFromOperations": 2_000_000_000, "ProfitBeforeTax": 300_000_000, "ProfitLossForPeriod": 224_000_000})
    assert pf.ytd_continuity(q1, q2) == {"revenue": True, "pbt": True, "pat": True}
    bad = _q("3", "05-Nov-2025 17:00:00", "2025-07-01", "2025-09-30", "2025-04-01",
             {"RevenueFromOperations": 2_600_000_000, "ProfitBeforeTax": 300_000_000, "ProfitLossForPeriod": 224_000_000})
    assert pf.ytd_continuity(q1, bad)["revenue"] is False


def test_ytd_continuity_refuses_non_adjacent_or_future_previous():
    q1 = _q("1", "05-Aug-2025 17:00:00", "2025-04-01", "2025-06-30")
    q3 = _q("3", "05-Feb-2026 17:00:00", "2025-10-01", "2025-12-31", "2025-04-01",
            {"RevenueFromOperations": 3_000_000_000})
    assert pf.ytd_continuity(q1, q3) is None                                  # Sep quarter missing
    late_q1 = _q("1", "05-Dec-2025 17:00:00", "2025-04-01", "2025-06-30")
    q2 = _q("2", "05-Nov-2025 17:00:00", "2025-07-01", "2025-09-30", "2025-04-01",
            {"RevenueFromOperations": 2_000_000_000})
    assert pf.ytd_continuity(late_q1, q2) is None                             # not public yet


# ---------------------------------------------------------------- review QT-C5 (cycle 5)
def test_malformed_original_still_blocks_legacy_revision():
    """QT-C5-02: lineage comes from the listing, so an unparseable original keeps its key."""
    original = pf.filing_record(_legacy(seq="1"), b"<broken")
    revision = _rec("2", "20-Nov-2025 10:00:00")
    table = pf.first_release_table([revision, original])
    key = ("ABC", date(2025, 9, 30), "Standalone")
    assert table[key]["status"] == pf.EXCLUDED and table[key]["original"]["seq"] == "1"
    assert pf.known_at(table, "ABC", "Standalone", datetime(2026, 1, 1)) == []


def test_continuity_cannot_certify_different_or_unknown_ytd_spans():
    """QT-C5-08: two unknown fiscal years are not the same fiscal year."""
    previous = _q("1", "05-Nov-2025 17:00:00", "2025-07-01", "2025-09-30",
                  "2025-01-01", {"RevenueFromOperations": 2_000_000_000})
    current = _q("2", "05-Feb-2026 17:00:00", "2025-10-01", "2025-12-31",
                 "2025-04-01", {"RevenueFromOperations": 3_000_000_000})
    previous["fiscal_year_start"] = current["fiscal_year_start"] = None
    assert pf.ytd_continuity(previous, current) is None


def test_a_lineage_member_without_a_clock_withholds_the_key():
    clean = _rec("2", "20-Nov-2025 10:00:00")
    no_clock = pf.filing_record(_legacy(seq="1", dis=None, broadCastDate=None, filingDate=None), _xml())
    assert no_clock["public_time"] is None
    t = pf.first_release_table([clean, no_clock])
    assert t[("ABC", date(2025, 9, 30), "Standalone")]["status"] == "UNORDERED_LINEAGE"
    assert pf.known_at(t, "ABC", "Standalone", datetime(2026, 1, 1)) == []


def test_earnings_measure_follows_the_preregistered_rule():
    rec = _rec("1", "05-Nov-2025 17:03:35")
    assert pf.earnings_measure(rec) == (pytest.approx(15.0), "PBT_BEFORE_EXCEPTIONAL")
    no_line = pf.filing_record(_legacy(seq="2"), _xml(ProfitBeforeExceptionalItemsAndTax=None, ExceptionalItemsBeforeTax=None))
    assert pf.earnings_measure(no_line) == (pytest.approx(15.0), "PBT_NO_EXCEPTIONAL_LINE")
    has_exc = pf.filing_record(_legacy(seq="3"), _xml(ProfitBeforeExceptionalItemsAndTax=None, ExceptionalItemsBeforeTax=-20_000_000,
                                                      ProfitBeforeTax=130_000_000))
    assert pf.earnings_measure(has_exc) == (None, "NO_PRE_EXCEPTIONAL_MEASURE")     # never swapped for post-exceptional PBT


def test_quality_grade_is_fixed_and_transparent():
    good = _rec("1", "05-Nov-2025 17:03:35")
    assert pf.quality_grade(good, {"revenue": True, "pat": True})["grade"] == "A"
    assert pf.quality_grade(good, None)["grade"] == "B"
    assert pf.quality_grade(good, {"revenue": False})["grade"] == "B"
    bad = _rec("2", "05-Nov-2025 17:03:35", _xml(ProfitLossForPeriodFromContinuingOperations=1_260_130_000))
    assert pf.quality_grade(bad)["grade"] == "D"
    late_clock = pf.filing_record(_legacy(seq="4", dis=None), _xml())
    assert pf.quality_grade(late_clock)["grade"] == "D"                              # excluded: not a dissemination clock


# ---------------------------------------------------------------- review 9 (QT-08)
def test_unreadable_exceptional_line_blocks_pbt_fallback():
    """QT-08: a present-but-unreadable exceptional-item line is not 'no line'."""
    rec = pf.filing_record(_legacy(), _xml(
        ProfitBeforeExceptionalItemsAndTax=None,
        ExceptionalItemsBeforeTax=" ",
    ))
    assert pf.earnings_measure(rec)[0] is None
    assert pf.earnings_measure(rec)[1] == "EXCEPTIONAL_LINE_UNREADABLE"
    assert rec["unreadable_fields"] == ["exceptional_items"]
    assert "exceptional_items" not in rec["facts"]                  # facts are unchanged: never filled


def test_absent_exceptional_line_still_permits_the_pbt_fallback():
    rec = pf.filing_record(_legacy(), _xml(ProfitBeforeExceptionalItemsAndTax=None, ExceptionalItemsBeforeTax=None))
    assert rec["unreadable_fields"] == []
    assert pf.earnings_measure(rec) == (pytest.approx(15.0), "PBT_NO_EXCEPTIONAL_LINE")


def test_unreadable_pre_exceptional_line_is_recorded_and_never_replaced():
    rec = pf.filing_record(_legacy(), _xml(ProfitBeforeExceptionalItemsAndTax="n/a"))
    assert rec["unreadable_fields"] == ["pbt_before_exceptional"]
    assert pf.earnings_measure(rec) == (None, "NO_PRE_EXCEPTIONAL_MEASURE")


def test_a_field_filled_by_another_tag_is_not_unreadable():
    rec = pf.filing_record(_legacy(), _xml(NetCashFlowsFromUsedInOperatingActivities=" ",
                                           CashFlowsFromUsedInOperatingActivities=50_000_000))
    assert "cfo" in rec["facts"] and "cfo" not in rec["unreadable_fields"]


def test_a_record_without_presence_evidence_cannot_prove_absence():
    rec = pf.filing_record(_legacy(), _xml(ProfitBeforeExceptionalItemsAndTax=None, ExceptionalItemsBeforeTax=None))
    legacy = {k: v for k, v in rec.items() if k != "unreadable_fields"}
    assert pf.earnings_measure(legacy) == (None, "PRESENCE_NOT_RECORDED")
