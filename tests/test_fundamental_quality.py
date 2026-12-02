"""Fundamental quality features: point in time, union history, no imputation, signed theme composites."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import math
import pytest

from research.learning import fundamental_quality as Q
from research.sources import upstox_fundamentals as F

IST = timezone(timedelta(hours=5, minutes=30))
T0 = datetime(2026, 12, 8, 18, tzinfo=IST)
YEARS = ["Mar 2024", "Mar 2025", "Mar 2026"]


def _hist(values, periods):
    return [{"period": p, "value": v} for p, v in zip(periods, values)]


def _put(st, isin, key, data, at):
    kind, params = Q.KINDS[key]
    st.put(F.series_id(isin, kind, params), isin, kind, params, data, {}, at)


def _firm(st, isin, *, pat, cfo, ta, ec=(10, 10, 10), financial=False, at=T0, rev=(100, 110, 120),
          op=(10, 12, 14), tl=(50, 50, 50), with_cf=True, stype=None):
    typed = {"type": stype} if stype else {}
    _put(st, isin, "is_y", {**typed, "income_statement": [{"category": "revenue", "history": _hist(rev, YEARS)},
                                                 {"category": "operating_profit", "history": _hist(op, YEARS)},
                                                 {"category": "net_profit", "history": _hist(pat, YEARS)}],
                            "full_statement": [{"particular": "Profit Before Tax", "history": _hist([p * 1.3 for p in pat], YEARS)},
                                               {"particular": "Tax", "history": _hist([p * 0.3 for p in pat], YEARS)},
                                               {"particular": "Profit After Tax", "history": _hist(pat, YEARS)}]}, at)
    full = [{"particular": "Equity Capital", "history": _hist(ec, YEARS)},
            {"particular": "Non-Current Liabilities", "history": _hist([20, 20, 18], YEARS)}]
    if not financial:
        full += [{"particular": "Current Assets", "history": _hist([40, 42, 46], YEARS)},
                 {"particular": "Current Liabilities", "history": _hist([20, 20, 20], YEARS)}]
    _put(st, isin, "bs", {**typed, "history": [{"period": p, "total_asset": a, "total_liability": l}
                                                for p, a, l in zip(YEARS, ta, tl)], "full_statement": full}, at)
    if not with_cf:
        return
    _put(st, isin, "cf", {**typed, "cash_flow": [{"category": "operating", "history": _hist(cfo, YEARS)},
                                        {"category": "investing", "history": _hist([-5, -5, -6], YEARS)},
                                        {"category": "financing", "history": _hist([-2, -2, -3], YEARS)}]}, at)


@pytest.fixture
def store(tmp_path):
    return F.SnapshotStore(tmp_path / "fund")


def test_accruals_asset_growth_and_fscore(store):
    _firm(store, "INE001", pat=(8, 9, 10), cfo=(9, 11, 14), ta=(100, 110, 120))      # cash-rich, slow growth
    _firm(store, "INE002", pat=(8, 9, 10), cfo=(2, 1, 0), ta=(100, 150, 220))        # accrual-heavy, fast growth
    f = Q.features(store.root, ["INE001", "INE002"], T0)
    assert f.loc["INE001", "accruals"] == pytest.approx((10 - 14) / 115)
    assert f.loc["INE002", "asset_growth"] == pytest.approx(220 / 150 - 1)
    assert f.loc["INE001", "fscore"] > f.loc["INE002", "fscore"]
    c = Q.composite_scores(f)
    assert c.loc["INE001", "QF1_earnings_quality"] > c.loc["INE002", "QF1_earnings_quality"]
    assert c.loc["INE001", "QF2_conservative_investment"] > c.loc["INE002", "QF2_conservative_investment"]


def test_financial_firms_get_no_cash_flow_features(store):
    _firm(store, "INEBANK", pat=(8, 9, 10), cfo=(-50, 80, -30), ta=(1000, 1100, 1200), financial=True)
    f = Q.features(store.root, ["INEBANK"], T0)
    assert f.loc["INEBANK", "financial"] == 1 and math.isnan(f.loc["INEBANK", "accruals"])
    assert math.isnan(f.loc["INEBANK", "fscore"]) and not math.isnan(f.loc["INEBANK", "op_prof"])


def test_nothing_observed_after_the_freeze_is_used_and_restatements_count_only_once_seen(store):
    _firm(store, "INE001", pat=(8, 9, 10), cfo=(9, 11, 14), ta=(100, 110, 120), at=T0 + timedelta(hours=1))
    early = Q.features(store.root, ["INE001"], T0)
    assert list(early.columns) == list(Q.FEATURE_COLUMNS) and early.loc["INE001"].isna().all()
    _firm(store, "INE003", pat=(8, 9, 10), cfo=(9, 11, 14), ta=(100, 110, 120), at=T0 - timedelta(days=2))
    _firm(store, "INE003", pat=(8, 9, 10), cfo=(9, 11, 4), ta=(100, 110, 120), at=T0 + timedelta(days=1))
    before = Q.features(store.root, ["INE003"], T0).loc["INE003", "accruals"]
    after = Q.features(store.root, ["INE003"], T0 + timedelta(days=2)).loc["INE003", "accruals"]
    assert before == pytest.approx((10 - 14) / 115) and after == pytest.approx((10 - 4) / 115)


def _q_response(periods_q, rev, np_q, years_a, pat_a, eps_a, *, stype="consolidated"):
    """The real shape: quarterly SUMMARY lines, and an ANNUAL full statement inside the same response."""
    return {"type": stype, "units_in": "crore",
            "income_statement": [{"category": "revenue", "history": _hist(rev, periods_q)},
                                 {"category": "net_profit", "history": _hist(np_q, periods_q)}],
            "full_statement": [{"particular": "Profit After Tax", "history": _hist(pat_a, years_a)},
                               {"particular": "EPS - Basic", "history": _hist(eps_a, years_a)},
                               {"particular": "Tax", "history": _hist([p * 0.25 for p in pat_a], years_a)}]}


Q_OLD = ["Dec 2024", "Mar 2025", "Jun 2025", "Sep 2025"]
Q_NEW = ["Dec 2025", "Mar 2026", "Jun 2026", "Sep 2026"]
A4 = ["Mar 2023", "Mar 2024", "Mar 2025", "Mar 2026"]


def test_quarterly_summary_and_the_annual_full_statement_are_never_mixed(store):
    # P1: "Mar 2026" is both a quarter (summary lines) and a fiscal year (full statement) in one response
    _put(store, "INE001", "is_q", _q_response(Q_OLD, [100, 90, 95, 105], [10, 9, 9, 11], A4, [30, 35, 40, 45],
                                              [3.0, 3.5, 4.0, 4.5]), T0 - timedelta(days=300))
    _put(store, "INE001", "is_q", _q_response(Q_NEW, [130, 95, 105, 120], [12, 7, 11, 13], A4, [30, 35, 40, 45],
                                              [3.0, 3.5, 4.0, 4.5]), T0 - timedelta(days=1))
    _firm(store, "INE001", pat=(40, 41, 45), cfo=(9, 11, 14), ta=(100, 110, 120), at=T0 - timedelta(days=1),
          stype="consolidated")
    d = Q.as_observed(store.root, ["INE001"], T0)["INE001"]
    assert "fs:Profit After Tax" not in d[("is_q", "consolidated")]["Mar 2026"]        # the quarter stays a quarter
    assert d[("is_q", "consolidated")]["Mar 2026"]["net_profit"] == 7
    f = Q.features(store.root, ["INE001"], T0)
    assert f.loc["INE001", "rev_yoy"] == pytest.approx(120 / 105 - 1)                  # Sep 2026 vs Sep 2025
    assert f.loc["INE001", "np_yoy_to_assets"] == pytest.approx((13 - 11) / 120)
    assert f.loc["INE001", "roa_q"] == pytest.approx(13 / 120)                         # quarterly net profit
    one = Q.features(store.root, ["INE001"], T0 - timedelta(days=30))
    assert math.isnan(one.loc["INE001", "rev_yoy"])                                    # one response: no year-ago


def test_statement_types_are_never_spliced(store):
    # P3: a standalone history and a consolidated one for the same name: consolidated is used throughout
    _put(store, "INE001", "is_q", _q_response(Q_OLD, [1, 1, 1, 50], [1, 1, 1, 5], A4, [3, 3, 3, 3], [9, 9, 9, 9],
                                              stype="standalone"), T0 - timedelta(days=300))
    _put(store, "INE001", "is_q", _q_response(Q_NEW, [130, 95, 105, 120], [12, 7, 11, 13], A4, [30, 35, 40, 45],
                                              [3.0, 3.5, 4.0, 4.5]), T0 - timedelta(days=1))
    f = Q.features(store.root, ["INE001"], T0)
    assert f.loc["INE001", "statement_type_consolidated"] == 1.0
    assert math.isnan(f.loc["INE001", "rev_yoy"])            # the year-ago quarter exists only as STANDALONE


def test_dilution_uses_only_the_latest_restated_pair(store):
    # P4: the older years sit on the pre-bonus basis (half the implied shares), the latest pair is restated
    _put(store, "INE001", "is_q", _q_response(Q_NEW, [1] * 4, [1] * 4, A4, [30, 35, 40, 42], [6.0, 7.0, 4.0, 4.0]),
         T0 - timedelta(days=1))
    f = Q.features(store.root, ["INE001"], T0)
    assert f.loc["INE001", "share_issuance_1y"] == pytest.approx(math.log((42 / 4.0) / (40 / 4.0)))
    # a split-like ratio in the latest pair (an unrestated corporate action) is refused, never scored as issuance
    _put(store, "INE002", "is_q", _q_response(Q_NEW, [1] * 4, [1] * 4, A4, [30, 35, 40, 40], [6.0, 7.0, 8.0, 1.6]),
         T0 - timedelta(days=1))
    assert Q.latest_pair_issuance(Q.as_observed(store.root, ["INE002"], T0)["INE002"], "consolidated") \
        == (pytest.approx(float("nan"), nan_ok=True), "SPLIT_OR_BONUS_LIKE_RATIO")
    # EPS published to 2 decimals: a small EPS is refused (0.05 vs a true 0.054 would fake 7.7% issuance)
    _put(store, "INE003", "is_q", _q_response(Q_NEW, [1] * 4, [1] * 4, A4, [1, 1, 1.08, 1.08], [0.05, 0.05, 0.054, 0.05]),
         T0 - timedelta(days=1))
    f = Q.features(store.root, ["INE002", "INE003"], T0)
    assert f[["share_issuance_1y"]].isna().all().all()


def test_fscore_skips_missing_inputs_instead_of_failing_them(store):
    # M5: a firm without a served cash-flow statement must not lose the two CFO tests as failures
    for isin, with_cf in (("INE001", True), ("INE002", False)):
        _firm(store, isin, pat=(8, 9, 10), cfo=(9, 11, 14), ta=(100, 110, 120), at=T0 - timedelta(days=1),
              with_cf=with_cf)
        _put(store, isin, "is_q", {"income_statement": [], "full_statement": [
            {"particular": "Profit After Tax", "history": _hist([8, 9, 10], YEARS)},
            {"particular": "EPS - Basic", "history": _hist([8.0, 9.0, 10.0], YEARS)}]}, T0 - timedelta(days=1))
    f = Q.features(store.root, ["INE001", "INE002"], T0)
    # all tests pass except asset turnover (flat): 8 of 9 with cash flow; 6 of the 7 computable tests without
    assert f.loc["INE001", "fscore"] == pytest.approx(8.0)
    assert f.loc["INE002", "fscore"] == pytest.approx(6 / 7 * 9)          # the old code gave 6.0 (CFO = failed)
    assert Q._test(lambda: float("nan") > 0, float("nan")) is None


def test_non_consecutive_fiscal_years_are_not_called_year_on_year(store):
    # M8: FY2025 missing -> a two-year change must not be reported as one year
    years = ["Mar 2023", "Mar 2024", "Mar 2026"]
    _put(store, "INE001", "is_y", {"income_statement": [{"category": "revenue", "history": _hist([100, 110, 120], years)},
                                                        {"category": "net_profit", "history": _hist([8, 9, 10], years)}]},
         T0 - timedelta(days=1))
    _put(store, "INE001", "bs", {"history": [{"period": p, "total_asset": a, "total_liability": 50}
                                             for p, a in zip(years, (100, 110, 150))],
                                 "full_statement": [{"particular": "Current Assets", "history": _hist([40, 42, 46], years)},
                                                    {"particular": "Current Liabilities", "history": _hist([20, 20, 20], years)}]},
         T0 - timedelta(days=1))
    f = Q.features(store.root, ["INE001"], T0)
    assert math.isnan(f.loc["INE001", "asset_growth"]) and math.isnan(f.loc["INE001", "op_prof"])


def test_one_missing_current_assets_line_does_not_make_an_industrial_financial(store):
    # L7: financial = no current-asset line in ANY served year, not just the latest
    _put(store, "INE001", "bs", {"history": [{"period": p, "total_asset": 100, "total_liability": 50} for p in YEARS],
                                 "full_statement": [{"particular": "Current Assets", "history": _hist([40, 42], YEARS[:2])}]},
         T0 - timedelta(days=1))
    assert Q.features(store.root, ["INE001"], T0).loc["INE001", "financial"] == 0.0


def test_sector_relative_ratios(store):
    _put(store, "INE001", "kr", [{"name": "P/E", "company_value": "10", "sector_value": "20"},
                                 {"name": "P/B", "company_value": "-1", "sector_value": "3"},
                                 {"name": "ROE", "company_value": "18%", "sector_value": "12%"}], T0 - timedelta(days=1))
    f = Q.features(store.root, ["INE001"], T0)
    assert f.loc["INE001", "rel_pe"] == pytest.approx(2.0) and math.isnan(f.loc["INE001", "rel_pb"])
    assert f.loc["INE001", "roe_vs_sector"] == pytest.approx(6.0)
