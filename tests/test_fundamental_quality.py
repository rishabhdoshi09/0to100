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
          op=(10, 12, 14), tl=(50, 50, 50)):
    _put(st, isin, "is_y", {"income_statement": [{"category": "revenue", "history": _hist(rev, YEARS)},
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
    _put(st, isin, "bs", {"history": [{"period": p, "total_asset": a, "total_liability": l}
                                      for p, a, l in zip(YEARS, ta, tl)], "full_statement": full}, at)
    _put(st, isin, "cf", {"cash_flow": [{"category": "operating", "history": _hist(cfo, YEARS)},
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


def test_yoy_from_the_union_of_snapshots_and_implied_share_issuance(store):
    q_old = ["Dec 2025", "Mar 2026", "Jun 2026", "Sep 2026"]
    q_new = ["Mar 2026", "Jun 2026", "Sep 2026", "Dec 2026"]
    def qdata(periods, rev, pat, eps, tax):
        return {"income_statement": [{"category": "revenue", "history": _hist(rev, periods)}],
                "full_statement": [{"particular": "Profit After Tax", "history": _hist(pat, periods)},
                                   {"particular": "EPS - Basic", "history": _hist(eps, periods)},
                                   {"particular": "Tax", "history": _hist(tax, periods)}]}
    _put(store, "INE001", "is_q", qdata(q_old, [100, 90, 95, 105], [10, 9, 9, 11], [1.0, 0.9, 0.9, 1.1], [3, 3, 3, 3]),
         T0 - timedelta(days=60))
    one = Q.features(store.root, ["INE001"], T0 - timedelta(days=30))
    assert math.isnan(one.loc["INE001", "rev_yoy"])                     # one response: no year-ago quarter
    _put(store, "INE001", "is_q", qdata(q_new, [90, 95, 105, 130], [9, 9, 11, 12], [0.9, 0.9, 1.1, 1.0], [3, 3, 3, 5]),
         T0 - timedelta(days=1))
    _firm(store, "INE001", pat=(8, 9, 10), cfo=(9, 11, 14), ta=(100, 110, 120), at=T0 - timedelta(days=1))
    f = Q.features(store.root, ["INE001"], T0)
    assert f.loc["INE001", "rev_yoy"] == pytest.approx(130 / 100 - 1)        # Dec 2026 vs Dec 2025, two snapshots
    assert f.loc["INE001", "implied_shares"] == pytest.approx(12.0)
    assert f.loc["INE001", "share_issuance_yoy"] == pytest.approx(math.log(12.0 / 10.0))
    assert f.loc["INE001", "ch_tax"] == pytest.approx((5 - 3) / 120)


def test_sector_relative_ratios(store):
    _put(store, "INE001", "kr", [{"name": "P/E", "company_value": "10", "sector_value": "20"},
                                 {"name": "P/B", "company_value": "-1", "sector_value": "3"},
                                 {"name": "ROE", "company_value": "18%", "sector_value": "12%"}], T0 - timedelta(days=1))
    f = Q.features(store.root, ["INE001"], T0)
    assert f.loc["INE001", "rel_pe"] == pytest.approx(2.0) and math.isnan(f.loc["INE001", "rel_pb"])
    assert f.loc["INE001", "roe_vs_sector"] == pytest.approx(6.0)
