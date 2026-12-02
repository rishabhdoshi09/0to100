"""Reproductions for research/learning/fundamental_quality.py on a synthetic SnapshotStore (scratch dir only)."""
import math, shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from research.learning import fundamental_quality as Q
from research.sources import upstox_fundamentals as F

IST = timezone(timedelta(hours=5, minutes=30))
T0 = datetime(2026, 12, 8, 18, tzinfo=IST)
ROOT = Path("/private/tmp/claude-501/indep-review/fq/store")
shutil.rmtree(ROOT, ignore_errors=True)
st = F.SnapshotStore(ROOT)
YEARS = ["Mar 2024", "Mar 2025", "Mar 2026"]

def H(vals, periods): return [{"period": p, "value": v} for p, v in zip(periods, vals)]
def put(isin, key, data, at):
    kind, params = Q.KINDS[key]; st.put(F.series_id(isin, kind, params), isin, kind, params, data, {}, at)

def firm(isin, *, pat=(8, 9, 10), cfo=(9, 11, 14), ta=(100, 110, 120), ec=(10, 10, 10), with_cf=True, years=YEARS):
    put(isin, "is_y", {"income_statement": [{"category": "revenue", "history": H((100, 110, 120), years)},
                                            {"category": "operating_profit", "history": H((10, 12, 14), years)},
                                            {"category": "net_profit", "history": H(pat, years)}],
                       "full_statement": [{"particular": "Profit Before Tax", "history": H([p*1.3 for p in pat], years)},
                                          {"particular": "Tax", "history": H([p*0.3 for p in pat], years)},
                                          {"particular": "Profit After Tax", "history": H(pat, years)}]}, T0 - timedelta(days=1))
    put(isin, "bs", {"history": [{"period": p, "total_asset": a, "total_liability": 50} for p, a in zip(years, ta)],
                     "full_statement": [{"particular": "Equity Capital", "history": H(ec, years)},
                                        {"particular": "Non-Current Liabilities", "history": H([20, 20, 18], years)},
                                        {"particular": "Current Assets", "history": H([40, 42, 46], years)},
                                        {"particular": "Current Liabilities", "history": H([20, 20, 20], years)}]},
        T0 - timedelta(days=1))
    if with_cf:
        put(isin, "cf", {"cash_flow": [{"category": "operating", "history": H(cfo, years)},
                                       {"category": "investing", "history": H([-5, -5, -6], years)},
                                       {"category": "financing", "history": H([-2, -2, -3], years)}]}, T0 - timedelta(days=1))

# 1. A cash-flow statement not served: F-score should be NaN or skip the CFO tests; instead they count as FAILED
firm("INE00CF001")
firm("INE00CF002", with_cf=False)
# 2. A 1:1 bonus issue doubles Equity Capital (no economic dilution)
firm("INE0BONUS1", ec=(10, 10, 20))
# 3. Stock split 1:5 between the year-ago quarter (seen only in an EARLIER snapshot: Upstox serves 4 quarters)
#    and the latest quarter; PAT unchanged, EPS re-based by the company from the split onward.
Qold = ["Sep 2025", "Jun 2025", "Mar 2025", "Dec 2024"]
Qnew = ["Sep 2026", "Jun 2026", "Mar 2026", "Dec 2025"]
def qis(isin, periods, pat, eps, at):
    put(isin, "is_q", {"income_statement": [{"category": "revenue", "history": H([100]*4, periods)},
                                            {"category": "net_profit", "history": H([pat]*4, periods)}],
                       "full_statement": [{"particular": "Profit After Tax", "history": H([pat]*4, periods)},
                                          {"particular": "EPS - Basic", "history": H([eps]*4, periods)},
                                          {"particular": "Tax", "history": H([3]*4, periods)}]}, at)
qis("INE0SPLIT1", Qold, 50.0, 10.0, T0 - timedelta(days=300))      # 5 crore shares
qis("INE0SPLIT1", Qnew, 50.0, 2.0, T0 - timedelta(days=1))         # after a 1:5 split: 25 crore shares, same firm
# 4. EPS rounding for a small-EPS firm: true EPS 0.054 -> reported 0.05; true count unchanged YoY
qis("INE0SMALL1", Qold, 1.08, 0.054, T0 - timedelta(days=300))     # exact
qis("INE0SMALL1", Qnew, 1.08, 0.05, T0 - timedelta(days=1))        # rounded to 2 dp as published
# 5. A missing fiscal year: FY2025 balance sheet absent -> 'yoy' features silently span two years
firm("INE0GAP001", years=["Mar 2023", "Mar 2024", "Mar 2026"], ta=(100, 110, 150))

isins = ["INE00CF001", "INE00CF002", "INE0BONUS1", "INE0SPLIT1", "INE0SMALL1", "INE0GAP001"]
f = Q.features(ROOT, isins, T0)
print(f[["fscore", "accruals", "equity_capital_growth", "implied_shares", "share_issuance_yoy", "asset_growth"]].to_string())
c = Q.composite_scores(f)
print(c[["QF3_issuance_avoidance", "QF5_financial_strength"]].to_string())
