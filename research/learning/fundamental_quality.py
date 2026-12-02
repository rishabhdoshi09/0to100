"""Fundamental quality features, as observed: earnings quality, profitability, investment, issuance, financial
strength, sector-relative value and fundamental acceleration (``docs/research/fundamental_candidates_2026-12-02.md``).

**Point in time.** Every value comes from snapshots OBSERVED at or before ``as_of``. A period's value is the
latest observation of it at or before ``as_of`` (a restatement counts only once QuantTerm had seen it). History
deeper than one response (Upstox serves the latest 4 periods) is the union of earlier snapshots. Nothing is
imputed: a feature whose inputs are missing is NaN, and a candidate's coverage gate decides what that means.

**Inputs actually served** (field names checked 2 Dec in the private pilot store): yearly and quarterly income
statements (``revenue``, ``operating_profit``, ``net_profit``; ``fs:Profit Before Tax``, ``fs:Tax``,
``fs:Profit After Tax``, ``fs:EPS - Basic``), balance sheets (``total_asset``, ``total_liability``;
``fs:Current Assets``, ``fs:Current Liabilities``, ``fs:Non-Current Liabilities``, ``fs:Equity Capital``), cash
flows (``operating``, ``investing``, ``financing``), key ratios with sector values, share-holding percentages.

**Financial firms** report no current/non-current split; their cash flows and working capital mean something
else. A name whose latest balance sheet lacks ``fs:Current Assets`` is treated as financial and gets NaN for the
cash-flow, investment and F-score features.
"""
from __future__ import annotations

import gzip
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

KINDS = {
    "is_y": ("income-statement", {"fs": "true", "time_period": "yearly"}),
    "is_q": ("income-statement", {"fs": "true", "time_period": "quarterly"}),
    "bs": ("balance-sheet", {"fs": "true"}),
    "cf": ("cash-flow", {"fs": "true"}),
    "kr": ("key-ratios", {}),
    "sh": ("share-holdings", {}),
}
_MONTHS = {m: i for i, m in enumerate(("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov",
                                       "Dec"), 1)}


def period_key(label: str) -> tuple:
    try:
        m, y = label.split()
        return int(y), _MONTHS[m[:3]]
    except (ValueError, KeyError):
        return (0, 0)


def _num(v) -> float:
    try:
        x = float(str(v).replace(",", "").replace("%", ""))
        return x if math.isfinite(x) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _first(d: dict, *names) -> float:
    for n in names:
        v = _num(d.get(n))
        if not math.isnan(v):
            return v
    return float("nan")


def as_observed(store_root, isins, as_of: datetime) -> dict:
    """{isin: {kind_key: {period: {line: value}} or ratios dict}} from observations at or before ``as_of``."""
    from research.sources.upstox_fundamentals import SnapshotStore, period_values
    st = SnapshotStore(store_root)
    want = set(isins)
    keyed = {(kind, json.dumps(params, sort_keys=True)): k for k, (kind, params) in KINDS.items()}
    out: dict = {i: {} for i in want}
    obs = [r for r in st.observations() if r["isin"] in want and datetime.fromisoformat(r["observed_at"]) <= as_of]
    for r in sorted(obs, key=lambda x: x["observed_at"]):
        k = keyed.get((r["kind"], json.dumps(r["params"], sort_keys=True)))
        if k is None:
            continue
        data = json.loads(gzip.decompress((st.root / "raw" / f"{r['raw_sha256']}.json.gz").read_bytes()))["data"]
        if k == "kr":
            out[r["isin"]]["kr"] = {str(x.get("name")): (_num(x.get("company_value")), _num(x.get("sector_value")))
                                    for x in data if isinstance(x, dict)} if isinstance(data, list) else {}
            continue
        hist = out[r["isin"]].setdefault(k, {})
        for period, lines in period_values(data).items():
            hist.setdefault(period, {}).update(lines)                   # later observation of a period wins
    return out


def _years(h: dict) -> list[str]:
    return sorted(h, key=period_key)


def _yoy(h: dict, line_names: tuple) -> tuple[float, float]:
    """(value of the latest quarter, value of the same quarter a year earlier), from the union history."""
    if not h:
        return float("nan"), float("nan")
    q = _years(h)[-1]
    y, m = period_key(q)
    prev = next((p for p in h if period_key(p) == (y - 1, m)), None)
    return _first(h[q], *line_names), (_first(h[prev], *line_names) if prev else float("nan"))


def features(store_root, isins, as_of: datetime) -> pd.DataFrame:
    data = as_observed(store_root, isins, as_of)
    rows = {}
    for isin in isins:
        d = data.get(isin, {})
        isy, bs, cf, isq, kr = d.get("is_y", {}), d.get("bs", {}), d.get("cf", {}), d.get("is_q", {}), d.get("kr", {})
        f: dict = {}
        ys = [y for y in _years(isy) if y in bs]
        financial = bool(bs) and math.isnan(_first(bs[_years(bs)[-1]], "fs:Current Assets"))
        f["financial"] = float(financial) if bs else float("nan")      # unknown without a balance sheet
        if len(ys) >= 2:
            Y, Y1 = ys[-1], ys[-2]
            pat = _first(isy[Y], "fs:Profit After Tax", "net_profit")
            pat1 = _first(isy[Y1], "fs:Profit After Tax", "net_profit")
            rev, rev1 = _first(isy[Y], "revenue", "fs:Revenue"), _first(isy[Y1], "revenue", "fs:Revenue")
            op, op1 = _first(isy[Y], "operating_profit"), _first(isy[Y1], "operating_profit")
            pbt, tax = _first(isy[Y], "fs:Profit Before Tax"), _first(isy[Y], "fs:Tax")
            ta, ta1 = _first(bs[Y], "total_asset", "fs:Total Assets"), _first(bs[Y1], "total_asset", "fs:Total Assets")
            tl, tl1 = _first(bs[Y], "total_liability"), _first(bs[Y1], "total_liability")
            ca, cl = _first(bs[Y], "fs:Current Assets"), _first(bs[Y], "fs:Current Liabilities")
            ca1, cl1 = _first(bs[Y1], "fs:Current Assets"), _first(bs[Y1], "fs:Current Liabilities")
            ncl, ncl1 = _first(bs[Y], "fs:Non-Current Liabilities"), _first(bs[Y1], "fs:Non-Current Liabilities")
            ec, ec1 = _first(bs[Y], "fs:Equity Capital"), _first(bs[Y1], "fs:Equity Capital")
            cfo = _first(cf.get(Y, {}), "operating")
            inv, fin = _first(cf.get(Y, {}), "investing"), _first(cf.get(Y, {}), "financing")
            avg_ta = (ta + ta1) / 2 if ta > 0 and ta1 > 0 else float("nan")
            beq, beq1 = ta - tl, ta1 - tl1
            # profitability (all firms)
            f["op_prof"] = op / ((beq + beq1) / 2) if beq > 0 and beq1 > 0 else float("nan")
            t_rate = min(max(tax / pbt, 0.0), 0.5) if pbt > 0 and not math.isnan(tax) else float("nan")
            ic, ic1 = ta - cl, ta1 - cl1
            f["roic"] = (op * (1 - t_rate) / ((ic + ic1) / 2)) if (ic > 0 and ic1 > 0 and not math.isnan(t_rate)
                                                                  and not financial) else float("nan")
            if not financial:
                # earnings quality (Sloan), cash conversion
                f["accruals"] = (pat - cfo) / avg_ta
                f["cash_conversion"] = cfo / pat if pat > 0 else float("nan")
                # investment
                f["asset_growth"] = ta / ta1 - 1 if ta1 > 0 else float("nan")
                f["capex_to_revenue"] = -inv / rev if rev > 0 else float("nan")
                # issuance / external financing
                f["xfin"] = fin / avg_ta
                f["equity_capital_growth"] = math.log(ec / ec1) if ec > 0 and ec1 > 0 else float("nan")
                # Piotroski F-score with the fields served; needs a third year for the ROA change
                score, parts = 0, 0
                tests = []
                if len(ys) >= 3:
                    Y2 = ys[-3]
                    ta2 = _first(bs[Y2], "total_asset", "fs:Total Assets")
                    roa, roa1 = (pat / ta1 if ta1 > 0 else float("nan")), (pat1 / ta2 if ta2 > 0 else float("nan"))
                    tests += [roa > 0, roa > roa1]
                tests += [cfo > 0, cfo > pat,
                          (ncl / ta) < (ncl1 / ta1) if ta > 0 and ta1 > 0 else None,
                          (ca / cl) > (ca1 / cl1) if cl > 0 and cl1 > 0 else None,
                          (ec <= ec1) if ec > 0 and ec1 > 0 else None,
                          (op / rev) > (op1 / rev1) if rev > 0 and rev1 > 0 else None,
                          (rev / ta) > (rev1 / ta1) if ta > 0 and ta1 > 0 else None]
                for t in tests:
                    if t is None or (isinstance(t, float) and math.isnan(t)):
                        continue
                    parts += 1
                    score += int(bool(t))
                f["fscore"] = score / parts * 9 if parts >= 7 else float("nan")
        # quarterly: implied shares, dilution, ROA, YoY acceleration (needs the year-ago quarter)
        if isq:
            q = _years(isq)[-1]
            pat_q, eps_q = _first(isq[q], "fs:Profit After Tax", "net_profit"), _first(isq[q], "fs:EPS - Basic")
            shares = pat_q / eps_q if eps_q and not math.isnan(eps_q) and pat_q * eps_q > 0 else float("nan")
            f["implied_shares"] = shares
            y, m = period_key(q)
            prev = next((p for p in isq if period_key(p) == (y - 1, m)), None)
            if prev:
                pp, pe = _first(isq[prev], "fs:Profit After Tax", "net_profit"), _first(isq[prev], "fs:EPS - Basic")
                s_prev = pp / pe if pe and not math.isnan(pe) and pp * pe > 0 else float("nan")
                f["share_issuance_yoy"] = math.log(shares / s_prev) if shares > 0 and s_prev > 0 else float("nan")
            rq, rq4 = _yoy(isq, ("revenue", "fs:Revenue"))
            f["rev_yoy"] = rq / rq4 - 1 if rq4 and rq4 > 0 and not math.isnan(rq) else float("nan")
            tq, tq4 = _yoy(isq, ("fs:Tax",))
            ta_latest = _first(bs[_years(bs)[-1]], "total_asset", "fs:Total Assets") if bs else float("nan")
            f["ch_tax"] = (tq - tq4) / ta_latest if ta_latest > 0 else float("nan")
            f["roa_q"] = pat_q / ta_latest if ta_latest > 0 else float("nan")
        # ratios with sector values
        for name, key in (("P/E", "rel_pe"), ("P/B", "rel_pb"), ("EV/EBITDA", "rel_ev_ebitda")):
            comp, sect = kr.get(name, (float("nan"), float("nan")))
            f[key] = sect / comp if comp > 0 and sect > 0 else float("nan")      # > 1: cheaper than its sector
        for name, key in (("ROE", "roe_vs_sector"), ("ROA", "roa_vs_sector"), ("ROCE", "roce_vs_sector")):
            comp, sect = kr.get(name, (float("nan"), float("nan")))
            f[key] = comp - sect if not (math.isnan(comp) or math.isnan(sect)) else float("nan")
        f["roe"] = kr.get("ROE", (float("nan"),))[0]
        rows[isin] = f
    return pd.DataFrame(rows).T.reindex(index=list(isins), columns=list(FEATURE_COLUMNS)) \
        .apply(pd.to_numeric, errors="coerce")


FEATURE_COLUMNS = ("financial", "op_prof", "roic", "accruals", "cash_conversion", "asset_growth", "capex_to_revenue",
                   "xfin", "equity_capital_growth", "fscore", "implied_shares", "share_issuance_yoy", "rev_yoy",
                   "ch_tax", "roa_q", "rel_pe", "rel_pb", "rel_ev_ebitda", "roe_vs_sector", "roa_vs_sector",
                   "roce_vs_sector", "roe")


def _rank(s: pd.Series) -> pd.Series:
    return s.rank(pct=True)


# The candidate composites: JKP-style signed rank averages within ONE theme (never across themes).
COMPOSITES = {
    "QF1_earnings_quality": {"accruals": -1, "cash_conversion": +1},
    "QF2_conservative_investment": {"asset_growth": -1, "capex_to_revenue": -1},
    "QF3_issuance_avoidance": {"share_issuance_yoy": -1, "equity_capital_growth": -1, "xfin": -1},
    "QF4_profitability": {"roa_q": +1, "roe": +1, "roic": +1, "op_prof": +1},
    "QF5_financial_strength": {"fscore": +1},
    "QF6_sector_relative_value": {"rel_pe": +1, "rel_pb": +1, "rel_ev_ebitda": +1},
    "QF7_fundamental_acceleration": {"ch_tax": +1, "rev_yoy": +1},
}


def composite_scores(feats: pd.DataFrame, min_members: int = 1) -> pd.DataFrame:
    """Each composite = mean of its members' signed percentile ranks, over the members a name has (at least
    ``min_members``); members absent from the frame are ignored, never imputed."""
    out = {}
    for name, members in COMPOSITES.items():
        cols = [c for c in members if c in feats]
        if not cols:
            out[name] = pd.Series(np.nan, index=feats.index)
            continue
        ranks = pd.DataFrame({c: _rank(feats[c] * members[c]) for c in cols})
        n = ranks.notna().sum(axis=1)
        out[name] = ranks.mean(axis=1).where(n >= min_members)
    return pd.DataFrame(out)
