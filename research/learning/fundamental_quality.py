"""Fundamental quality features, as observed: earnings quality, profitability, investment, issuance, financial
strength, sector-relative value and fundamental acceleration (``docs/research/fundamental_candidates_2026-12-02.md``,
revised by ``fundamental_preregistration_review_2026-12-02.md``).

**Point in time.** Every value comes from snapshots OBSERVED at or before ``as_of``. A period's value is the
latest observation of it at or before ``as_of`` (a restatement counts only once QuantTerm had seen it). History
deeper than one response (Upstox serves the latest 4 periods) is the union of earlier snapshots. Nothing is
imputed: a feature whose inputs are missing is NaN, and a candidate's coverage gate decides what that means.

**What Upstox actually serves** (structure checked 2 Dec in the private pilot store; values never printed):

- the YEARLY income statement carries only summary lines (``revenue``, ``operating_profit``, ``net_profit``);
- the QUARTERLY income statement's summary lines are quarterly, but its full statement (``fs:Profit Before Tax``,
  ``fs:Tax``, ``fs:Profit After Tax``, ``fs:EPS - Basic``) is ANNUAL. The two are kept apart (P1); a period label
  never mixes a quarter with a year. No quarterly tax, PAT or EPS exists (P2: change in quarterly tax infeasible);
- balance sheets: ``total_asset``, ``total_liability`` (excludes equity), and ``fs:Equity Capital``, which equals
  total assets minus total liabilities exactly, i.e. BOOK EQUITY, not share capital; current/non-current lines;
- cash flows: ``operating``, ``investing``, ``financing``; key ratios with sector values; share-holding %.
- every statement carries ``type`` (consolidated in the pilot). Histories are kept per type and never spliced;
  consolidated is preferred and every combination of statements uses ONE type (P3).

**Dilution (P4).** Implied shares = annual PAT / basic EPS, from the LATEST observation's two latest fiscal years
only: the served history keeps each year as it last appeared in an annual report, so only the latest pair shares
one basis (in the pilot an older year sat on the pre-bonus basis while the latest pair was restated). |EPS| must be
at least 1 (EPS is served to 2 decimals), and a ratio that matches a common split/bonus factor is refused. PAT may
include minority interest while EPS does not, which moved implied shares by about 2% a year in a firm that issued
nothing: issuance below ``ISSUANCE_TOLERANCE`` is not treated as issuance.

**Financial firms** report no current/non-current split. A name whose balance sheets lack ``fs:Current Assets`` in
every served year is treated as financial and gets NaN for the cash-flow, investment, F-score and EV/EBITDA
features. Fiscal years must be consecutive (same month, one year apart) for every year-on-year feature.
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
TYPE_PREFERENCE = ("consolidated", "standalone", "unknown")
MIN_EPS = 1.0                         # |EPS| below this makes PAT / EPS unreliable (EPS is served to 2 decimals)
ISSUANCE_TOLERANCE = 0.05             # implied-share growth below 5% is not called issuance (minority-interest noise)
SPLIT_BONUS_FACTORS = (1.25, 1.5, 2.0, 3.0, 4.0, 5.0, 10.0)
SPLIT_BONUS_MATCH = 0.02              # a ratio within 2% of a factor (or its inverse) is an unrestated corporate action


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


def _merge(hist: dict, part: dict) -> None:
    for period, lines in part.items():
        if lines:
            hist.setdefault(period, {}).update(lines)                  # later observation of a period wins


def as_observed(store_root, isins, as_of: datetime) -> dict:
    """{isin: {(kind_key, statement type): {period: {line: value}}, "kr": ratios, "_types": {kind_key: set},
    ("a_obs", type): (observed_at, {period: annual fs lines of the LATEST observation})}}."""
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
        d = out[r["isin"]]
        if k == "kr":
            d["kr"] = {str(x.get("name")): (_num(x.get("company_value")), _num(x.get("sector_value")))
                       for x in data if isinstance(x, dict)} if isinstance(data, list) else {}
            continue
        if k == "sh":
            continue
        stype = str(data.get("type") or "unknown").lower() if isinstance(data, dict) else "unknown"
        d.setdefault("_types", {}).setdefault(k, set()).add(stype)
        pv = period_values(data)
        if k in ("is_q", "is_y"):
            summary = {per: {ln: v for ln, v in lines.items() if not ln.startswith("fs:")} for per, lines in pv.items()}
            annual_fs = {per: {ln: v for ln, v in lines.items() if ln.startswith("fs:")} for per, lines in pv.items()}
            annual_fs = {per: lines for per, lines in annual_fs.items() if lines}
            # quarterly summary lines -> "is_q"; yearly summary lines -> "is_y"; full statements (annual in BOTH
            # responses) -> "is_a"
            _merge(d.setdefault((k, stype), {}), summary)
            _merge(d.setdefault(("is_a", stype), {}), annual_fs)
            if any("fs:EPS - Basic" in lines for lines in annual_fs.values()):
                d[("a_obs", stype)] = (r["observed_at"], annual_fs)    # sorted by time: the latest wins
            continue
        _merge(d.setdefault((k, stype), {}), pv)
    return out


def statement_type(d: dict) -> str | None:
    """The one statement type used for this name: consolidated if served, else the other type (never spliced)."""
    served = set().union(*d.get("_types", {}).values()) if d.get("_types") else set()
    return next((t for t in TYPE_PREFERENCE if t in served), None)


def _years(h: dict) -> list[str]:
    return sorted(h, key=period_key)


def _consecutive(a: str, b: str) -> bool:
    """``b`` is the fiscal year immediately after ``a`` (same month, one year later)."""
    (ya, ma), (yb, mb) = period_key(a), period_key(b)
    return ya > 0 and ma == mb and yb - ya == 1


def _yoy(h: dict, line_names: tuple) -> tuple[float, float]:
    """(value of the latest quarter, value of the same quarter a year earlier), from the union history."""
    if not h:
        return float("nan"), float("nan")
    q = _years(h)[-1]
    y, m = period_key(q)
    prev = next((p for p in h if period_key(p) == (y - 1, m)), None)
    return _first(h[q], *line_names), (_first(h[prev], *line_names) if prev else float("nan"))


def _finite(*xs) -> bool:
    return all(isinstance(x, (int, float)) and math.isfinite(x) for x in xs)


def _test(cond, *inputs):
    """An F-score test: None (skipped) unless every input is finite (a missing input is never a failed test)."""
    return bool(cond()) if _finite(*inputs) else None


def latest_pair_issuance(d: dict, stype: str | None) -> tuple[float, str | None]:
    """(log implied-share change over the latest two consecutive fiscal years of the latest observation, reason
    when NaN)."""
    obs = d.get(("a_obs", stype)) if stype else None
    if not obs:
        return float("nan"), "NO_EPS_OBSERVED"
    lines = obs[1]
    years = [y for y in _years(lines) if _finite(_first(lines[y], "fs:Profit After Tax"), _first(lines[y], "fs:EPS - Basic"))]
    if len(years) < 2 or not _consecutive(years[-2], years[-1]):
        return float("nan"), "NO_CONSECUTIVE_PAIR"
    sh = []
    for y in years[-2:]:
        pat, eps = _first(lines[y], "fs:Profit After Tax"), _first(lines[y], "fs:EPS - Basic")
        if abs(eps) < MIN_EPS or pat * eps <= 0:
            return float("nan"), "EPS_TOO_SMALL_OR_SIGN"
        sh.append(pat / eps)
    ratio = sh[1] / sh[0]
    for fac in SPLIT_BONUS_FACTORS:
        for target in (fac, 1 / fac):
            if abs(ratio / target - 1) < SPLIT_BONUS_MATCH:
                return float("nan"), "SPLIT_OR_BONUS_LIKE_RATIO"
    return math.log(ratio), None


def features(store_root, isins, as_of: datetime) -> pd.DataFrame:
    data = as_observed(store_root, isins, as_of)
    rows = {}
    for isin in isins:
        d = data.get(isin, {})
        T = statement_type(d)
        isy = d.get(("is_y", T), {})            # annual summary lines
        isa = d.get(("is_a", T), {})            # annual full statement (PBT, tax, PAT, EPS)
        isq = d.get(("is_q", T), {})            # quarterly summary lines
        bs, cf = d.get(("bs", T), {}), d.get(("cf", T), {})
        kr = d.get("kr", {})
        annual = {y: {**isy.get(y, {}), **isa.get(y, {})} for y in set(isy) | set(isa)}
        f: dict = {"statement_type_consolidated": (float(T == "consolidated") if T else float("nan"))}
        financial = bool(bs) and all(math.isnan(_first(v, "fs:Current Assets")) for v in bs.values())
        f["financial"] = float(financial) if bs else float("nan")      # unknown without a balance sheet
        ys = [y for y in _years(annual) if y in bs]
        if len(ys) >= 2 and _consecutive(ys[-2], ys[-1]):
            Y, Y1 = ys[-1], ys[-2]
            pat = _first(annual[Y], "fs:Profit After Tax", "net_profit")
            pat1 = _first(annual[Y1], "fs:Profit After Tax", "net_profit")
            rev, rev1 = _first(annual[Y], "revenue", "fs:Revenue"), _first(annual[Y1], "revenue", "fs:Revenue")
            op, op1 = _first(annual[Y], "operating_profit"), _first(annual[Y1], "operating_profit")
            pbt, tax = _first(annual[Y], "fs:Profit Before Tax"), _first(annual[Y], "fs:Tax")
            ta, ta1 = _first(bs[Y], "total_asset", "fs:Total Assets"), _first(bs[Y1], "total_asset", "fs:Total Assets")
            tl, tl1 = _first(bs[Y], "total_liability"), _first(bs[Y1], "total_liability")
            ca, cl = _first(bs[Y], "fs:Current Assets"), _first(bs[Y], "fs:Current Liabilities")
            ca1, cl1 = _first(bs[Y1], "fs:Current Assets"), _first(bs[Y1], "fs:Current Liabilities")
            ncl, ncl1 = _first(bs[Y], "fs:Non-Current Liabilities"), _first(bs[Y1], "fs:Non-Current Liabilities")
            cfo = _first(cf.get(Y, {}), "operating")
            inv, fin = _first(cf.get(Y, {}), "investing"), _first(cf.get(Y, {}), "financing")
            avg_ta = (ta + ta1) / 2 if ta > 0 and ta1 > 0 else float("nan")
            beq, beq1 = ta - tl, ta1 - tl1                             # = fs:Equity Capital (book equity)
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
                # external financing
                f["xfin"] = fin / avg_ta
                # Piotroski F-score with the fields served; a test with a missing input is skipped, never failed
                issuance, _ = latest_pair_issuance(d, T)
                tests = []
                if len(ys) >= 3 and _consecutive(ys[-3], ys[-2]):
                    ta2 = _first(bs[ys[-3]], "total_asset", "fs:Total Assets")
                    roa = pat / ta1 if ta1 > 0 else float("nan")
                    roa1 = pat1 / ta2 if ta2 > 0 else float("nan")
                    tests += [_test(lambda: roa > 0, roa), _test(lambda: roa > roa1, roa, roa1)]
                tests += [_test(lambda: cfo > 0, cfo),
                          _test(lambda: cfo > pat, cfo, pat),
                          _test(lambda: ncl / ta < ncl1 / ta1, ncl, ncl1, ta, ta1) if ta > 0 and ta1 > 0 else None,
                          _test(lambda: ca / cl > ca1 / cl1, ca, cl, ca1, cl1) if cl > 0 and cl1 > 0 else None,
                          _test(lambda: issuance <= math.log(1 + ISSUANCE_TOLERANCE), issuance),
                          _test(lambda: op / rev > op1 / rev1, op, op1, rev, rev1) if rev > 0 and rev1 > 0 else None,
                          _test(lambda: rev / ta > rev1 / ta1, rev, rev1, ta, ta1) if ta > 0 and ta1 > 0 else None]
                done = [t for t in tests if t is not None]
                f["fscore"] = sum(done) / len(done) * 9 if len(done) >= 7 else float("nan")
        # annual dilution from the latest observation's latest consecutive pair (P4)
        f["share_issuance_1y"] = latest_pair_issuance(d, T)[0]
        # quarterly SUMMARY lines only (P1); the year-ago quarter comes from an earlier snapshot of the same type
        if isq:
            q = _years(isq)[-1]
            ta_latest = _first(bs[_years(bs)[-1]], "total_asset", "fs:Total Assets") if bs else float("nan")
            np_q = _first(isq[q], "net_profit")
            f["roa_q"] = np_q / ta_latest if ta_latest > 0 else float("nan")
            rq, rq4 = _yoy(isq, ("revenue",))
            f["rev_yoy"] = rq / rq4 - 1 if rq4 and rq4 > 0 and not math.isnan(rq) else float("nan")
            nq, nq4 = _yoy(isq, ("net_profit",))
            f["np_yoy_to_assets"] = (nq - nq4) / ta_latest if ta_latest > 0 and _finite(nq, nq4) else float("nan")
        # ratios with sector values (EV/EBITDA is meaningless for financial firms)
        for name, key in (("P/E", "rel_pe"), ("P/B", "rel_pb"), ("EV/EBITDA", "rel_ev_ebitda")):
            comp, sect = kr.get(name, (float("nan"), float("nan")))
            f[key] = sect / comp if comp > 0 and sect > 0 else float("nan")      # > 1: cheaper than its sector
        if financial:
            f["rel_ev_ebitda"] = float("nan")
        for name, key in (("ROE", "roe_vs_sector"), ("ROA", "roa_vs_sector"), ("ROCE", "roce_vs_sector")):
            comp, sect = kr.get(name, (float("nan"), float("nan")))
            f[key] = comp - sect if not (math.isnan(comp) or math.isnan(sect)) else float("nan")
        f["roe"] = kr.get("ROE", (float("nan"),))[0]
        rows[isin] = f
    return pd.DataFrame(rows).T.reindex(index=list(isins), columns=list(FEATURE_COLUMNS)) \
        .apply(pd.to_numeric, errors="coerce")


FEATURE_COLUMNS = ("statement_type_consolidated", "financial", "op_prof", "roic", "accruals", "cash_conversion",
                   "asset_growth", "capex_to_revenue", "xfin", "fscore", "share_issuance_1y", "rev_yoy",
                   "np_yoy_to_assets", "roa_q", "rel_pe", "rel_pb", "rel_ev_ebitda", "roe_vs_sector",
                   "roa_vs_sector", "roce_vs_sector", "roe")


def _rank(s: pd.Series) -> pd.Series:
    return s.rank(pct=True)


# The candidate composites: JKP-style signed rank averages within ONE theme (never across themes).
COMPOSITES = {
    "QF1_earnings_quality": {"accruals": -1, "cash_conversion": +1},
    "QF2_conservative_investment": {"asset_growth": -1, "capex_to_revenue": -1},
    "QF3_issuance_avoidance": {"share_issuance_1y": -1, "xfin": -1},
    "QF4_profitability": {"roa_q": +1, "roe": +1, "roic": +1, "op_prof": +1},
    "QF5_financial_strength": {"fscore": +1},
    "QF6_sector_relative_value": {"rel_pe": +1, "rel_pb": +1, "rel_ev_ebitda": +1},
    "QF7_fundamental_acceleration": {"rev_yoy": +1, "np_yoy_to_assets": +1},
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
