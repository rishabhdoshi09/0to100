"""Point-in-time explanations of frozen shadow selections. No broker or network access."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timedelta

from research.learning.fundamental_quality import KINDS, period_key
from research.sources.upstox_fundamentals import IST, SnapshotStore, period_values, series_id

SCHEMA = "company-review/1"
# Observation freshness is distinct from the fiscal period covered.
MAX_AGE = {"is_q": 21, "kr": 45, "is_y": 45, "cf": 45, "bs": 45}


def clock(value):
    dt = datetime.fromisoformat(value)
    if dt.utcoffset() is None:
        raise ValueError("observation needs a timezone")
    return dt.astimezone(IST)


def number(x):
    if isinstance(x, bool):
        return None
    try:
        n = float(x)
    except (ValueError, TypeError, OverflowError):
        return None
    return n if math.isfinite(n) else None


def _read(store, row):
    digest = row["raw_sha256"]
    if not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("invalid observation digest")
    body = gzip.decompress((store.root / "raw" / (digest + ".json.gz")).read_bytes())
    if hashlib.sha256(body).hexdigest() != digest:
        raise ValueError("observation digest mismatch")
    return json.loads(body)["data"]


def _snapshots(root, names, cutoff):
    store = SnapshotStore(root)
    keys = {(kind, json.dumps(params, sort_keys=True)): k
            for k, (kind, params) in KINDS.items() if k in MAX_AGE}
    indexed = defaultdict(dict)
    for r in store.observations():
        i = r["isin"]
        if i not in names:
            continue
        when = clock(r["observed_at"])
        if when > cutoff:
            continue
        k = keys.get((r["kind"], json.dumps(r["params"], sort_keys=True)))
        if k is None:
            continue
        if r["series"] != series_id(i, r["kind"], r["params"]):
            raise ValueError("inconsistent observation identity")
        group = indexed[i].setdefault(k, {})
        if when in group and group[when]["raw_sha256"] != r["raw_sha256"]:
            raise ValueError("ambiguous observation at identical instant")
        group[when] = r

    for i in sorted(names):
        data, sources, gaps = {}, [], []
        for k, group in sorted(indexed[i].items()):
            if cutoff - max(group) > timedelta(days=MAX_AGE[k]):
                gaps.append("Stale observation for " + k)
                continue
            # A quarterly response holds only four quarters. Use earlier snapshots
            # for the year-ago quarter, never annual full_statement lines in is_q.
            times = sorted(group) if k == "is_q" else [max(group)]
            for t in times:
                r = group[t]
                src = _read(store, r)
                sources.append(dict(kind=k, observed_at=t.isoformat(), sha256=r["raw_sha256"]))
                if k == "kr":
                    data[k] = {v.get("name"): v for v in src if isinstance(v, dict)} if isinstance(src, list) else {}
                    continue
                basis = str(src.get("type", "")).lower() if isinstance(src, dict) else ""
                facts = {}
                for label, lines in period_values(src).items():
                    y, m = period_key(label)
                    if not y or not 1 <= m <= 12 or (y, m) > (t.year, t.month):
                        continue
                    if k == "is_q":
                        lines = {key: v for key, v in lines.items() if not key.startswith("fs:")}
                    if lines:
                        facts[y, m] = lines
                if k == "is_q" and t != max(group):
                    data.setdefault(("history", basis), {}).update(facts)
                else:
                    data[k] = (basis, facts)
        yield i, data, sources, gaps


def _latest(data, key, cutoff, max_months):
    basis, history = data.get(key, ("", {}))
    if not history or basis not in ("consolidated", "standalone"):
        return None
    y, m = max(history)
    if (cutoff.year - y) * 12 + cutoff.month - m > max_months:
        return None
    return basis, (y, m), history[y, m]


def _assess(f, data, sources, gaps, cutoff):
    support, risks, checks, facts = [], [], [], {}
    momentum = number(f.get("mom_12_1"))
    if momentum is not None:
        facts["momentum_12_1"] = momentum
    else:
        gaps.append("12–1 momentum unavailable")

    q = _latest(data, "is_q", cutoff, 6)
    if q:
        basis, (y, m), lines = q
        old = data.get(("history", basis), {}).get((y - 1, m), {})
        old = data["is_q"][1].get((y - 1, m), old)
        rev, prev = number(lines.get("revenue")), number(old.get("revenue"))
        profit, prior = number(lines.get("net_profit")), number(old.get("net_profit"))
        facts.update(quarter=f"{y}-{m:02d}", quarterly_basis=basis)
        if rev is not None and prev is not None and prev > 0:
            growth = rev / prev - 1
            facts["revenue_yoy"] = growth
            if growth > 0:
                support.append(f"Revenue grew {growth:.1%} year on year")
            elif growth < 0:
                risks.append(f"Revenue fell {-growth:.1%} year on year")
            if rev > 0 and profit is not None and prior is not None:
                change = profit / rev - prior / prev
                facts["net_margin_change"] = change
                if change < 0:
                    risks.append(f"Net margin fell {-100*change:.2f} percentage points")
                    checks.append("Check whether next quarter's year-on-year margin recovers")
                elif change > 0:
                    support.append(f"Net margin rose {100*change:.2f} percentage points")
    if "revenue_yoy" not in facts:
        gaps.append("No comparable year-ago revenue on the same reporting basis")
    if "net_margin_change" not in facts:
        gaps.append("Net margin comparison unavailable")

    annual = [_latest(data, k, cutoff, 18) for k in ("is_y", "cf", "bs")]
    if all(annual) and len({v[:2] for v in annual}) == 1:
        (basis, (year, month), income), (_, _, cash), (_, _, balance) = annual
        pat = number(income.get("fs:Profit After Tax", income.get("net_profit")))
        cfo = number(cash.get("operating"))
        # Follow the existing quality feature's conservative financial-firm exclusion.
        if number(balance.get("fs:Current Assets")) is not None and pat is not None and pat > 0 and cfo is not None:
            ratio = cfo / pat
            facts.update(cash_conversion=ratio, fiscal_year_end=f"{year}-{month:02d}", annual_basis=basis)
            (support if ratio >= 1 else risks).append(f"Annual operating cash flow covers {ratio:.2f}× earnings")
            checks.append("Recheck cash conversion and working capital at the next annual filing")
    if "cash_conversion" not in facts:
        gaps.append("Cash conversion unavailable or not comparable")

    pe = data.get("kr", {}).get("P/E", {})
    company, sector = number(pe.get("company_value")), number(pe.get("sector_value"))
    if company is not None and sector is not None and min(company, sector) > 0:
        facts["pe_to_sector"] = company / sector
        checks.append(f"P/E is {company/sector:.2f}× sector P/E. Compare growth and leverage before inferring value")
    else:
        gaps.append("Comparable positive P/E unavailable")

    if momentum is not None and momentum > 0 and facts.get("revenue_yoy", 0) < 0:
        checks.append("Positive price momentum conflicts with shrinking sales. Check the next revenue release")
    state = ("MIXED" if support and risks else "SUPPORT_ONLY" if support else
             "CONCERN_ONLY" if risks else "INSUFFICIENT")
    return dict(state=state, facts=facts, support=support, concerns=risks,
                next_checks=checks, gaps=gaps, observations=sources)


def reviews(features, as_of, root=None):
    cutoff = clock(as_of)
    snapshots = (_snapshots(root, features, cutoff) if root is not None else
                 ((i, {}, [], ["No fundamentals store supplied"]) for i in sorted(features)))
    return {i: _assess(features[i], data, sources, gaps, cutoff) for i, data, sources, gaps in snapshots}
