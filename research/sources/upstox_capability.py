"""Upstox-only capability profile of the pilot's stored responses.

Everything here is computed from Upstox's own data: daily candles, Upstox's
own dated corporate actions and one market-quote snapshot. No held exchange
file is read, so the result stands whatever the owner decides on D2 (continued
use of the held NSE copies). Cross-source agreement is reported separately by
``research.sources.upstox_history`` and only under D2.

What it measures, per series:

* **coverage**: first and last date, rows per year, and sessions missing or
  extra against a reference calendar built from Upstox's own Nifty 50 series
  (the reference's own completeness is checked against the large caps);
* **delisted keys**: whether a key is served at all and where it ends;
* **split/bonus behaviour**: at each of Upstox's own dated share-count events,
  the open gap and close ratio across the ex-date in Upstox's candles. A raw
  series drops by the share factor; an adjusted one does not. Volume across the
  event is reported too. Dividend adjustment is small against daily noise and
  cannot be decided from one source: it is reported as undetermined;
* **discontinuities**: every move of 25% or more, and whether a dated event
  explains it;
* **cross-endpoint agreement**: market-quote OHLC (1d) against the daily candle
  for the same date.

Nothing here makes a predictive look or uses outcomes.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Any, Mapping, Sequence

from data import upstox_client as U

IST = timezone(timedelta(hours=5, minutes=30))
REFERENCE_KEY = "NSE_INDEX|Nifty 50"
JUMP = 0.25                       # |move| >= 25% is listed as a discontinuity
_RATIO = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)\s*$")


# ------------------------------------------------------------------ calendar --
def reference_calendar(series: Mapping[str, Mapping[str, Any]], *, reference_key: str = REFERENCE_KEY) -> dict:
    """Session dates from Upstox's own reference index, with its completeness checked against the equities.

    A date on which at least two of the served equity series trade but the
    reference index has no candle is reported as a possible reference gap; it
    is not added, so the calendar stays one source's statement."""
    ref = next((s for s in series.values() if s.get("key") == reference_key), None)
    dates = sorted({r["date"] for r in (ref or {}).get("rows", [])})
    if not dates:
        return {"reference_key": reference_key, "sessions": 0, "dates": []}
    eq_counts = Counter(r["date"] for s in series.values() if str(s.get("key", "")).startswith("NSE_EQ|")
                        for r in s.get("rows", []))
    lo, hi = dates[0], dates[-1]
    have = set(dates)
    gaps = sorted(d for d, n in eq_counts.items() if n >= 2 and lo <= d <= hi and d not in have)
    return {"reference_key": reference_key, "sessions": len(dates), "first": lo, "last": hi,
            "possible_reference_gaps": len(gaps), "possible_reference_gap_sample": gaps[:10], "dates": dates}


def coverage(rows: Sequence[Mapping[str, Any]], calendar: Sequence[str] = ()) -> dict:
    dates = [r["date"] for r in rows]
    if not dates:
        return {"served": False, "rows": 0}
    first, last = dates[0], dates[-1]
    out: dict = {"served": True, "rows": len(dates), "first": first, "last": last,
                 "rows_by_year": dict(sorted(Counter(d[:4] for d in dates).items())),
                 "zero_volume_days": sum(1 for r in rows if r.get("volume") == 0),
                 "flat_bars": sum(1 for r in rows if r["open"] == r["high"] == r["low"] == r["close"])}
    if calendar:
        cal = sorted(calendar)
        have = set(dates)
        span = [d for d in cal if first <= d <= last]
        missing = [d for d in span if d not in have]
        extra = [d for d in dates if cal[0] <= d <= cal[-1] and d not in set(cal)]
        weekend = [d for d in missing if datetime.fromisoformat(d).weekday() >= 5]
        weekday = [d for d in missing if datetime.fromisoformat(d).weekday() < 5]
        out.update(calendar_sessions_in_span=len(span), missing_vs_calendar=len(missing),
                   missing_by_year=dict(sorted(Counter(d[:4] for d in missing).items())),
                   missing_weekend_sessions=len(weekend), missing_weekday_sessions=len(weekday),
                   missing_weekday_runs=missing_runs(weekday, span),
                   missing_sample=missing[:12], extra_vs_calendar=len(extra), extra_sample=extra[:12],
                   calendar_sessions_before_first=sum(1 for d in cal if d < first),
                   calendar_sessions_after_last=sum(1 for d in cal if d > last))
    stamps = Counter(str(r.get("timestamp", ""))[10:19] for r in rows)
    out["timestamp_times"] = dict(stamps.most_common(4))
    return out


def missing_runs(missing: Sequence[str], span: Sequence[str]) -> list[dict]:
    """Contiguous runs of missing calendar sessions (consecutive in the calendar), longest first."""
    pos = {d: i for i, d in enumerate(span)}
    runs: list[list[str]] = []
    for d in sorted(missing, key=lambda x: pos.get(x, -1)):
        if runs and pos.get(d, -9) == pos.get(runs[-1][-1], -99) + 1:
            runs[-1].append(d)
        else:
            runs.append([d])
    runs.sort(key=len, reverse=True)
    return [{"from": r[0], "to": r[-1], "sessions": len(r)} for r in runs[:8]]


# -------------------------------------------------------------- discontinuity --
def discontinuities(rows: Sequence[Mapping[str, Any]], *, threshold: float = JUMP) -> list[dict]:
    out = []
    for prev, cur in zip(rows, rows[1:]):
        pc = prev["close"]
        if pc <= 0:
            continue
        gap, ratio = cur["open"] / pc, cur["close"] / pc
        if abs(gap - 1) >= threshold or abs(ratio - 1) >= threshold:
            out.append({"date": cur["date"], "prev_date": prev["date"], "open_gap": round(gap, 4),
                        "close_ratio": round(ratio, 4)})
    return out


# ---------------------------------------------------------- corporate actions --
def ratio_parts(ratio: Any) -> tuple[float, float] | None:
    m = _RATIO.match(str(ratio or ""))
    if not m:
        return None
    a, b = float(m.group(1)), float(m.group(2))
    return (a, b) if a > 0 and b > 0 else None


def share_factor(event: Mapping[str, Any]) -> tuple[float | None, str]:
    """(new shares per old share, how it was read) for a bonus or split; never guessed.

    The ratio's format is checked against the event's free-text details through
    the panel's adjudicated subject parser when the details carry a ratio. A
    ratio alone is read under the stated assumption and labelled as such."""
    kind = str(event.get("kind") or "").lower()
    parts = ratio_parts(event.get("ratio"))
    from_ratio = None
    if parts:
        a, b = parts
        if kind == "bonus":
            from_ratio = (a + b) / b                 # a new shares for every b held
        elif kind == "split":
            from_ratio = max(a, b) / min(a, b)       # a split never reduces the share count
    from_text = None
    details = str(event.get("details") or "")
    if details:
        try:
            from research.panel.fullpanel import parse_share_count_subject
            parsed = parse_share_count_subject(details)
        except Exception:                            # the text parser is advisory here
            parsed = None
        if parsed is not None and parsed[1]:
            from_text = float(parsed[1])
    if from_ratio and from_text:
        if abs(from_ratio - from_text) < 1e-9:
            return from_ratio, "RATIO_AND_DETAILS_AGREE"
        return None, f"RATIO_DETAILS_DISAGREE({from_ratio:g} vs {from_text:g})"
    if from_text:
        return from_text, "DETAILS_ONLY"
    if from_ratio:
        return from_ratio, "RATIO_ASSUMED_FORMAT"
    return None, "UNREADABLE"


def _median(xs: Sequence[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return median(xs) if xs else None


def event_behaviour(rows: Sequence[Mapping[str, Any]], ex_date: str, factor: float) -> dict:
    """How the series behaves across one share-count ex-date (Upstox candles only)."""
    dates = [r["date"] for r in rows]
    if not dates or ex_date < dates[0] or ex_date > dates[-1]:
        return {"verdict": "OUTSIDE_SERIES"}
    i = next(k for k, d in enumerate(dates) if d >= ex_date)
    if i == 0:
        return {"verdict": "NO_PRIOR_SESSION"}
    prev, cur = rows[i - 1], rows[i]
    gap, ratio = cur["open"] / prev["close"], cur["close"] / prev["close"]
    # The nearer hypothesis must also be close in absolute terms: within a quarter of the log factor
    # (about +/-19% for a 1:1 bonus, +/-11% for 1:2), so an ordinary large gap is never read as either.
    d_adj, d_raw, band = abs(math.log(gap)), abs(math.log(gap * factor)), 0.25 * math.log(factor)
    if d_adj < d_raw and d_adj < band:
        verdict = "ADJUSTED"
    elif d_raw < d_adj and d_raw < band:
        verdict = "UNADJUSTED"
    else:
        verdict = "AMBIGUOUS"
    before = _median([r.get("volume") for r in rows[max(0, i - 10):i]])
    after = _median([r.get("volume") for r in rows[i:i + 10]])
    return {"verdict": verdict, "candle_date": cur["date"], "prev_date": prev["date"],
            "open_gap": round(gap, 4), "close_ratio": round(ratio, 4), "raw_expectation": round(1 / factor, 4),
            "volume_median_after_over_before": round(after / before, 3) if before and after else None}


def dividend_behaviour(rows: Sequence[Mapping[str, Any]], events: Sequence[Mapping[str, Any]],
                       market: Sequence[Mapping[str, Any]] = ()) -> dict:
    """INDICATIVE: does the open gap on an ex-dividend date show the dividend (raw) or not (adjusted)?

    For each dividend with an amount, the stock's open gap across the ex-date is
    compared with the raw expectation ``-amount / previous close``, after
    subtracting the reference index's own open gap that day. Under a raw series
    the market-adjusted gap averages the dividend yield; under a back-adjusted
    one it averages zero. With a handful of events this is indicative only, and
    a raw reference (cross-source, D2) is what settles it."""
    dates = [r["date"] for r in rows]
    mkt = {r["date"]: r for r in market}
    mdates = [r["date"] for r in market]
    obs = []
    per_ex: dict[str, float] = {}
    for e in events:                     # several dividends on one ex-date (e.g. interim + special) are one gap
        amt = e.get("amount")
        if e.get("kind") == "dividend" and isinstance(amt, (int, float)) and amt > 0:
            per_ex[e["ex_date"]] = per_ex.get(e["ex_date"], 0.0) + float(amt)
    for ex, amt in sorted(per_ex.items()):
        if not dates or ex <= dates[0] or ex > dates[-1] or ex not in set(dates):
            continue
        i = dates.index(ex)
        prev, cur = rows[i - 1], rows[i]
        gap = cur["open"] / prev["close"] - 1
        m_gap = 0.0
        if ex in mkt and ex in mdates and mdates.index(ex) > 0:
            mp = market[mdates.index(ex) - 1]
            m_gap = mkt[ex]["open"] / mp["close"] - 1
        obs.append({"_conflict": bool(prev.get("conflict") or cur.get("conflict")),
                    "ex_date": ex, "amount": amt, "yield": round(amt / prev["close"], 5),
                    "open_gap": round(gap, 5), "market_open_gap": round(m_gap, 5),
                    "excess_gap": round(gap - m_gap, 5)})
    obs = [o for o in obs if not o.pop("_conflict", False)]
    if not obs:
        return {"events": 0, "verdict": "NO_TESTABLE_DIVIDEND"}
    return {"events": len(obs), "observations": obs}


def pooled_dividend_verdict(observations: Sequence[Mapping[str, Any]]) -> dict:
    """Pool market-adjusted ex-date gaps across names: raw (mean = -yield) or adjusted (mean = 0)?"""
    n = len(observations)
    if n < 3:
        return {"events": n, "verdict": "TOO_FEW_EVENTS"}
    resid_raw = [o["excess_gap"] + o["yield"] for o in observations]      # zero-mean if the series is raw
    resid_adj = [o["excess_gap"] for o in observations]                   # zero-mean if back-adjusted
    def mse(xs):
        return sum(x * x for x in xs) / len(xs)
    mean_gap = sum(resid_adj) / n
    mean_yield = sum(o["yield"] for o in observations) / n
    sd = (sum((x - mean_gap) ** 2 for x in resid_adj) / (n - 1)) ** 0.5
    se = sd / n ** 0.5 if sd > 0 else float("nan")
    z_raw = (mean_gap + mean_yield) / se if se == se and se > 0 else float("nan")   # distance from raw hypothesis
    z_adj = mean_gap / se if se == se and se > 0 else float("nan")                  # distance from adjusted
    if abs(z_adj) > 2 and abs(z_raw) <= 2:
        verdict = "RAW_LIKE"
    elif abs(z_raw) > 2 and abs(z_adj) <= 2:
        verdict = "ADJUSTED_LIKE"
    else:
        verdict = "UNDETERMINED"
    return {"events": n, "mean_excess_gap": round(mean_gap, 5), "mean_yield": round(mean_yield, 5),
            "se": round(se, 5) if se == se else None, "z_vs_raw": round(z_raw, 2) if z_raw == z_raw else None,
            "z_vs_adjusted": round(z_adj, 2) if z_adj == z_adj else None,
            "mse_raw": round(mse(resid_raw), 7), "mse_adjusted": round(mse(resid_adj), 7),
            "verdict": f"{verdict} (indicative; settled only by a raw reference)"}


def corporate_action_profile(rows: Sequence[Mapping[str, Any]], raw_list: Any,
                             market: Sequence[Mapping[str, Any]] = ()) -> dict:
    events, issues = U.corporate_actions_to_events(raw_list if isinstance(raw_list, list) else [])
    kinds = Counter(e["kind"] for e in events)
    share = []
    for e in events:
        if e["kind"] not in ("bonus", "split"):
            continue
        factor, how = share_factor(e)
        item = {"kind": e["kind"], "ex_date": e["ex_date"], "announced": e.get("announced"), "ratio": e.get("ratio"),
                "factor": factor, "factor_read": how}
        if factor and factor > 1:
            item.update(event_behaviour(rows, e["ex_date"], factor))
            item["history_before_event_under_this_key"] = bool(rows) and rows[0]["date"] < e["ex_date"]
        else:
            item["verdict"] = "FACTOR_UNKNOWN"
        share.append(item)
    exs = [e["ex_date"] for e in events]
    return {"events": len(events), "kinds": dict(kinds), "first_ex": min(exs) if exs else None,
            "last_ex": max(exs) if exs else None, "parse_issues": issues[:10], "parse_issue_count": len(issues),
            "share_count_events": share, "dividends": dividend_behaviour(rows, events, market)}


# ------------------------------------------------------- cross-endpoint check --
def _ist_date(ts: Any) -> str | None:
    try:
        if isinstance(ts, (int, float)) or str(ts).isdigit():
            return datetime.fromtimestamp(int(ts) / 1000, IST).date().isoformat()
        return datetime.fromisoformat(str(ts)).astimezone(IST).date().isoformat()
    except (TypeError, ValueError, OverflowError):
        return None


def quote_agreement(quote_data: Mapping[str, Any], series_by_key: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[dict]:
    """market-quote OHLC (1d) bars against the daily candle of the same date, field by field, in paise."""
    out = []
    for qkey, q in (quote_data or {}).items():
        if not isinstance(q, Mapping):
            continue
        token = str(q.get("instrument_token") or "")
        rows = {r["date"]: r for r in series_by_key.get(token, [])}
        for leg in ("prev_ohlc", "live_ohlc"):
            bar = q.get(leg)
            if not isinstance(bar, Mapping):
                continue
            d = _ist_date(bar.get("ts"))
            cand = rows.get(d) if d else None
            item = {"quote_key": qkey, "instrument_key": token, "leg": leg, "date": d, "candle_found": cand is not None}
            if cand is not None:
                diffs = {}
                for f in ("open", "high", "low", "close", "volume"):
                    if bar.get(f) is None or cand.get(f) is None:
                        continue
                    diffs[f] = (round(float(bar[f]) - float(cand[f]), 2) if f != "volume"
                                else int(float(bar[f]) - float(cand[f])))
                item["diff"] = diffs
                item["prices_equal"] = all(abs(v) < 0.005 for k, v in diffs.items() if k != "volume")
            out.append(item)
    return out


# -------------------------------------------------------------------- profile --
def _series_issues(records: Sequence[Mapping[str, Any]], key: str) -> list[str]:
    out = []
    for r in records:
        if r.get("instrument_key") == key and r.get("status") == "OK":
            out += list(r.get("issues") or [])
    return out


def profile(series: Mapping[str, Mapping[str, Any]], ca_lists: Mapping[str, Any],
            quotes: Sequence[tuple[Mapping[str, Any], Any]], *, store_records: Sequence[Mapping[str, Any]] = ()) -> dict:
    cal = reference_calendar(series)
    cal_dates = cal.pop("dates")
    out: dict = {"source": "upstox_api only", "calendar": cal, "series": {}, "corporate_actions": {},
                 "quote_agreement": []}
    by_key = {}
    for label, s in series.items():
        rows, key = s.get("rows", []), s.get("key")
        by_key[key] = rows
        issues = _series_issues(store_records, key)
        cov = coverage(rows, cal_dates if key != REFERENCE_KEY else ())
        codes = sorted({r.get("code") for r in store_records
                        if r.get("instrument_key") == key and r.get("status") in ("NOT_SERVED", "ERROR")})
        if not rows and codes:
            cov["not_served_codes"] = codes
        out["series"][label] = {"key": key, **cov, "window_conflicts": len(s.get("conflicts", [])),
                                "integrity_issue_count": len(issues), "integrity_issue_sample": issues[:8],
                                "discontinuities": discontinuities(rows)}
        if key.startswith("NSE_EQ|"):
            isin = key.split("|", 1)[1]
            if isin in ca_lists:
                ref_rows = next((x.get("rows", []) for x in series.values() if x.get("key") == REFERENCE_KEY), [])
                ca = corporate_action_profile(rows, ca_lists[isin], ref_rows)
                out["corporate_actions"][label] = ca
                ex = {e["ex_date"] for e in ca["share_count_events"]}
                for d in out["series"][label]["discontinuities"]:
                    d["dated_share_event"] = d["date"] in ex
    for rec, data in quotes:
        out["quote_agreement"] += [{"fetched_ist": rec.get("ist_fetch"), **q}
                                   for q in quote_agreement(data if isinstance(data, Mapping) else {}, by_key)]
    out["summary"] = summarize(out)
    return out


def summarize(p: Mapping[str, Any]) -> dict:
    verdicts = Counter(e.get("verdict") for ca in p["corporate_actions"].values() for e in ca["share_count_events"])
    unexplained = {label: [d["date"] for d in s["discontinuities"] if not d.get("dated_share_event")]
                   for label, s in p["series"].items()}
    qa = [q for q in p["quote_agreement"] if q.get("candle_found")]
    div_obs = [o for ca in p["corporate_actions"].values() for o in ca["dividends"].get("observations", [])]
    exs = [ca[k] for ca in p["corporate_actions"].values() for k in ("first_ex", "last_ex") if ca.get(k)]
    return {
        "served": {label: s["served"] for label, s in p["series"].items()},
        "first_date": {label: s.get("first") for label, s in p["series"].items()},
        "last_date": {label: s.get("last") for label, s in p["series"].items()},
        "missing_vs_reference": {label: s.get("missing_vs_calendar") for label, s in p["series"].items()
                                 if "missing_vs_calendar" in s},
        "window_conflicts": sum(s["window_conflicts"] for s in p["series"].values()),
        "integrity_issues": sum(s["integrity_issue_count"] for s in p["series"].values()),
        "share_event_verdicts": dict(verdicts),
        "split_bonus_adjustment": ("ADJUSTED" if verdicts and set(verdicts) == {"ADJUSTED"} else
                                   "UNADJUSTED" if verdicts and set(verdicts) == {"UNADJUSTED"} else
                                   "MIXED_OR_UNDETERMINED" if verdicts else "NO_TESTABLE_EVENT"),
        "corporate_action_window": {"earliest_ex": min(exs) if exs else None, "latest_ex": max(exs) if exs else None,
                                    "names_with_events": sum(1 for ca in p["corporate_actions"].values() if ca["events"]),
                                    "names_queried": len(p["corporate_actions"])},
        "dividend_adjustment": pooled_dividend_verdict(div_obs),
        "unexplained_discontinuities": {k: v for k, v in unexplained.items() if v},
        "quote_vs_candle": {"compared": len(qa), "prices_equal": sum(1 for q in qa if q.get("prices_equal"))},
    }
