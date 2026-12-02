"""B1 bounds evaluation, exactly as registered (results register, amendment of 2 Dec 2026 22:14 IST).

Offer terms come from each Letter of Offer collected from SEBI's public filings; prices from the Upstox
collector's held panel (no request). Per event: entry at the close of the last session before the record date,
the largest holding under Rs 2 lakh at that close with a 10% buffer; unaccepted shares sold at the close of the
first session after the payment/return date; era-C tax and statutory costs via `research.events.buyback_sim`.
Writes per-event detail PRIVATELY to --out; prints aggregates only (the repository is public).
"""
from __future__ import annotations

import argparse
import json
import math
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from research.events import buyback_sim as B
from research.prospective import upstox_collector as X

DATE_RX = r"(?:[A-Z][a-z]+day,?\s*)?((?:[A-Z][a-z]+\s+\d{1,2},?\s+\d{4})|(?:\d{1,2}(?:st|nd|rd|th)?\s+[A-Z][a-z]+,?\s+\d{4}))"


def _date(s: str):
    try:
        return pd.Timestamp(pd.to_datetime(re.sub(r"(\d)(st|nd|rd|th)", r"\1", s).replace(",", ""))).normalize()
    except (ValueError, TypeError):
        return None


def parse_lof(text: str) -> dict:
    t = re.sub(r"[ \t ]+", " ", text)
    out = {}
    m = re.search(r"(?:at a price of|Buyback Price of|Buy-?back Price\W{0,5}(?:i\.e\.|being)?)\s*(?:Rs\.?|₹|INR)\s*([\d,]+(?:\.\d+)?)", t)
    out["price"] = float(m.group(1).replace(",", "")) if m else None
    isins = re.findall(r"\bINE[0-9A-Z]{9}\b", t)
    out["isin"] = max(set(isins), key=isins.count) if isins else None
    m = re.search(r"Record Date[^0-9A-Za-z]{0,6}(?:\(?“?Record Date”?\)?\W{0,4})?(?:i\.e\.?|being|is|of|:)?\s*" + DATE_RX, t)
    out["record_date"] = _date(m.group(1)) if m else None
    m = re.search(r"Small Shareholders?\W{0,3}\s*(\d+)\s*(?:\([A-Za-z\s-]+\))?\s*(?:fully paid[- ]up\s*)?Equity Shares?\s*(?:out of|for) every\s*(\d+)", t)
    if not m:
        m = re.search(r"(\d+)\s*(?:\([A-Za-z\s-]+\))?\s*(?:fully paid[- ]up\s*)?Equity Shares?\s*(?:out of|for) every\s*(\d+)", t)
    out["small_entitlement"] = int(m.group(1)) / int(m.group(2)) if m and int(m.group(2)) else None
    i = t.lower().find("extinguishment")
    if i > 0:
        region = t[max(0, i - 3000): i + 600]
        ds = sorted({d for d in (_date(x) for x in re.findall(DATE_RX, region)) if d is not None})
        out["payment_date"] = ds[-2] if len(ds) >= 2 else None
    else:
        out["payment_date"] = None
    return out


def lof_text(raw: Path, slug: str) -> Path | None:
    cands = [raw / f"loa_entry_{slug}.txt"] + sorted(raw.glob(f"doc_entry_{slug}__*.txt"))
    for c in cands:
        if c.exists():
            head = c.read_text(errors="ignore")[:20000].lower()
            if "letter of offer" in head and "record date" in head and "post" not in c.name.lower():
                return c
    return None


def month_clustered(x: np.ndarray, months: list) -> dict:
    df = pd.DataFrame({"x": x, "m": months}).groupby("m")["x"].mean()
    k = len(df)
    if k < 2:
        return {"months": k, "mean": float(df.mean()) if k else None, "lower95": None}
    se = df.std(ddof=1) / math.sqrt(k)
    return {"months": k, "mean": float(df.mean()), "lower95": float(df.mean() - stats.t.ppf(0.975, k - 1) * se)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m research.events.b1_study")
    ap.add_argument("--raw", default="/Users/apple/QuantTermResearch/studies/B1-buyback-20261202/raw")
    ap.add_argument("--collector-root", default="/Users/apple/QuantTermResearch/prospective-upstox")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    st = X.UpstoxStore(Path(a.collector_root))
    panel = X._panel(st, st.history_sessions())
    close = panel.pivot(index="date", columns="symbol", values="close").astype(float).sort_index()
    close.index = pd.to_datetime(close.index)
    prior = B.Prior(reject_prob=0.0, delay_prob=0.0)
    events, unparsed = [], []
    for line in (raw / "entries.txt").read_text().split():
        slug = line.rstrip("/").split("/")[-1].removesuffix(".html")
        f = lof_text(raw, slug)
        if f is None:
            unparsed.append({"entry": slug, "reason": "no machine-readable Letter of Offer"})
            continue
        p = parse_lof(f.read_text(errors="ignore"))
        missing = [k for k in ("price", "isin", "record_date", "payment_date", "small_entitlement") if p.get(k) is None]
        if missing:
            unparsed.append({"entry": slug, "reason": "unparsed " + ",".join(missing)})
            continue
        if not (p["record_date"] < p["payment_date"] <= p["record_date"] + pd.Timedelta(days=75)):
            unparsed.append({"entry": slug, "reason": "implausible schedule"})
            continue
        if p["payment_date"] < pd.Timestamp(B.ERA_C_START):
            unparsed.append({"entry": slug, "reason": "not era C"})
            continue
        if p["isin"] not in close.columns:
            unparsed.append({"entry": slug, "reason": "ISIN not in the held panel"})
            continue
        s = close[p["isin"]]
        before = s.loc[: p["record_date"] - pd.Timedelta(days=1)].dropna()
        after = s.loc[p["payment_date"] + pd.Timedelta(days=1):].dropna()
        if before.empty or after.empty:
            unparsed.append({"entry": slug, "reason": "outside the held price window"})
            continue
        buy_d, p0, sell_d, p2 = before.index[-1], float(before.iloc[-1]), after.index[0], float(after.iloc[0])
        rec_close = s.loc[p["record_date"]:].dropna()
        n = B.max_small_shares(p0, 0.10)
        small = bool(rec_close.empty or n * float(rec_close.iloc[0]) <= B.SMALL_CAP_INR)
        offer = B.Offer(p["price"], p["record_date"].date(), p["payment_date"].date(), p["small_entitlement"], None)
        kw = dict(buy_price=p0, buy_date=buy_d.date(), shares=n, sale_price=p2, sale_date=sell_d.date(),
                  payout_date=p["payment_date"].date(), prior=prior)
        k_low = B.accepted_shares(n, p["small_entitlement"], 0.0) if small else 0
        low, high = B.trade(offer, accepted=k_low, **kw), B.trade(offer, accepted=n, **kw)
        be = B.break_even_acceptance(offer, buy_price=p0, buy_date=buy_d.date(), shares=n, sale_price=p2, prior=prior)
        events.append({"entry": slug, "month": str(p["record_date"].to_period("M")), "small": small,
                       "entitlement": p["small_entitlement"], "premium_to_entry": p["price"] / p0 - 1,
                       "unaccepted_move": p2 / p0 - 1, "days": low["days"], "low_excess": low["excess_over_risk_free"],
                       "high_excess": high["excess_over_risk_free"], "break_even_acceptance": be})
    lo = np.array([e["low_excess"] for e in events]); hi = np.array([e["high_excess"] for e in events])
    months = [e["month"] for e in events]
    L, Hh = month_clustered(lo, months), month_clustered(hi, months)
    if L["lower95"] is not None and L["lower95"] > 0:
        verdict = "PASS (entitlement-only bound already clears the rule)"
    elif Hh["mean"] is not None and Hh["mean"] <= 0:
        verdict = "FAIL (even full acceptance loses on average)"
    else:
        verdict = "BLOCKED (result depends on final acceptance)"
    be = [e["break_even_acceptance"] for e in events]
    summary = {"events": len(events), "unparsed": len(unparsed), "unparsed_reasons": [u["reason"] for u in unparsed],
               "entitlement_only": L, "full_acceptance": Hh,
               "median_premium_to_entry": float(np.median([e["premium_to_entry"] for e in events])) if events else None,
               "median_unaccepted_move": float(np.median([e["unaccepted_move"] for e in events])) if events else None,
               "median_entitlement": float(np.median([e["entitlement"] for e in events])) if events else None,
               "break_even_acceptance_quantiles": ([float(np.quantile([b for b in be if b is not None], q))
                                                    for q in (0.25, 0.5, 0.75)] if any(b is not None for b in be) else None),
               "never_breaks_even": sum(b is None for b in be), "small_shareholder_held": sum(e["small"] for e in events),
               "verdict": verdict}
    (out / "b1_events_private.json").write_text(json.dumps({"events": events, "unparsed": unparsed}, indent=1, default=str))
    (out / "b1_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
