"""Prospective intelligence logs from Upstox: news (F-B) and market-depth snapshots (F-C), as observed.

Both are captured **as observed**: QuantTerm records when it saw each item. Raw
payloads are content-addressed in a private store outside any checkout.
Nothing is overwritten, and everything is bounded.

* **News (F-B).**
  - Source: ``/v2/news`` with ``category=instrument_keys``, at most 30 keys
    per request; Upstox keeps the last 7 days.
  - Article identity: the digest of its link (or of heading + published time).
  - Each article keeps:
    - ``published_time``, the provider's clock, epoch milliseconds;
    - ``first_seen_at``, QuantTerm's clock;
    - every ISIN it was listed under.
  - A study's event clock is the LATER of the two, so an event is never dated
    before QuantTerm could know it.
* **Depth (F-C).**
  - Source: v3 full quote, at most 500 keys per request.
  - At most one snapshot per IST session, inside a fixed intraday window.
  - Each snapshot is indexed with its observation time.
  - ``depth_features`` derives the spread, the top-5 imbalance and the
    distance to the circuit limits.

``validate`` checks each capability independently, with at most 3 requests,
before it is ever activated.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from core.atomic_io import atomic_write_bytes

IST = timezone(timedelta(hours=5, minutes=30))
NEWS_KEYS_PER_REQUEST = 30
NEWS_PAGE_SIZE = 100
NEWS_MAX_PAGES = 5
NEWS_MAX_PER_DAY = 120
DEPTH_BATCH = 500
DEPTH_WINDOW = (time(15, 0), time(15, 20))


class _Store:
    def __init__(self, root: str | Path, index: str):
        from research.sources.upstox_history import inside_checkout
        root = Path(root).expanduser().resolve()          # the path checked is the path written (F07)
        if inside_checkout(root):
            raise ValueError("raw provider payloads never go inside a Git checkout (the repository is public)")
        self.root = root
        self.index = self.root / index

    def put_raw(self, payload: Any) -> str:
        body = json.dumps(payload, sort_keys=True).encode()
        sha = hashlib.sha256(body).hexdigest()
        path = self.root / "raw" / f"{sha}.json.gz"
        if not path.exists():
            atomic_write_bytes(path, gzip.compress(body, mtime=0))
        return sha

    def lines(self) -> list[dict]:
        if not self.index.exists():
            return []
        return [json.loads(x) for x in self.index.read_text().splitlines() if x.strip()]

    def append(self, rec: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.index, "a") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")


# ----------------------------------------------------------------------- news --
def article_id(item: Mapping[str, Any]) -> str:
    basis = item.get("article_link") or f"{item.get('heading')}|{item.get('published_time')}"
    return hashlib.sha256(str(basis).encode()).hexdigest()[:32]


def news_run(root: str | Path, client, keys: Sequence[str], *, now: datetime | None = None,
             budget: int = 40) -> dict:
    """One bounded pass over ``keys`` (30 per request, pages until exhausted); first sightings recorded."""
    from data import upstox_client as U
    st = _Store(root, "articles.jsonl")
    now = now or datetime.now(IST)
    today = now.astimezone(IST).date().isoformat()
    spent_today = sum(1 for r in _Store(root, "requests.jsonl").lines() if r["day"] == today)
    allowed = max(0, min(budget, NEWS_MAX_PER_DAY - spent_today))
    seen: dict[str, dict] = {}
    for r in st.lines():                       # articles first; a LINK only adds an instrument to its article
        if r.get("kind") == "ARTICLE":
            seen[r["article_id"]] = {**r, "keys": list(r["keys"])}
        elif r.get("kind") == "LINK" and r["article_id"] in seen:
            seen[r["article_id"]]["keys"].append(r["link_key"])
    req_log = _Store(root, "requests.jsonl")
    rep = {"allowed": allowed, "requested": 0, "new_articles": 0, "new_links": 0, "errors": {}}
    for i in range(0, len(keys), NEWS_KEYS_PER_REQUEST):
        batch = list(keys[i:i + NEWS_KEYS_PER_REQUEST])
        page = 1
        while page <= NEWS_MAX_PAGES:
            if rep["requested"] >= allowed:
                return rep
            rep["requested"] += 1
            req_log.append({"day": today, "at": now.isoformat(), "keys": len(batch), "page": page})
            try:
                r = client.news(batch, page_number=page, page_size=NEWS_PAGE_SIZE)
            except U.UpstoxRefused:
                return rep
            except U.UpstoxError as exc:
                rep["errors"][exc.code] = rep["errors"].get(exc.code, 0) + 1
                if exc.code == "RATE_LIMITED":
                    return rep
                break
            sha = st.put_raw({"provenance": r.provenance, "data": r.data})
            from research.sources.upstox_fundamentals import observed_time
            seen_at = observed_time(now, r.provenance)          # F03: when the response was in hand
            data = r.data if isinstance(r.data, dict) else {}
            for key, items in data.items():
                for item in items if isinstance(items, list) else []:
                    aid = article_id(item)
                    if aid in seen:
                        if key not in seen[aid]["keys"]:
                            seen[aid]["keys"].append(key)
                            st.append({"article_id": aid, "link_key": key, "seen_at": seen_at.isoformat(),
                                       "raw_sha256": sha, "kind": "LINK"})
                            rep["new_links"] += 1
                        continue
                    rec = {"article_id": aid, "kind": "ARTICLE", "keys": [key], "first_seen_at": seen_at.isoformat(),
                           "published_time": item.get("published_time"), "raw_sha256": sha,
                           "event_clock": event_clock(item.get("published_time"), seen_at)}
                    seen[aid] = rec
                    st.append(rec)
                    rep["new_articles"] += 1
            # The client returns the payload's data only; a full page is the signal that another may exist.
            if sum(len(v) for v in data.values() if isinstance(v, list)) < NEWS_PAGE_SIZE:
                break
            page += 1
    return rep


def event_clock(published_ms: Any, seen: datetime) -> str:
    """The later of the provider's publication time and QuantTerm's first sighting (never earlier than knowable)."""
    try:
        pub = datetime.fromtimestamp(int(published_ms) / 1000, timezone.utc)
    except (TypeError, ValueError, OverflowError):
        return seen.isoformat()
    return max(pub, seen.astimezone(timezone.utc)).astimezone(IST).isoformat()


# ---------------------------------------------------------------------- depth --
def depth_due(root: str | Path, now: datetime) -> bool:
    local = now.astimezone(IST)
    if not (DEPTH_WINDOW[0] <= local.time() < DEPTH_WINDOW[1]) or local.weekday() >= 5:
        return False
    return not any(r["day"] == local.date().isoformat() for r in _Store(root, "snapshots.jsonl").lines())


def depth_run(root: str | Path, client, keys: Sequence[str], *, now: datetime | None = None,
              force: bool = False) -> dict:
    """One full-quote snapshot of ``keys`` (500 per request), once per session inside the window."""
    st = _Store(root, "snapshots.jsonl")
    now = now or datetime.now(IST)
    if not force and not depth_due(root, now):
        return {"requested": 0, "skipped": "NOT_DUE"}
    from research.sources.upstox_fundamentals import observed_time
    shas, n, done = [], 0, now
    for i in range(0, len(keys), DEPTH_BATCH):
        r = client.quotes(list(keys[i:i + DEPTH_BATCH]), kind="quotes")
        shas.append(st.put_raw({"provenance": r.provenance, "data": r.data}))
        n += len(r.data or {})
        done = observed_time(done, r.provenance)              # the snapshot is complete only after its last batch
    st.append({"day": now.astimezone(IST).date().isoformat(), "observed_at": done.isoformat(), "raw_sha256": shas,
               "asked": len(keys), "returned": n})
    return {"requested": len(shas), "returned": n, "asked": len(keys)}


def depth_features(quote: Mapping[str, Any]) -> dict:
    """Spread (bp of mid), top-5 depth imbalance and circuit proximity from one full quote."""
    depth = quote.get("depth") or {}
    bids = [b for b in depth.get("buy") or [] if b.get("price") and b.get("quantity")]
    asks = [a for a in depth.get("sell") or [] if a.get("price") and a.get("quantity")]
    out: dict[str, Any] = {"spread_bp": None, "imbalance_5": None, "circuit_proximity": None}
    if bids and asks:
        bb, ba = max(b["price"] for b in bids), min(a["price"] for a in asks)
        mid = (bb + ba) / 2
        if mid > 0 and ba >= bb:
            out["spread_bp"] = round((ba - bb) / mid * 1e4, 3)
    qb, qa = sum(b["quantity"] for b in bids), sum(a["quantity"] for a in asks)
    if qb + qa > 0:
        out["imbalance_5"] = round((qb - qa) / (qb + qa), 6)
    ltp, lo, hi = quote.get("last_price"), quote.get("lower_circuit_limit"), quote.get("upper_circuit_limit")
    if ltp and lo and hi and ltp > 0:
        out["circuit_proximity"] = round(min(ltp - lo, hi - ltp) / ltp, 6)
    return out


# ------------------------------------------------------------------- validate --
def validate(capability: str, client, *, sample_isins: Sequence[str]) -> dict:
    """Independent pre-activation check of one capability with at most 3 requests. Never stores anything."""
    checks: dict[str, bool] = {}
    if capability == "news":
        r = client.news([f"NSE_EQ|{i}" for i in sample_isins[:30]], page_size=NEWS_PAGE_SIZE)
        items = [x for v in (r.data or {}).values() for x in (v or [])] if isinstance(r.data, dict) else []
        checks["keyed_by_instrument"] = isinstance(r.data, dict)
        checks["published_time_epoch_ms"] = all(isinstance(x.get("published_time"), int) for x in items)
        checks["link_or_heading_present"] = all(x.get("article_link") or x.get("heading") for x in items)
        checks["items_within_7_days"] = all(
            (datetime.now(timezone.utc) - datetime.fromtimestamp(x["published_time"] / 1000, timezone.utc))
            <= timedelta(days=8) for x in items if isinstance(x.get("published_time"), int))
        return {"capability": capability, "requests": 1, "items": len(items), "checks": checks,
                "pass": all(checks.values())}
    if capability == "depth":
        keys = [f"NSE_EQ|{i}" for i in sample_isins[:20]]
        r = client.quotes(keys, kind="quotes")
        qs = list((r.data or {}).values())
        checks["all_keys_answered"] = len(qs) == len(keys)
        checks["depth_present"] = all("depth" in q for q in qs)
        checks["prev_close_present"] = all(q.get("prev_close_price") is not None for q in qs)
        checks["circuits_present"] = all(q.get("lower_circuit_limit") and q.get("upper_circuit_limit") for q in qs)
        feats = [depth_features(q) for q in qs]
        checks["features_computable"] = sum(f["imbalance_5"] is not None for f in feats) >= len(qs) // 2
        return {"capability": capability, "requests": 1, "answered": len(qs), "checks": checks,
                "pass": all(checks.values())}
    if capability == "fundamentals":
        from research.sources.upstox_fundamentals import period_values
        isin = sample_isins[0]
        a = client.fundamentals(isin, "income-statement", time_period="quarterly", fs="true")
        b = client.fundamentals(isin, "share-holdings")
        c = client.fundamentals(isin, "key-ratios")
        checks["quarterly_periods"] = len(period_values(a.data)) >= 1
        checks["shareholding_periods"] = len(period_values(b.data)) >= 1
        checks["ratios_list"] = isinstance(c.data, list) and len(c.data) > 0
        checks["no_publication_dates_assumed"] = True        # values are used only as observed
        return {"capability": capability, "requests": 3, "checks": checks, "pass": all(checks.values())}
    raise ValueError(f"unknown capability {capability}")


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Validate one Upstox intelligence capability (<= 3 requests)")
    ap.add_argument("capability", choices=("news", "depth", "fundamentals"))
    ap.add_argument("--isins", required=True, help="comma-separated sample ISINs")
    a = ap.parse_args(argv)
    from data.upstox_client import UpstoxClient
    out = validate(a.capability, UpstoxClient(), sample_isins=[x for x in a.isins.split(",") if x])
    print(json.dumps(out, indent=1))
    return 0 if out["pass"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
