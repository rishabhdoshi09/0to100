"""Closing-price semantics check: is the collector's evening bar close the exchange's official close?

The collector stores each session's bar from the evening market-quote snapshot
(``live_ohlc``). NSE's official closing price is a last-30-minute weighted
average, not the last trade.

The next session's v3 full quote carries ``prev_close_price``, the exchange's
close for the previous session. This tool compares, for every stored name:
- the stored evening close against ``prev_close_price``.

It uses only Upstox, a permitted source: one full-quote request per 500 keys
(7 for the universe), stored content-addressed beside the pilot store. No held
NSE file is read.

The result's classes:

* ``EQUAL``: the evening close is the official close (within half a paisa).
* ``EX_DATE_ADJUSTED``: the official previous close is the stored close times
  a corporate-action base adjustment. On an ex-date the exchange adjusts the
  base price, which an ex-date in Upstox's CA list explains. It is reported
  separately, never counted as a disagreement.
* ``DIFFERENT``: the evening close is not the official close.
* ``NO_QUOTE``: the name has no quote.

Run it after 09:15 IST on the session after the stored one, so that
``prev_close_price`` unambiguously refers to the stored session.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping

from data import upstox_client as U

TOL = 0.005
BATCH = 500


def compare(stored: Mapping[str, float], quotes: Mapping[str, Mapping], ex_dated: set[str] = frozenset()) -> dict:
    """``stored``: instrument key -> evening close; ``quotes``: full-quote data keyed by anything."""
    by_key = {str(q.get("instrument_token")): q for q in quotes.values() if isinstance(q, Mapping)}
    classes: dict[str, list[str]] = {"EQUAL": [], "EX_DATE_ADJUSTED": [], "DIFFERENT": [], "NO_QUOTE": []}
    diffs = []
    for key, close in stored.items():
        q = by_key.get(key)
        prev = q.get("prev_close_price") if q else None
        if prev is None:
            classes["NO_QUOTE"].append(key)
            continue
        d = float(prev) - float(close)
        if abs(d) <= TOL:
            classes["EQUAL"].append(key)
        elif key in ex_dated:
            classes["EX_DATE_ADJUSTED"].append(key)
        else:
            classes["DIFFERENT"].append(key)
            diffs.append({"key": key, "abs_diff_paise": round(abs(d) * 100, 1),
                          "rel_diff_bp": round(abs(d) / float(close) * 1e4, 2) if close else None})
    n = sum(len(v) for k, v in classes.items() if k != "NO_QUOTE")
    out = {"compared": n, "counts": {k: len(v) for k, v in classes.items()},
           "equal_share": round(len(classes["EQUAL"]) / n, 6) if n else None,
           "different_sample": sorted(diffs, key=lambda x: -x["rel_diff_bp"])[:20]}
    if diffs:
        bps = sorted(x["rel_diff_bp"] for x in diffs if x["rel_diff_bp"] is not None)
        out["different_rel_bp_median"] = bps[len(bps) // 2]
    return out


def stored_closes(collector_root: str | Path, session: str) -> dict[str, float]:
    """Evening closes the collector committed for ``session`` (instrument key -> close)."""
    from research.prospective.upstox_collector import UpstoxStore
    store = UpstoxStore(Path(collector_root))
    bars = store.bars(date.fromisoformat(session))
    return {f"NSE_EQ|{r.isin}": float(r.close) for r in bars.itertuples(index=False)}


def fetch_full_quotes(client: U.UpstoxClient, keys: list[str], store_dir: Path) -> tuple[dict, list[dict]]:
    """Full quotes in batches of 500; each raw response stored by digest (private, outside the repository)."""
    from research.sources.upstox_history import Store, inside_checkout
    if inside_checkout(store_dir):
        raise U.UpstoxRefused("raw provider payloads never go inside a Git checkout")
    st = Store(store_dir)
    data, provs = {}, []
    for i in range(0, len(keys), BATCH):
        resp = client.quotes(keys[i:i + BATCH], kind="quotes")
        sha = st.put_raw({"provenance": resp.provenance, "data": resp.data})
        st.append({"chunk_id": f"full-quote/{resp.provenance.get('fetched_at')}/{i}", "kind": "full_quote",
                   "status": "OK", "raw_sha256": sha, "n": len(resp.data or {}),
                   "recorded_at": datetime.now(timezone.utc).isoformat(), "provenance": resp.provenance})
        data.update(resp.data or {})
        provs.append(resp.provenance)
    return data, provs


def main(argv: Iterable[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Closing-price semantics: evening bar close vs next-day prev_close_price")
    ap.add_argument("--collector-root", required=True, help="a root holding the session's committed bars")
    ap.add_argument("--session", required=True, help="the stored session (YYYY-MM-DD)")
    ap.add_argument("--store", required=True, help="where raw full-quote responses are kept (outside the repo)")
    ap.add_argument("--ex-dated", default="", help="comma-separated keys with an ex-date on the next session")
    ap.add_argument("--max-requests", type=int, default=7)
    a = ap.parse_args(list(argv) if argv is not None else None)
    stored = stored_closes(a.collector_root, a.session)
    keys = sorted(stored)
    need = (len(keys) + BATCH - 1) // BATCH
    if need > a.max_requests:
        print(json.dumps({"error": "OVER_BUDGET", "requests_needed": need, "max_requests": a.max_requests}))
        return 2
    client = U.UpstoxClient()
    quotes, provs = fetch_full_quotes(client, keys, Path(a.store))
    result = compare(stored, quotes, {k for k in a.ex_dated.split(",") if k})
    result.update(session=a.session, requests=len(provs), fetched_at=[p.get("fetched_at") for p in provs])
    Path(a.store, f"close_check_{a.session}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "different_sample"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
