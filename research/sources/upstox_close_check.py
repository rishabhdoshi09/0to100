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
U_IST_OFFSET = __import__("datetime").timedelta(hours=5, minutes=30)


EX_TOL = 0.05


def _quote_session(q: Mapping) -> str | None:
    ts = (q.get("ohlc") or {}).get("ts")
    try:
        return datetime.fromtimestamp(int(ts) / 1000, timezone.utc).astimezone(
            timezone(U_IST_OFFSET)).date().isoformat()
    except (TypeError, ValueError, OverflowError):
        return None


def compare(stored: Mapping[str, float], quotes: Mapping[str, Mapping], ex_dated: Mapping[str, float] | set = frozenset(),
            *, expected_next: str | None = None) -> dict:
    """``stored``: instrument key -> evening close; ``quotes``: full-quote data keyed by anything.

    ``ex_dated`` maps a key to the VERIFIED adjusted previous close implied by a dated corporate action (review
    F08); a bare set of keys explains nothing. With ``expected_next`` every quote must belong to that session,
    otherwise it is WRONG_SESSION and never compared."""
    by_key = {str(q.get("instrument_token")): q for q in quotes.values() if isinstance(q, Mapping)}
    expected = ex_dated if isinstance(ex_dated, Mapping) else {}
    classes: dict[str, list[str]] = {"EQUAL": [], "EX_DATE_ADJUSTED": [], "DIFFERENT": [], "NO_QUOTE": [],
                                     "WRONG_SESSION": []}
    diffs = []
    for key, close in stored.items():
        q = by_key.get(key)
        prev = q.get("prev_close_price") if q else None
        if prev is None:
            classes["NO_QUOTE"].append(key)
            continue
        if expected_next is not None and _quote_session(q) != expected_next:
            classes["WRONG_SESSION"].append(key)
            continue
        d = float(prev) - float(close)
        if abs(d) <= TOL:
            classes["EQUAL"].append(key)
        elif key in expected and abs(float(prev) - float(expected[key])) <= EX_TOL:
            classes["EX_DATE_ADJUSTED"].append(key)
        else:
            classes["DIFFERENT"].append(key)
            diffs.append({"key": key, "abs_diff_paise": round(abs(d) * 100, 1),
                          "rel_diff_bp": round(abs(d) / float(close) * 1e4, 2) if close else None})
    n = len(classes["EQUAL"]) + len(classes["EX_DATE_ADJUSTED"]) + len(classes["DIFFERENT"])
    out = {"compared": n, "counts": {k: len(v) for k, v in classes.items()},
           "equal_share": round(len(classes["EQUAL"]) / n, 6) if n else None,
           "different_keys": classes["DIFFERENT"][:200],
           "different_sample": sorted(diffs, key=lambda x: -x["rel_diff_bp"])[:20]}
    if diffs:
        bps = sorted(x["rel_diff_bp"] for x in diffs if x["rel_diff_bp"] is not None)
        out["different_rel_bp_median"] = bps[len(bps) // 2]
    return out


def verified_adjustments(client, keys: list[str], stored: Mapping[str, float], ex_date: str,
                         max_requests: int) -> tuple[dict[str, float], int]:
    """For up to ``max_requests`` keys, Upstox's own dated actions on ``ex_date`` give the adjusted previous close:
    close / factor for a bonus or split whose ratio and details agree, close - amount for dividends."""
    from data.upstox_client import corporate_actions_to_events
    from research.sources.upstox_capability import share_factor
    out, used = {}, 0
    for key in keys[:max_requests]:
        used += 1
        try:
            data = client.fundamentals(key.split("|", 1)[1], "corporate-actions").data
        except U.UpstoxError:
            continue
        events, _ = corporate_actions_to_events(data if isinstance(data, list) else [])
        todays = [e for e in events if e["ex_date"] == ex_date]
        if not todays:
            continue
        price = float(stored[key])
        ok = True
        for e in todays:
            if e["kind"] == "dividend":
                price -= float(e["amount"])
            elif e["kind"] in ("bonus", "split"):
                f, how = share_factor(e)
                if not f or how != "RATIO_AND_DETAILS_AGREE":
                    ok = False
                    break
                price /= f
            else:
                ok = False
                break
        if ok:
            out[key] = round(price, 4)
    return out, used


FIELDS = ("open", "high", "low", "close", "volume")


def _by_token(items: Mapping) -> dict[str, Mapping]:
    return {str(q.get("instrument_token")): q for q in (items or {}).values() if isinstance(q, Mapping)}


def ohlc_semantics(bars: Mapping[str, Mapping], full_quotes: Mapping, ohlc_data: Mapping, session: str) -> dict:
    """After the next session opens: is the OHLC endpoint's ``prev_ohlc`` the exchange's final bar?

    For every asked key whose ``prev_ohlc`` is dated ``session``: does its close equal the official
    ``prev_close_price``, does it equal the evening close, and which evening fields does it keep. Counts only."""
    full, ohlc = _by_token(full_quotes), _by_token(ohlc_data)
    out = {"asked": len(ohlc), "dated": 0, "undated": 0, "close_equals_official": 0, "official_missing": 0,
           "close_equals_evening": 0, "field_equals_evening": {f: 0 for f in FIELDS}}
    for key, item in ohlc.items():
        prev = item.get("prev_ohlc") or {}
        if _quote_session({"ohlc": prev}) != session or key not in bars:
            out["undated"] += 1
            continue
        out["dated"] += 1
        try:
            pc = float(prev["close"])
        except (KeyError, TypeError, ValueError):
            continue
        official = (full.get(key) or {}).get("prev_close_price")
        if official is None:
            out["official_missing"] += 1
        elif abs(pc - float(official)) <= TOL:
            out["close_equals_official"] += 1
        ev = bars[key]
        if abs(pc - float(ev["close"])) <= TOL:
            out["close_equals_evening"] += 1
        for f in FIELDS:
            try:
                if abs(float(prev[f]) - float(ev[f])) <= (TOL if f != "volume" else 0.5):
                    out["field_equals_evening"][f] += 1
            except (KeyError, TypeError, ValueError):
                pass
    return out


def candle_semantics(bars: Mapping[str, Mapping], ref_checks: Iterable[Mapping], full_quotes: Mapping,
                     expected_next: str | None = None) -> dict:
    """The reference receipt's spot checks hold candle minus evening per field: is the candle close official?

    Only quotes dated ``expected_next`` count: an unrolled quote's prev_close names an older session."""
    full = _by_token(full_quotes)
    out = {"checked": 0, "candle_equals_official": 0, "evening_equals_official": 0}
    for chk in ref_checks:
        key = f"NSE_EQ|{chk.get('isin')}"
        q = full.get(key) or {}
        official = q.get("prev_close_price")
        if "close_diff" not in chk or key not in bars or official is None:
            continue
        if expected_next is not None and _quote_session(q) != expected_next:
            continue
        out["checked"] += 1
        evening = float(bars[key]["close"])
        if abs(evening + float(chk["close_diff"]) - float(official)) <= TOL:
            out["candle_equals_official"] += 1
        if abs(evening - float(official)) <= TOL:
            out["evening_equals_official"] += 1
    return out


def prev_ohlc_vs_candle(bars: Mapping[str, Mapping], ref_checks: Iterable[Mapping], ohlc_data: Mapping,
                        session: str) -> dict:
    """Spot names only (candle = evening + the receipt's diff): which prev_ohlc fields equal the candle's."""
    ohlc = _by_token(ohlc_data)
    out = {"checked": 0, "field_equals_candle": {f: 0 for f in FIELDS[:4]}}
    for chk in ref_checks:
        key = f"NSE_EQ|{chk.get('isin')}"
        prev = (ohlc.get(key) or {}).get("prev_ohlc") or {}
        if key not in bars or _quote_session({"ohlc": prev}) != session or "close_diff" not in chk:
            continue
        out["checked"] += 1
        for f in FIELDS[:4]:
            try:
                if abs(float(prev[f]) - (float(bars[key][f]) + float(chk[f"{f}_diff"]))) <= TOL:
                    out["field_equals_candle"][f] += 1
            except (KeyError, TypeError, ValueError):
                pass
    return out


def reference_check(quotes: Mapping, source_receipt: Mapping, ref_key: str, expected_next: str) -> dict:
    """The index's previous close (next session) against the stored evening index close: same session?"""
    q = _by_token(quotes).get(ref_key) or {}
    bar = ((source_receipt.get("quotes") or {}).get("reference_bar") or {})
    try:
        diff = round(float(q["prev_close_price"]) - float(bar["close"]), 4)
    except (KeyError, TypeError, ValueError):
        diff = None
    return {"prev_close_minus_evening": diff, "quote_session": _quote_session(q),
            "dated_next": _quote_session(q) == expected_next}


def stored_bars(collector_root: str | Path, session: str) -> dict[str, dict]:
    from research.prospective.upstox_collector import UpstoxStore
    store = UpstoxStore(Path(collector_root))
    return {f"NSE_EQ|{r.isin}": {f: float(getattr(r, f)) for f in FIELDS}
            for r in store.bars(date.fromisoformat(session)).itertuples(index=False)}


def stored_closes(collector_root: str | Path, session: str) -> dict[str, float]:
    """Evening closes the collector committed for ``session`` (instrument key -> close)."""
    from research.prospective.upstox_collector import UpstoxStore
    store = UpstoxStore(Path(collector_root))
    bars = store.bars(date.fromisoformat(session))
    return {f"NSE_EQ|{r.isin}": float(r.close) for r in bars.itertuples(index=False)}


def fetch_full_quotes(client: U.UpstoxClient, keys: list[str], store_dir: Path) -> tuple[dict, list[dict]]:
    """Full quotes in batches of 500; each raw response stored by digest (private, outside the repository)."""
    from research.sources.upstox_history import Store, inside_checkout
    store_dir = Path(store_dir).expanduser().resolve()      # the path checked is the path written (F07)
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
    ap.add_argument("--max-requests", type=int, default=7)
    ap.add_argument("--verify-ex-dates", type=int, default=20,
                    help="fetch Upstox corporate actions for up to N names that differ (bounded)")
    ap.add_argument("--ohlc-sample", type=int, default=0,
                    help="one OHLC request for up to N (<= 500) keys, differing names first: is prev_ohlc official?")
    a = ap.parse_args(list(argv) if argv is not None else None)
    from research.prospective import collector as c
    nxt = c.next_calendar_session(date.fromisoformat(a.session))
    if nxt is None:
        print(json.dumps({"error": "NEXT_SESSION_UNVERIFIED"}))
        return 2
    stored = stored_closes(a.collector_root, a.session)
    keys = sorted(stored)
    need = (len(keys) + BATCH - 1) // BATCH
    if need > a.max_requests:
        print(json.dumps({"error": "OVER_BUDGET", "requests_needed": need, "max_requests": a.max_requests}))
        return 2
    client = U.UpstoxClient()
    ref_key = "NSE_INDEX|Nifty 50"          # rides in the first batch: no extra request (2,642 keys: 6 batches)
    quotes, provs = fetch_full_quotes(client, [ref_key] + keys, Path(a.store))
    first = compare(stored, quotes, expected_next=str(nxt))
    adj, used = verified_adjustments(client, first["different_keys"], stored, str(nxt), a.verify_ex_dates)
    result = compare(stored, quotes, adj, expected_next=str(nxt))
    bars = stored_bars(a.collector_root, a.session)
    from research.prospective.upstox_collector import UpstoxStore
    ref = UpstoxStore(Path(a.collector_root)).ref_receipt(date.fromisoformat(a.session)) or {}
    result["candle_vs_official"] = candle_semantics(bars, ref.get("checks") or [], quotes, expected_next=str(nxt))
    result["reference"] = reference_check(quotes, UpstoxStore(Path(a.collector_root)).source_receipt(
        date.fromisoformat(a.session)) or {}, ref_key, str(nxt))
    extra = 0
    if a.ohlc_sample > 0:
        from research.sources.upstox_history import Store
        diff = set(result["different_keys"])
        spot = [f"NSE_EQ|{x['isin']}" for x in ref.get("checks") or [] if x.get("isin")]
        order = [k for k in spot if k in stored] + [k for k in keys if k in diff] + keys    # spot names: candle known
        sample = list(dict.fromkeys(order))[:min(a.ohlc_sample, BATCH)]
        resp = client.quotes(sample, kind="ohlc", interval="1d")
        extra = 1
        sha = Store(Path(a.store).expanduser().resolve()).put_raw({"provenance": resp.provenance, "data": resp.data})
        result["prev_ohlc_vs_official"] = {**ohlc_semantics(bars, quotes, resp.data or {}, a.session),
                                           "raw_sha256": sha, "sampled_different": len(diff & set(sample)),
                                           "vs_candle": prev_ohlc_vs_candle(bars, ref.get("checks") or [],
                                                                            resp.data or {}, a.session)}
    result.update(session=a.session, next_session=str(nxt), requests=len(provs) + used + extra,
                  ex_date_checks=used, fetched_at=[p.get("fetched_at") for p in provs])
    store = Path(a.store).expanduser().resolve()
    store.mkdir(parents=True, exist_ok=True)
    (store / f"close_check_{a.session}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ("different_sample", "different_keys")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
