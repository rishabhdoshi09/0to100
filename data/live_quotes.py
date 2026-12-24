"""
Unified live-quote source — ONE reliable path for "today's price".

Policy:
  1. When Kite credentials are available, Kite is authoritative for quote fields.
     Missing/failed Kite data stays unavailable; NSE/Google never overwrite or
     silently substitute the same market field.
  2. Only when Kite is unavailable do the optional Kite CLI session (QT_KITE_CLI=1,
     data/kite_cli.py), then NSE snapshot and Google Finance act as continuity fallbacks.

Returns {symbol: {price, chg_pct, source, ...}}. Kite rows retain the full useful
market payload (OHLC, volume, OI, quantities, depth, timestamps) exposed by Kite.
"""
from __future__ import annotations

import threading
import time

from logger import get_logger

log = get_logger(__name__)

# ── Micro-cache: same quotes, one network trip ────────────────────────────────
# Within one 15-min cycle the position manager, watchlist watcher, autopilot
# (×3 internal passes) and the UI overlay all ask for overlapping symbols —
# previously ~6 full Kite/NSE round-trips. 8 seconds is far fresher than any
# consumer needs (the sniper has its own tick stream and does NOT use this
# path), so correctness is untouched while redundant calls collapse to one.
_QUOTE_TTL_S = 8.0
_qcache: dict[str, tuple[float, dict]] = {}      # symbol -> (fetched_ts, quote)
_qcache_lock = threading.Lock()


def _kite_quotes(symbols: list[str]) -> dict[str, dict]:
    try:
        from data.kite_client import KiteClient, kite_credentials_available
        if not kite_credentials_available():
            return {}
        kite = KiteClient()
        out: dict[str, dict] = {}
        # Kite full quote endpoint is bounded; batch conservatively at 500.
        for i in range(0, len(symbols), 500):
            chunk = symbols[i:i + 500]
            raw = kite.batch_quotes(chunk)
            for sym, q in raw.items():
                ltp = float(q.get("ltp") or 0)
                prev = float(q.get("close") or 0)
                if ltp <= 0:
                    continue
                chg = float(q.get("change") or ((ltp - prev) / prev * 100 if prev else 0))
                out[sym] = {
                    "price": ltp,
                    "chg_pct": round(chg, 2),
                    "source": "kite",
                    "open": float(q.get("open") or 0.0),
                    "high": float(q.get("high") or 0.0),
                    "low": float(q.get("low") or 0.0),
                    "close": prev,
                    "volume": int(q.get("volume") or 0),
                    "average_price": float(q.get("average_price") or 0.0),
                    "last_quantity": int(q.get("last_quantity") or 0),
                    "buy_quantity": int(q.get("buy_quantity") or 0),
                    "sell_quantity": int(q.get("sell_quantity") or 0),
                    "oi": int(q.get("oi") or 0),
                    "oi_day_high": int(q.get("oi_day_high") or 0),
                    "oi_day_low": int(q.get("oi_day_low") or 0),
                    "depth": q.get("depth") or {},
                    "timestamp": q.get("timestamp"),
                    "last_trade_time": q.get("last_trade_time"),
                    "instrument_token": q.get("instrument_token"),
                }
        return out
    except Exception as exc:
        log.debug("kite_quotes_failed", error=str(exc))
        return {}


def _kite_cli_quotes(symbols: list[str]) -> dict[str, dict]:
    """Optional continuity source (QT_KITE_CLI=1): the official Kite CLI's own session.

    Same Kite market data as Kite Connect, read through data/kite_cli.py (read-only
    allowlist, paced at 1 quote request/s, never persisted). Used only when Kite Connect
    is not the active authority, ahead of the NSE/Google scrapes. Any failure (disabled,
    missing binary, expired session, circuit open) returns {} so the chain continues.
    """
    try:
        from data import kite_cli
        if not kite_cli.enabled():
            return {}
        cli = kite_cli.default()
        keyed = {f"NSE:{s.upper()}": s for s in symbols if kite_cli._INSTRUMENT.match(f"NSE:{s.upper()}")}
        keys = list(keyed)
        out: dict[str, dict] = {}
        for i in range(0, len(keys), kite_cli.MAX_QUOTE):
            res = cli.quote(keys[i:i + kite_cli.MAX_QUOTE])
            for key, q in res.data.items():
                sym = keyed.get(key)
                ltp = float(q.get("last_price") or 0)
                if not sym or ltp <= 0:
                    continue
                o = q.get("ohlc") or {}
                prev = float(o.get("close") or 0)
                out[sym] = {
                    "price": ltp,
                    "chg_pct": round((ltp - prev) / prev * 100, 2) if prev else 0.0,
                    "source": "kite_cli",
                    "open": float(o.get("open") or 0.0), "high": float(o.get("high") or 0.0),
                    "low": float(o.get("low") or 0.0), "close": prev,
                    "volume": int(q.get("volume") or 0),
                    "average_price": float(q.get("average_price") or 0.0),
                    "last_quantity": int(q.get("last_quantity") or 0),
                    "buy_quantity": int(q.get("buy_quantity") or 0),
                    "sell_quantity": int(q.get("sell_quantity") or 0),
                    "oi": int(q.get("oi") or 0),
                    "depth": q.get("depth") or {},
                    "liquidity": kite_cli.liquidity_snapshot(q),
                    "timestamp": q.get("timestamp"),
                    "last_trade_time": q.get("last_trade_time"),
                    "instrument_token": q.get("instrument_token"),
                }
        return out
    except Exception as exc:
        log.debug("kite_cli_quotes_failed", error=str(exc)[:200])
        return {}


def _nse_quotes(symbols: list[str]) -> dict[str, dict]:
    try:
        from data.nse_live import live_quotes as _nse_lq
        out = _nse_lq(symbols)
        for v in out.values():
            v["source"] = "nse"
        return out
    except Exception:
        return {}


def _google_quotes(symbols: list[str]) -> dict[str, dict]:
    try:
        from data.google_finance import get_quotes
        out = get_quotes(symbols)
        for v in out.values():
            v["source"] = "google"
        return out
    except Exception:
        return {}


def get_live_quotes(symbols: list[str], ttl: float = _QUOTE_TTL_S) -> dict[str, dict]:
    """
    {symbol: {price, chg_pct, source}} — Kite alone when configured;
    NSE → Google continuity otherwise. Logs source coverage.
    Offline short-circuit: when NSE returns nothing (DNS
    down / no internet), skip a large per-symbol Google pass entirely —
    60 doomed requests add minutes of latency and pure log spam.

    A symbol fetched within `ttl` seconds is served from the micro-cache
    (pass ttl=0 to force a fresh fetch). Only found quotes are cached —
    a missing symbol stays missing and is retried on the next call.
    """
    if not symbols:
        return {}
    quotes: dict[str, dict] = {}
    # Resolve authority before consulting the cache. A desk opened before Kite
    # login may hold fresh public quotes; those must not bypass the new authority,
    # including when the first Kite fetch fails or covers only part of the batch.
    try:
        from data.kite_client import kite_credentials_available
        kite_authoritative = bool(kite_credentials_available())
    except Exception:
        kite_authoritative = False

    # 1. Micro-cache pass
    if ttl > 0:
        now = time.time()
        with _qcache_lock:
            for s in symbols:
                hit = _qcache.get(s)
                if (hit and now - hit[0] < ttl
                        and (not kite_authoritative or hit[1].get("source") == "kite")):
                    quotes[s] = dict(hit[1])
        if quotes:
            try:
                from core.health import count
                count("quote_cache", "hits", len(quotes))
            except Exception:
                pass
        if len(quotes) == len(symbols):
            return quotes

    # 2. Network chain for the rest. If Kite is configured it is authoritative:
    # do not silently replace a missing Kite field with another provider.
    t0 = time.perf_counter()
    fetched: dict[str, dict] = {}
    if kite_authoritative:
        missing = [s for s in symbols if s not in quotes]
        fetched.update(_kite_quotes(missing))
        if fetched:
            log.info(
                "live_quotes_source",
                source="kite",
                filled=len(fetched),
                still_missing=len(symbols) - len(quotes) - len(fetched),
            )
        # Continue to the common cache/telemetry block below; no NSE/Google
        # substitution is allowed while Kite is the active authority.
        provider_chain = ()
    else:
        provider_chain = (("kite_cli", _kite_cli_quotes), ("nse", _nse_quotes), ("google", _google_quotes))
    for name, fn in provider_chain:
        missing = [s for s in symbols if s not in quotes and s not in fetched]
        if not missing:
            break
        if name == "google" and not quotes and not fetched and len(missing) > 5:
            log.info("live_quotes_offline_skip", missing=len(missing))
            break
        if name == "google":
            # per-symbol scrape pass — registered-dead symbols skip karo
            try:
                from data.dead_symbols import is_dead
                missing = [s for s in missing if not is_dead(s)]
            except Exception:
                pass
            if not missing:
                break
        got = fn(missing)
        fetched.update(got)
        if got:
            log.info("live_quotes_source", source=name, filled=len(got),
                     still_missing=len(symbols) - len(quotes) - len(fetched))

    if fetched:
        now = time.time()
        with _qcache_lock:
            for s, q in fetched.items():
                _qcache[s] = (now, dict(q))
            # bounded: drop expired entries once the cache grows big
            if len(_qcache) > 4000:
                cutoff = now - max(_QUOTE_TTL_S, ttl)
                for k in [k for k, (ts, _) in _qcache.items() if ts < cutoff]:
                    del _qcache[k]
        quotes.update(fetched)
    try:
        from core.health import count, record_latency, beat
        count("quote_cache", "misses", len(fetched))
        record_latency("quote_fetch", time.perf_counter() - t0)
        if fetched:
            src = next(iter(fetched.values())).get("source", "?")
            beat("quotes", note=f"{src} · {len(fetched)} syms")
    except Exception:
        pass
    return quotes


_KITE_INDEX_KEYS = {
    "NIFTY":      "NSE:NIFTY 50",
    "BANKNIFTY":  "NSE:NIFTY BANK",
    "FINNIFTY":   "NSE:NIFTY FIN SERVICE",
    "MIDCPNIFTY": "NSE:NIFTY MID SELECT",
    "VIX":        "NSE:INDIA VIX",
    "SENSEX":     "BSE:SENSEX",
}


def get_index_quotes(names: list[str]) -> dict[str, dict]:
    """Index quotes with Kite authoritative whenever broker credentials exist."""
    out: dict[str, dict] = {}
    wanted = [n.upper() for n in names]
    try:
        from data.kite_client import KiteClient, kite_credentials_available
        kite_authoritative = bool(kite_credentials_available())
    except Exception:
        kite_authoritative = False

    if kite_authoritative:
        try:
            kite = KiteClient()
            keys = [_KITE_INDEX_KEYS[n] for n in wanted if n in _KITE_INDEX_KEYS]
            raw = kite.get_quote(keys)
            for name in wanted:
                key = _KITE_INDEX_KEYS.get(name)
                d = raw.get(key) if key else None
                if not isinstance(d, dict):
                    continue
                price = float(d.get("last_price") or 0)
                prev = float((d.get("ohlc") or {}).get("close") or 0)
                if price <= 0:
                    continue
                chg = (price - prev) / prev * 100 if prev else 0.0
                out[name] = {
                    "price": price,
                    "chg_pct": round(chg, 2),
                    "source": "kite",
                    "open": float((d.get("ohlc") or {}).get("open") or 0.0),
                    "high": float((d.get("ohlc") or {}).get("high") or 0.0),
                    "low": float((d.get("ohlc") or {}).get("low") or 0.0),
                    "close": prev,
                    "timestamp": d.get("timestamp"),
                    "instrument_token": d.get("instrument_token"),
                }
        except Exception as exc:
            log.debug("kite_index_quotes_failed", error=str(exc))
        return out

    # Broker unavailable: public quote source is continuity-only.
    for name in wanted:
        try:
            from data.google_finance import get_quote
            q = get_quote(name)
            if q and q.get("price"):
                out[name] = {**q, "source": "google"}
        except Exception:
            pass
    return out

def source_health(sample: str = "RELIANCE") -> tuple[bool, str]:
    """(ok, 'kite ₹1,390') — which source answers for a probe symbol."""
    q = get_live_quotes([sample]).get(sample)
    if q:
        return True, f"{q['source']} ₹{q['price']:,.0f}"
    return False, "kite/NSE/Google sabhi fail"
