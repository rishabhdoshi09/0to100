"""Kite CLI capability benchmark (read-only; metrics only, never prices).

Run after the owner's own `kite auth login`:

    QT_KITE_CLI=1 venv/bin/python -m research.kite_cli_benchmark --out <dir>

Measures, through data/kite_cli.py only (so every call is allowlisted, paced and validated):
  * session check (doctor --live), call latency and error rate per command;
  * quote coverage + 5-level depth presence + spread distribution over a symbol sample;
  * historical depth per interval (earliest window that returns candles) and the
    per-request span limit (first rejected span);
  * option chain availability for NIFTY / BANKNIFTY;
  * accuracy: daily candle OHLCV vs the official NSE bhavcopy archives already on disk,
    and LTP agreement with Kite Connect when QuantTerm's Connect session is live.

The JSON written to --out holds counts, latencies, dates and aggregate statistics only.
No market data is retained (Kite terms 4(b)); bhavcopy archives are read, not copied.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from datetime import date, datetime, timedelta
from pathlib import Path

from data import kite_cli as K

BHAV_DIR = Path("/Volumes/QuantTermStorage/QuantTerm/runtime/logs/bhav")
UNIVERSE = Path("/Volumes/QuantTermStorage/QuantTerm/runtime/logs/universe_history.json")
INSTRUMENTS = Path.home() / "Library" / "Caches" / "kite" / "instruments.json"
#: Kite's documented maximum span per historical request (days)
SPAN_DAYS = {"minute": 60, "3minute": 100, "5minute": 100, "10minute": 100, "15minute": 200,
             "30minute": 200, "60minute": 400, "day": 2000}


def _q(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    pick = lambda p: s[min(len(s) - 1, int(p * (len(s) - 1)))]
    return {"n": len(s), "p10": round(pick(0.1), 3), "p50": round(pick(0.5), 3), "p90": round(pick(0.9), 3),
            "mean": round(statistics.fmean(s), 3), "max": round(s[-1], 3)}


def _tokens(symbols: list[str]) -> dict[str, int]:
    """symbol -> NSE EQ instrument token, streamed from the CLI's public instrument master."""
    want, out = set(symbols), {}
    with open(INSTRUMENTS) as fh:
        for line in fh:
            if '"segment": "NSE"' not in line:
                continue
            d = json.loads(line)
            if d["tradingsymbol"] in want and d.get("instrument_type") == "EQ":
                out[d["tradingsymbol"]] = int(d["instrument_token"])
    return out


def _bhav(day: date) -> dict[str, tuple]:
    p = BHAV_DIR / day.strftime("%d%m%Y.csv")
    out = {}
    if not p.exists():
        return out
    with open(p) as fh:
        rdr = csv.reader(fh)
        next(rdr, None)
        for r in rdr:
            r = [x.strip() for x in r]
            if len(r) >= 11 and r[1] in ("EQ", "BE", "BZ", "SM", "ST"):
                try:
                    out[r[0]] = tuple(float(r[i]) for i in (4, 5, 6, 8)) + (float(r[10]),)
                except ValueError:
                    pass
    return out


def timed(log: dict, name: str, fn, *a, **kw):
    t0 = time.perf_counter()
    try:
        r = fn(*a, **kw)
        log.setdefault(name, {"ok": 0, "err": {}, "lat": []})
        log[name]["ok"] += 1
        log[name]["lat"].append(time.perf_counter() - t0)
        return r
    except K.KiteCliError as exc:
        log.setdefault(name, {"ok": 0, "err": {}, "lat": []})
        log[name]["err"][exc.code] = log[name]["err"].get(exc.code, 0) + 1
        log[name].setdefault("last_error", exc.message[:160])
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", type=int, default=500)
    ap.add_argument("--accuracy-symbols", type=int, default=60)
    args = ap.parse_args(argv)
    cli = K.KiteCli()
    calls: dict = {}
    res: dict = {"started": datetime.now().astimezone().isoformat(timespec="seconds"),
                 "adapter": K.ADAPTER_VERSION, "status_before": cli.status(probe=True)}
    doc = timed(calls, "doctor_live", cli.doctor, live=True)
    res["doctor_live"] = doc
    if not doc or not doc.get("ok"):
        res["verdict"] = "NO_SESSION: owner must run `kite auth login` in their own terminal"
        res["calls"] = calls
        _write(args.out, res, calls)
        return 2

    uni = [u["symbol"] for u in json.loads(UNIVERSE.read_text()) if not u.get("delisted")]
    sample = uni[:: max(1, len(uni) // args.sample)][: args.sample]
    keys = [f"NSE:{s}" for s in sample if K._INSTRUMENT.match(f"NSE:{s}")]

    # quotes: coverage, depth, spreads
    lt = timed(calls, "ltp_1000", cli.ltp, [f"NSE:{s}" for s in uni if K._INSTRUMENT.match(f"NSE:{s}")][:1000])
    res["ltp_1000_returned"] = len(lt.data) if lt else 0
    oh = timed(calls, "ohlc_sample", cli.ohlc, keys)
    res["ohlc_returned"] = len(oh.data) if oh else 0
    qt = timed(calls, "quote_sample", cli.quote, keys[: K.MAX_QUOTE])
    spreads, two_sided, depth_levels, cli_ltp = [], 0, [], {}
    if qt:
        for k, q in qt.data.items():
            liq = K.liquidity_snapshot(q)
            cli_ltp[k.split(":", 1)[1]] = q["last_price"]
            depth_levels.append(liq["bid_levels"] + liq["ask_levels"])
            if liq["two_sided"]:
                two_sided += 1
            if liq["spread_bps"] is not None:
                spreads.append(liq["spread_bps"])
    res["quote"] = {"requested": len(keys[: K.MAX_QUOTE]), "returned": len(qt.data) if qt else 0,
                    "two_sided": two_sided, "depth_levels": _q(depth_levels), "spread_bps": _q(spreads),
                    "note": "after-hours books are often one-sided; rerun 09:20-15:20 IST for live spreads"}

    # Kite Connect agreement (only if QuantTerm's own Connect session is live)
    try:
        from data.kite_client import KiteClient, kite_credentials_available
        if kite_credentials_available() and cli_ltp:
            raw = KiteClient().batch_quotes(list(cli_ltp)[:200])
            diffs = [abs(float(v.get("ltp") or 0) - cli_ltp[s]) / cli_ltp[s] * 1e4
                     for s, v in raw.items() if s in cli_ltp and cli_ltp[s] > 0 and v.get("ltp")]
            res["connect_ltp_agreement_bps"] = _q(diffs)
        else:
            res["connect_ltp_agreement_bps"] = "SKIPPED: Kite Connect session not available"
    except Exception as exc:
        res["connect_ltp_agreement_bps"] = f"SKIPPED: {type(exc).__name__}"

    # historical: depth + span limits on a liquid name
    tok = _tokens(["INFY", "RELIANCE"] + sample[: args.accuracy_symbols])
    infy = tok.get("INFY")
    today = date.today()
    depth = {}
    if infy:
        for interval, lookbacks in (("day", (365, 1825, 3650, 5475, 7300, 9125)),
                                    ("minute", (7, 30, 90, 180, 365, 730, 1825, 3650)),
                                    ("5minute", (30, 365, 1825, 3650)),
                                    ("60minute", (365, 1825, 3650))):
            got = {}
            for lb in lookbacks:
                d0 = today - timedelta(days=lb)
                win = 10 if interval == "day" else 3
                r = timed(calls, f"hist_{interval}", cli.candles, infy, interval, d0.isoformat(),
                          (d0 + timedelta(days=win)).isoformat())
                got[str(lb)] = (len(r.data) if r else f"ERR")
            depth[interval] = got
        spans = {}
        for interval in ("minute", "day"):
            lim = SPAN_DAYS[interval]
            for span in (lim, lim + 5):
                end = today - timedelta(days=3)
                r = timed(calls, f"span_{interval}", cli.candles, infy, interval,
                          (end - timedelta(days=span)).isoformat(), end.isoformat())
                spans[f"{interval}_{span}d"] = len(r.data) if r else cli.health.last_error
        res["historical_depth_rows_by_lookback_days"] = depth
        res["historical_span_probe"] = spans

    # accuracy vs official bhavcopy (5 recent sessions)
    sessions = []
    d = today
    while len(sessions) < 5 and d > today - timedelta(days=20):
        d -= timedelta(days=1)
        if (BHAV_DIR / d.strftime("%d%m%Y.csv")).exists():
            sessions.append(d)
    bhav = {s: _bhav(s) for s in sessions}
    cmp = {"close_abs_bps": [], "open_abs_bps": [], "high_abs_bps": [], "low_abs_bps": [], "vol_rel": []}
    mism, compared = 0, 0
    if sessions:
        lo, hi = min(sessions), max(sessions)
        for sym in sample[: args.accuracy_symbols]:
            t = tok.get(sym)
            if not t:
                continue
            r = timed(calls, "hist_day_accuracy", cli.candles, t, "day", lo.isoformat(), f"{hi.isoformat()} 23:59:59")
            if not r:
                continue
            for row in r.data:
                day = datetime.strptime(row[0][:10], "%Y-%m-%d").date()
                b = bhav.get(day, {}).get(sym)
                if not b:
                    continue
                compared += 1
                for i, name in enumerate(("open", "high", "low", "close")):
                    cmp[f"{name}_abs_bps"].append(abs(row[1 + i] - b[i]) / b[i] * 1e4 if b[i] else 0)
                if b[4] > 0:
                    cmp["vol_rel"].append(abs(row[5] - b[4]) / b[4])
                if abs(row[4] - b[3]) / b[3] * 1e4 > 5:
                    mism += 1
    res["bhavcopy_accuracy"] = {"sessions": [s.isoformat() for s in sessions], "bars_compared": compared,
                                "close_mismatch_gt_5bps": mism, **{k: _q(v) for k, v in cmp.items()}}

    for und in ("NIFTY", "BANKNIFTY"):
        ch = timed(calls, "option_chain", cli.option_chain, und, "nearest", 10)
        res[f"chain_{und}"] = ({"rows": len(ch.data["rows"]), "expiry": ch.data.get("expiry"),
                                "legs_with_oi": sum(1 for r in ch.data["rows"] for s in ("call", "put")
                                                    if r.get(s) and r[s].get("oi") is not None),
                                "legs_two_sided": sum(1 for r in ch.data["rows"] for s in ("call", "put")
                                                      if r.get(s) and r[s].get("bid") and r[s].get("ask"))}
                               if ch else "ERR")
    res["status_after"] = cli.status()
    res["finished"] = datetime.now().astimezone().isoformat(timespec="seconds")
    _write(args.out, res, calls)
    return 0


def _write(out_dir: str, res: dict, calls: dict) -> None:
    res["calls"] = {k: {"ok": v["ok"], "errors": v["err"], "latency_s": _q(v["lat"]),
                        **({"last_error": v["last_error"]} if "last_error" in v else {})} for k, v in calls.items()}
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    f = p / f"kite_cli_benchmark_{datetime.now():%Y%m%d_%H%M%S}.json"
    f.write_text(json.dumps(res, indent=1, default=str))
    print(f)


if __name__ == "__main__":
    raise SystemExit(main())
