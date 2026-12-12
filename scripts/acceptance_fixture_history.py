"""Write deterministic synthetic ACCEPTANCE FIXTURE history into a CI runtime.

This exists so Product Acceptance can prove the product's mechanics on a clean
GitHub runner while real-data acceptance stays BLOCKED on D2 (no permitted EOD
source). It is NOT market data and must never be mistaken for it:

* it refuses to run unless ``GITHUB_ACTIONS=true`` and ``QT_ACCEPTANCE_FIXTURE=1``
  (``QT_FIXTURE_LOCAL_TEST=1`` lets unit tests write into a temp runtime, which the
  history layer still refuses unless the CI lane is authorised);
* it refuses a runtime that already holds official archives (no mixing);
* it writes ``FIXTURE_PROVENANCE.json`` next to the archives; the history layer
  then reports ``provenance=FIXTURE`` and is unusable outside the CI lane
  (``data/fixture_provenance.py``);
* prices are a seeded random walk per symbol (seed = SHA-256 of seed+symbol),
  so the same seed and calendar always give byte-identical files.

Archives use the NSE ``sec_bhavdata_full`` column layout so the product's own
parser, validator and store build run unchanged on them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GENERATOR = "scripts/acceptance_fixture_history.py v3 (stocks + indices, in-band label)"
DEFAULT_SEED = "quantterm-acceptance-fixture-v1"
HEADER = ("SYMBOL,SERIES,DATE1,PREV_CLOSE,OPEN_PRICE,HIGH_PRICE,LOW_PRICE,LAST_PRICE,CLOSE_PRICE,"
          "AVG_PRICE,TTL_TRD_QNTY,TURNOVER_LACS,NO_OF_TRADES,DELIV_QTY,DELIV_PER,QT_PROVENANCE")


def _rng(seed: str, symbol: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}|{symbol}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def sessions_ending(last: date, n: int, holidays: set[str]) -> list[date]:
    out: list[date] = []
    d = last
    while len(out) < n:
        if d.weekday() < 5 and d.isoformat() not in holidays:
            out.append(d)
        d -= timedelta(days=1)
    return sorted(out)


def market_returns(n: int, seed: str) -> list[float]:
    """A seeded market path with regimes: steady uptrend, a correction with higher
    volatility, then a recovery, so the regime and breadth code see different tapes."""
    r = _rng(seed, "MARKET")
    out = [0.0]
    for i in range(1, n):
        phase = i / max(1, n - 1)
        if phase < 0.55:
            mu, sd = 0.0007, 0.008
        elif phase < 0.75:
            mu, sd = -0.0015, 0.016
        else:
            mu, sd = 0.0009, 0.010
        out.append(r.gauss(mu, sd))
    return out


def symbol_paths(symbols: list[str], days: list[date], seed: str) -> dict[str, list[tuple]]:
    """symbol -> [(open, high, low, close, volume, deliv_per)] per session, deterministic."""
    market = market_returns(len(days), seed)
    paths: dict[str, list[tuple]] = {}
    for sym in symbols:
        r = _rng(seed, sym)
        price = round(r.uniform(40.0, 4000.0), 2)
        drift = r.uniform(-0.0006, 0.0008)
        beta = r.uniform(0.5, 1.6)
        vol = r.uniform(0.008, 0.028)
        base_vol = int(10 ** r.uniform(4.5, 6.8))
        rows = []
        for i, _ in enumerate(days):
            ret = drift + beta * market[i] + r.gauss(0, vol)
            if r.random() < 0.01:                       # occasional event day
                ret += r.choice((-1, 1)) * r.uniform(0.04, 0.09)
            open_ = max(1.0, price * (1 + r.gauss(0, vol / 3)))
            close = max(1.0, price * math.exp(ret))
            hi = max(open_, close) * (1 + abs(r.gauss(0, vol / 2)))
            lo = min(open_, close) * (1 - abs(r.gauss(0, vol / 2)))
            volume = max(100, int(base_vol * math.exp(r.gauss(0, 0.45)) * (1 + 4 * abs(ret))))
            deliv = round(min(95.0, max(5.0, r.gauss(45, 15))), 2)
            rows.append((round(open_, 2), round(hi, 2), round(max(0.05, lo), 2), round(close, 2), volume, deliv))
            price = close
        paths[sym] = rows
    return paths


def render_day(d: date, symbols: list[str], paths: dict, idx: int) -> str:
    stamp = d.strftime("%d-%b-%Y")
    lines = [HEADER]
    for sym in symbols:
        o, h, l, c, v, dp = paths[sym][idx]
        prev = paths[sym][idx - 1][3] if idx else o
        avg = round((h + l + c) / 3, 2)
        turnover = round(avg * v / 1e5, 2)
        trades = max(1, v // 150)
        dq = int(v * dp / 100)
        lines.append(f"{sym},EQ,{stamp},{prev:.2f},{o:.2f},{h:.2f},{l:.2f},{c:.2f},{c:.2f},"
                     f"{avg:.2f},{v},{turnover:.2f},{trades},{dq},{dp:.2f},ACCEPTANCE_FIXTURE")
    return "\n".join(lines) + "\n"


INDEX_HEADER = ("Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,Closing Index Value,"
                "Points Change,Change(%),Volume,Turnover (Rs. Cr.),P/E,P/B,Div Yield,QT_PROVENANCE")
#: index -> (beta to the fixture market, idiosyncratic daily vol, starting level)
INDEX_SPECS = {
    "Nifty 50": (1.0, 0.0, 24000.0),
    "Nifty Bank": (1.15, 0.004, 52000.0),
    "Nifty IT": (0.8, 0.007, 38000.0),
    "Nifty Pharma": (0.6, 0.006, 21000.0),
    "Nifty FMCG": (0.5, 0.005, 56000.0),
    "Nifty Auto": (1.1, 0.006, 23000.0),
    "Nifty Metal": (1.4, 0.009, 9000.0),
    "Nifty Energy": (1.0, 0.007, 35000.0),
    "Nifty Realty": (1.6, 0.011, 1000.0),
    "Nifty Smallcap 100": (1.3, 0.005, 17000.0),
}


def index_paths(symbols: list[str], paths: dict, days: list[date], seed: str) -> dict[str, list[tuple]]:
    """Index name -> [(open, high, low, close)] per session, derived from the fixture stocks.

    Every index loads on the same seeded market factor as the fixture stocks, so
    breadth and the index regime agree. India VIX tracks the
    annualised 20-session realised volatility of that market, plus noise.
    """
    n = len(days)
    market = market_returns(n, seed)          # the same factor the stocks load on
    out: dict[str, list[tuple]] = {}
    for name, (beta, idio, level) in INDEX_SPECS.items():
        r = _rng(seed, "INDEX|" + name)
        rows = []
        for i in range(n):
            ret = beta * market[i] + (r.gauss(0, idio) if i else 0.0)
            close = level * (1 + ret)
            open_ = level * (1 + r.gauss(0, 0.002))
            hi = max(open_, close) * (1 + abs(r.gauss(0, 0.003)))
            lo = min(open_, close) * (1 - abs(r.gauss(0, 0.003)))
            rows.append((round(open_, 2), round(hi, 2), round(lo, 2), round(close, 2)))
            level = close
        out[name] = rows
    r = _rng(seed, "INDEX|India VIX")
    vix_rows, prev = [], 14.0
    for i in range(n):
        window = market[max(1, i - 19):i + 1] or [0.0]
        mean = sum(window) / len(window)
        realised = (sum((x - mean) ** 2 for x in window) / max(1, len(window) - 1)) ** 0.5 * (252 ** 0.5) * 100
        close = min(45.0, max(9.0, 0.8 * realised + 3.0 + r.gauss(0, 0.6)))
        hi, lo = max(prev, close) * 1.03, min(prev, close) * 0.97
        vix_rows.append((round(prev, 2), round(hi, 2), round(lo, 2), round(close, 2)))
        prev = close
    out["India VIX"] = vix_rows
    return out


def render_index_day(d: date, idx_paths: dict, i: int) -> str:
    lines = [INDEX_HEADER]
    for name, rows in idx_paths.items():
        o, h, l, c = rows[i]
        prev = rows[i - 1][3] if i else o
        change = c - prev
        pct = change / prev * 100 if prev else 0.0
        lines.append(f"{name},{d.strftime('%d-%m-%Y')},{o:.2f},{h:.2f},{l:.2f},{c:.2f},{change:.2f},{pct:.2f},"
                     f"0,0.00,-,-,-,ACCEPTANCE_FIXTURE")
    return "\n".join(lines) + "\n"


def bundled_symbols() -> list[str]:
    import csv
    path = ROOT / "data" / "nse_symbols_fallback.csv"
    with path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        col = next(c for c in reader.fieldnames or [] if c.strip().upper() in {"SYMBOL", "TRADINGSYMBOL"})
        return sorted({row[col].strip().upper() for row in reader if row.get(col, "").strip()})


def generate(*, sessions: int, seed: str, last: date | None = None, env=None) -> dict:
    from core.runtime_paths import logs_path
    from data import fixture_provenance
    from research.intelligence.data.nse_calendar import load_holidays, publication_window

    env = os.environ if env is None else env
    if not fixture_provenance.authorized(env) and env.get("QT_FIXTURE_LOCAL_TEST") != "1":
        raise SystemExit("REFUSED: fixture history is written only on a GitHub Actions runner with "
                         "QT_ACCEPTANCE_FIXTURE=1")
    bhav = logs_path("bhav")
    bhav.mkdir(parents=True, exist_ok=True)
    marker = fixture_provenance.marker_path()
    existing = [p for p in bhav.glob("*.csv")]
    if (bhav / "store_cache.pkl").exists() and not marker.exists():
        raise SystemExit(f"REFUSED: {bhav} already holds an official store cache; fixture and official "
                         "history never mix")
    if existing and not marker.exists():
        raise SystemExit(f"REFUSED: {bhav} already holds {len(existing)} archives without a fixture marker; "
                         "fixture and official history never mix")
    idx_dir = logs_path("indices")
    if idx_dir.exists() and list(idx_dir.glob("*.csv")) and not marker.exists():
        raise SystemExit(f"REFUSED: {idx_dir} already holds index archives without a fixture marker; "
                         "fixture and official history never mix")
    holidays = load_holidays()
    end = last or publication_window(None, holidays)["completed_session"]
    days = sessions_ending(end, sessions, holidays)
    symbols = bundled_symbols()
    paths = symbol_paths(symbols, days, seed)
    marker.write_text(json.dumps({
        "provenance": fixture_provenance.FIXTURE,
        "label": fixture_provenance.LABEL,
        "generator": GENERATOR,
        "seed": seed,
        "sessions": len(days),
        "first_session": days[0].isoformat(),
        "last_session": days[-1].isoformat(),
        "symbols": len(symbols),
        "written_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }, indent=2), encoding="utf-8")
    indices = idx_dir
    indices.mkdir(parents=True, exist_ok=True)
    idx = index_paths(symbols, paths, days, seed)
    digest = hashlib.sha256()
    for i, d in enumerate(days):
        for folder, body in ((bhav, render_day(d, symbols, paths, i)), (indices, render_index_day(d, idx, i))):
            digest.update(body.encode())
            target = folder / f"{d.strftime('%d%m%Y')}.csv"
            tmp = target.with_suffix(".csv.tmp")
            tmp.write_text(body, encoding="utf-8")
            os.replace(tmp, target)
    return {"bhav_dir": str(bhav), "index_dir": str(indices), "sessions": len(days), "symbols": len(symbols),
            "indices": len(idx), "first": days[0].isoformat(), "last": days[-1].isoformat(),
            "sha256": digest.hexdigest()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sessions", type=int, default=520)
    ap.add_argument("--seed", default=DEFAULT_SEED)
    ap.add_argument("--last", type=date.fromisoformat, default=None,
                    help="last session (default: the calendar's latest completed session)")
    args = ap.parse_args(argv)
    print(json.dumps({"label": "ACCEPTANCE FIXTURE (synthetic, not market data)",
                      **generate(sessions=args.sessions, seed=args.seed, last=args.last)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
