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

GENERATOR = "scripts/acceptance_fixture_history.py v1"
DEFAULT_SEED = "quantterm-acceptance-fixture-v1"
HEADER = ("SYMBOL,SERIES,DATE1,PREV_CLOSE,OPEN_PRICE,HIGH_PRICE,LOW_PRICE,LAST_PRICE,CLOSE_PRICE,"
          "AVG_PRICE,TTL_TRD_QNTY,TURNOVER_LACS,NO_OF_TRADES,DELIV_QTY,DELIV_PER")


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


def symbol_paths(symbols: list[str], days: list[date], seed: str) -> dict[str, list[tuple]]:
    """symbol -> [(open, high, low, close, volume, deliv_per)] per session, deterministic."""
    paths: dict[str, list[tuple]] = {}
    for sym in symbols:
        r = _rng(seed, sym)
        price = round(r.uniform(40.0, 4000.0), 2)
        drift = r.uniform(-0.0004, 0.0012)
        vol = r.uniform(0.010, 0.035)
        base_vol = int(10 ** r.uniform(4.5, 6.8))
        rows = []
        for _ in days:
            ret = r.gauss(drift, vol)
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
                     f"{avg:.2f},{v},{turnover:.2f},{trades},{dq},{dp:.2f}")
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
    if existing and not marker.exists():
        raise SystemExit(f"REFUSED: {bhav} already holds {len(existing)} archives without a fixture marker; "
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
    digest = hashlib.sha256()
    for i, d in enumerate(days):
        body = render_day(d, symbols, paths, i)
        digest.update(body.encode())
        target = bhav / f"{d.strftime('%d%m%Y')}.csv"
        tmp = target.with_suffix(".csv.tmp")
        tmp.write_text(body, encoding="utf-8")
        os.replace(tmp, target)
    return {"bhav_dir": str(bhav), "sessions": len(days), "symbols": len(symbols),
            "first": days[0].isoformat(), "last": days[-1].isoformat(), "sha256": digest.hexdigest()}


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
