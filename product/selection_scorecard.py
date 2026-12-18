"""Did the daily top five beat the eligible universe? A frozen, forward-only scorecard.

One record per data session (the session whose official prices the scan used), written once and never revised.
Every basket is measured the same way: equal weight, official close of the decision session to the official close
``h`` sessions later, minus the same round-trip cost. Baskets:

- TOP5       the desk's daily top five (validated first, otherwise the exploration ranking);
- MOMENTUM5  the five setups with the highest 5-session momentum (plain momentum benchmark);
- RANDOM5    five setups drawn with a seed derived from the session (random-selection benchmark);
- SETUPS     every setup the scan found that day;
- MARKET     every stock passing the scanner's price and liquidity policy on the decision session.

Fewer than MIN_SESSIONS settled sessions is reported as INSUFFICIENT EVIDENCE, never as a verdict.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

SCHEMA = "selection-scorecard/1"
HOLDINGS = (1, 5, 20)
COST_PCT = 0.456
MIN_SESSIONS = 20
MIN_PRICE = 20.0
MIN_TURNOVER = 1e7
BASKETS = ("TOP5", "MOMENTUM5", "RANDOM5", "SETUPS", "MARKET")


def db_path() -> Path:
    from core.runtime_paths import logs_dir
    return logs_dir() / "product" / "selection_scorecard.db"


def _connect(path: Path | None) -> sqlite3.Connection:
    target = Path(path) if path else db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(target, timeout=5)
    con.executescript(
        "CREATE TABLE IF NOT EXISTS sessions(session TEXT PRIMARY KEY, frozen_at TEXT, scanned_at TEXT, top5 TEXT);"
        "CREATE TABLE IF NOT EXISTS picks(session TEXT, basket TEXT, symbol TEXT, rank INTEGER,"
        " PRIMARY KEY(session, basket, symbol));"
        "CREATE TABLE IF NOT EXISTS results(session TEXT, holding INTEGER, basket TEXT, n INTEGER, missing INTEGER,"
        " mean_pct REAL, exit_session TEXT, settled_at TEXT, PRIMARY KEY(session, holding, basket));")
    return con


def _f(x) -> float | None:
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def freeze(session: str, top_five: Sequence[Mapping[str, Any]], setups: Iterable[Mapping[str, Any]], *,
           scanned_at: str = "", path: Path | None = None) -> dict[str, Any]:
    """Record the session's baskets. The first record of a session wins; later scans never rewrite it."""
    session = str(session or "")[:10]
    if len(session) != 10:
        return {"frozen": False, "reason": "NO_SESSION"}
    rows = sorted({str(r.get("symbol") or "").upper(): r for r in setups if r.get("symbol")}.items())
    if not rows:
        return {"frozen": False, "reason": "NO_SETUPS"}
    symbols = [s for s, _ in rows]
    momentum = sorted(rows, key=lambda kv: (-(_f(kv[1].get("momentum_5d")) or 0.0), kv[0]))[:5]
    seed = int.from_bytes(hashlib.sha256(f"selection-scorecard:{session}".encode()).digest()[:8], "big")
    drawn = random.Random(seed).sample(symbols, min(5, len(symbols)))
    top = [{"symbol": str(c.get("symbol") or "").upper(), "rank": i + 1, "lane": c.get("lane"),
            "decision_state": c.get("decision_state")} for i, c in enumerate(top_five) if c.get("symbol")]
    con = _connect(path)
    try:
        with con:
            cur = con.execute("INSERT OR IGNORE INTO sessions VALUES(?,?,?,?)",
                              (session, datetime.now(timezone.utc).isoformat(), str(scanned_at or ""), json.dumps(top)))
            if cur.rowcount == 0:
                return {"frozen": False, "reason": "ALREADY_FROZEN", "session": session}
            picks = [(session, "TOP5", t["symbol"], t["rank"]) for t in top]
            picks += [(session, "MOMENTUM5", s, i + 1) for i, (s, _) in enumerate(momentum)]
            picks += [(session, "RANDOM5", s, i + 1) for i, s in enumerate(drawn)]
            picks += [(session, "SETUPS", s, 0) for s in symbols]
            con.executemany("INSERT OR IGNORE INTO picks VALUES(?,?,?,?)", picks)
    finally:
        con.close()
    return {"frozen": True, "session": session, "top5": len(top), "setups": len(symbols)}


def _closes(frame) -> dict[str, float]:
    if frame is None or not len(frame):
        return {}
    return {str(idx)[:10]: float(v) for idx, v in frame["close"].items() if v == v and float(v) > 0}


def _policy_ok(frame, session: str) -> bool:
    try:
        past = frame[[str(i)[:10] <= session for i in frame.index]]
        if len(past) < 20 or str(past.index[-1])[:10] != session:
            return False
        price = float(past["close"].iloc[-1])
        return price >= MIN_PRICE and float(past["volume"].tail(20).mean()) * price >= MIN_TURNOVER
    except Exception:
        return False


def settle(*, history: Callable[[str], Any], symbols: Callable[[], Sequence[str]], calendar: Sequence[str],
           path: Path | None = None) -> dict[str, Any]:
    """Settle every matured (session, holding) once. ``calendar`` is the ascending list of official sessions."""
    days = sorted({str(d)[:10] for d in calendar})
    position = {d: i for i, d in enumerate(days)}
    con = _connect(path)
    settled = 0
    try:
        done = {(r[0], r[1]) for r in con.execute("SELECT DISTINCT session, holding FROM results")}
        pending = [(s, h) for (s,) in con.execute("SELECT session FROM sessions ORDER BY session") for h in HOLDINGS
                   if (s, h) not in done and s in position and position[s] + h < len(days)]
        if not pending:
            return {"settled": 0, "pending_sessions": con.execute("SELECT count(*) FROM sessions").fetchone()[0] - len(
                {s for s, _ in done})}
        cache: dict[str, dict[str, float]] = {}
        frames: dict[str, Any] = {}

        def closes(sym: str) -> dict[str, float]:
            if sym not in cache:
                frames[sym] = history(sym)
                cache[sym] = _closes(frames[sym])
            return cache[sym]

        market_cache: dict[str, list[str]] = {}
        for session, holding in pending:
            exit_day = days[position[session] + holding]
            if session not in market_cache:
                names = []
                for sym in symbols():
                    closes(sym)
                    if frames.get(sym) is not None and _policy_ok(frames[sym], session):
                        names.append(sym)
                market_cache[session] = names
            baskets = {b: [r[0] for r in con.execute("SELECT symbol FROM picks WHERE session=? AND basket=? ORDER BY rank",
                                                     (session, b))] for b in BASKETS[:4]}
            baskets["MARKET"] = market_cache[session]
            now = datetime.now(timezone.utc).isoformat()
            with con:
                for basket, names in baskets.items():
                    rets = []
                    for sym in names:
                        c = closes(sym)
                        if session in c and exit_day in c:
                            rets.append((c[exit_day] / c[session] - 1.0) * 100.0)
                    mean = sum(rets) / len(rets) if rets else None
                    con.execute("INSERT OR IGNORE INTO results VALUES(?,?,?,?,?,?,?,?)",
                                (session, holding, basket, len(rets), len(names) - len(rets), mean, exit_day, now))
            settled += 1
    finally:
        con.close()
    return {"settled": settled}


def _verdict(excess: Sequence[float]) -> dict[str, Any]:
    n = len(excess)
    if n < MIN_SESSIONS:
        return {"verdict": "INSUFFICIENT EVIDENCE", "sessions": n, "needed": MIN_SESSIONS,
                "text": f"{n} of {MIN_SESSIONS} settled sessions needed before any verdict."}
    mean = sum(excess) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in excess) / (n - 1)) if n > 1 else 0.0
    t = mean / (sd / math.sqrt(n)) if sd > 0 else 0.0
    verdict = "BETTER THAN UNIVERSE" if t >= 2.0 else "WORSE THAN UNIVERSE" if t <= -2.0 else "NOT DISTINGUISHABLE"
    return {"verdict": verdict, "sessions": n, "mean_excess_pct": round(mean, 3), "t_stat": round(t, 2),
            "text": f"Top five minus universe: {mean:+.2f}% per session over {n} sessions (t {t:+.1f}). "
                    "Overlapping holding windows make this t-statistic optimistic."}


def summary(path: Path | None = None, *, recent: int = 10) -> dict[str, Any]:
    target = Path(path) if path else db_path()
    base = {"schema": SCHEMA, "cost_pct": COST_PCT, "min_sessions": MIN_SESSIONS,
            "definition": "Equal weight, official close of the decision session to the close h sessions later, "
                          "after the same round-trip cost for every basket. Frozen once per session; forward only."}
    if not target.exists():
        return {**base, "available": False, "frozen_sessions": 0, "holdings": [],
                "text": "No session frozen yet: the scorecard starts with the first completed scan."}
    con = _connect(target)
    try:
        frozen = con.execute("SELECT count(*) FROM sessions").fetchone()[0]
        last = con.execute("SELECT session, top5 FROM sessions ORDER BY session DESC LIMIT 1").fetchone()
        rows = con.execute("SELECT session, holding, basket, n, mean_pct FROM results ORDER BY session").fetchall()
    finally:
        con.close()
    table: dict[int, dict[str, dict[str, float]]] = {}
    for session, holding, basket, n, mean in rows:
        if mean is not None and n:
            table.setdefault(int(holding), {}).setdefault(session, {})[basket] = float(mean)
    holdings = []
    for h in HOLDINGS:
        sessions = {s: b for s, b in table.get(h, {}).items() if "TOP5" in b and "MARKET" in b}
        means = {b: round(sum(v[b] for v in sessions.values() if b in v) / max(1, sum(1 for v in sessions.values() if b in v))
                          - COST_PCT, 3) for b in BASKETS if any(b in v for v in sessions.values())}
        excess = [v["TOP5"] - v["MARKET"] for _, v in sorted(sessions.items())]
        holdings.append({"holding_sessions": h, "settled_sessions": len(sessions), "mean_net_pct": means,
                         "beat_universe_share": round(sum(1 for x in excess if x > 0) / len(excess), 3) if excess else None,
                         **_verdict(excess),
                         "recent": [{"session": s, **{b: round(x, 3) for b, x in v.items()}}
                                    for s, v in sorted(sessions.items())[-recent:]]})
    return {**base, "available": True, "frozen_sessions": frozen, "last_session": last[0] if last else None,
            "last_top5": json.loads(last[1]) if last else [], "holdings": holdings}


def settle_from_store(path: Path | None = None) -> dict[str, Any]:
    """Settle from the official price store (after the close). Never raises."""
    try:
        from data import bhavcopy_store as store
        names = list(store.store_symbols())
        longest: list[str] = []
        for sym in names[:40]:
            frame = store.get_ohlcv(sym, tradable_only=False)
            if frame is not None and len(frame) > len(longest):
                longest = [str(i)[:10] for i in frame.index]
        if not longest:
            return {"settled": 0, "reason": "NO_OFFICIAL_HISTORY"}
        return settle(history=lambda s: store.get_ohlcv(s, tradable_only=False), symbols=lambda: names,
                      calendar=longest, path=path)
    except Exception as exc:
        return {"settled": 0, "error": f"{type(exc).__name__}: {exc}"[:200]}
