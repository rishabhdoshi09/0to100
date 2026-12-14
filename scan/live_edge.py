"""
Live edge — learn from our OWN forward-tested outcomes, not just the backtest.

`signal_outcome_tracker` has logged hundreds of real BUY signals and, five
days later, whether each worked and by how much. Each row's `archetype`
field carries the pipe-joined signal names that fired ("BREAKOUT_52W|
POCKET_PIVOT"), so we can attribute the realised R to every signal that
took part and measure, from live results, which signals actually earn and
which leak.

This is the SAME evidence-over-vibes philosophy as the walk-forward
backtest calibration — just fed by real forward outcomes. It is used
CONSERVATIVELY: a signal is only ever demoted (never inflated) by live
data, and only once it has a real sample (≥ min_n). No data → no change,
so nothing here can hurt a fresh install.

R per signal = outcome_pct / risk_pct, where risk_pct is the signal's own
entry→stop distance (identical to the verdict dashboard).
"""
from __future__ import annotations

from functools import lru_cache

from logger import get_logger

log = get_logger(__name__)

_R_CLIP = (-1.5, 4.0)          # cap gap outliers, same as the verdict dashboard
_MIN_N = 30                    # <30 outcomes = no claim (evidence over vibes)


#: Closed-row memo (8 Dec perf): one scan called _closed_rows ~433 times through per-card
#: profile_edge / setup_regime_stats, each opening the outcomes DB on the USB disk, reading every
#: closed row and closing (a last close can checkpoint behind F_FULLFSYNC). The rows are reused only
#: while the database AND its WAL keep the same (mtime_ns, size, inode) and for at most
#: _ROWS_TTL_S seconds, so any committed write (which changes the WAL or, after a checkpoint, the
#: database file) forces a fresh read. QT_LIVE_EDGE_CACHE=0 disables it.
_ROWS_TTL_S = 300.0
_ROWS_MEMO: dict = {"key": None, "at": 0.0, "rows": None}


def _rows_version():
    import os
    try:
        from core import signal_outcome_tracker as T
        path = str(T._DB_PATH)
        parts = []
        for suffix in ("", "-wal"):
            try:
                st = os.stat(path + suffix)
                parts.append((st.st_mtime_ns, st.st_size, st.st_ino))
            except FileNotFoundError:
                parts.append(None)
        return (path, id(T._get_conn), tuple(parts))
    except Exception:
        return None


def _closed_rows() -> list[dict]:
    import os
    import time
    use_memo = os.environ.get("QT_LIVE_EDGE_CACHE", "1") != "0"
    key = _rows_version() if use_memo else None
    if key is not None and _ROWS_MEMO["key"] == key and time.monotonic() - _ROWS_MEMO["at"] < _ROWS_TTL_S:
        return [dict(r) for r in _ROWS_MEMO["rows"]]
    rows = _read_closed_rows()
    if key is not None and rows is not None:
        _ROWS_MEMO.update(key=key, at=time.monotonic(), rows=[dict(r) for r in rows])
    return rows if rows is not None else []


def _read_closed_rows() -> list[dict] | None:
    try:
        from core.signal_outcome_tracker import _get_conn
        conn = _get_conn()
        rows = conn.execute(
            """SELECT symbol, logged_at, archetype, regime, entry_price, stop_price,
                      quality_score, outcome_pct, worked
               FROM signal_log
               WHERE worked IS NOT NULL AND outcome_pct IS NOT NULL
                 AND entry_price > 0 AND stop_price > 0"""
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception as exc:
        log.debug("live_edge_read_failed", error=str(exc))
        return None                          # a failed read is never memoized


def _row_r(row: dict) -> float | None:
    entry, stop = float(row["entry_price"]), float(row["stop_price"])
    if entry <= stop:
        return None
    try:
        from core import costs as _C
        params = (_C._ENABLED, _C._BASE_PCT.get("CNC"), _C._SLIPPAGE_PCT)
    except Exception:
        params = None
    return _r_from(entry, stop, float(row["outcome_pct"]), params)


@lru_cache(maxsize=1 << 16)
def _r_from(entry: float, stop: float, outcome_pct: float, cost_params) -> float:
    """Net R of one closed row; cached on its inputs AND the cost model's current parameters
    (8 Dec perf: a scan called this ~1.49 million times on ~3,350 distinct rows)."""
    risk_frac = (entry - stop) / entry
    r = (outcome_pct / 100) / risk_frac
    # NET of round-trip trading costs — the edge that survives brokerage/STT/
    # slippage, which is what live_edge / EV / drift / beliefs should learn from.
    try:
        from core.costs import cost_in_r
        r -= cost_in_r(risk_frac, "CNC")
    except Exception:
        pass
    return max(_R_CLIP[0], min(_R_CLIP[1], r))


def _bucket(expectancy_r: float) -> float:
    """Expectancy → score multiplier. Identical banding to the backtest
    calibration so the two evidence sources speak the same language."""
    if expectancy_r >= 0.30:
        return 1.25
    if expectancy_r >= 0.10:
        return 1.0
    if expectancy_r >= -0.10:
        return 0.75
    return 0.45                 # proven loser — heavily discounted


_PROFILE_MEMO: dict = {"key": None, "at": 0.0, "value": None}


def profile_edge() -> dict:
    """Memoized view of :func:`_profile_edge` (same data-version key and TTL as the closed-row memo)."""
    import copy
    import os
    import time
    key = _rows_version() if os.environ.get("QT_LIVE_EDGE_CACHE", "1") != "0" else None
    if key is not None and _PROFILE_MEMO["key"] == key and time.monotonic() - _PROFILE_MEMO["at"] < _ROWS_TTL_S:
        return copy.deepcopy(_PROFILE_MEMO["value"])
    value = _profile_edge()
    if key is not None:
        _PROFILE_MEMO.update(key=key, at=time.monotonic(), value=copy.deepcopy(value))
    return value


def _profile_edge() -> dict:
    """Per-signal (and per-quality-bucket) live expectancy from real tracked
    outcomes. Shape:
      {"signals": {sig: {n, wins, win_rate, expectancy_r}},
       "quality": {"score<50": {...}, "50-70": {...}, "70+": {...}},
       "overall": {n, win_rate, expectancy_r}}
    Empty dicts when there is no closed-outcome data yet.
    """
    rows = _closed_rows()
    per_sig: dict[str, list[tuple[float, int]]] = {}
    per_combo: dict[str, list[tuple[float, int]]] = {}
    per_regime: dict[str, list[tuple[float, int]]] = {}
    quality: dict[str, list[tuple[float, int]]] = {
        "score<50": [], "50-70": [], "70+": []}
    all_r: list[tuple[float, int]] = []
    for row in rows:
        r = _row_r(row)
        if r is None:
            continue
        worked = int(row["worked"])
        all_r.append((r, worked))
        # credit each constituent signal that fired in this trade
        combo = str(row.get("archetype") or "").strip()
        for sig in combo.split("|"):
            sig = sig.strip()
            if sig:
                per_sig.setdefault(sig, []).append((r, worked))
        if combo:                              # the full combination, as fired
            per_combo.setdefault(combo, []).append((r, worked))
        reg = str(row.get("regime") or "").strip()
        if reg:                                # only rows that recorded a tape
            per_regime.setdefault(reg, []).append((r, worked))
        q = float(row.get("quality_score") or 0)
        key = "score<50" if q < 50 else ("50-70" if q < 70 else "70+")
        quality[key].append((r, worked))

    def _agg(pairs: list[tuple[float, int]]) -> dict:
        n = len(pairs)
        if not n:
            return {"n": 0, "wins": 0, "win_rate": 0.0, "expectancy_r": 0.0}
        wins = sum(w for _, w in pairs)
        return {"n": n, "wins": wins, "win_rate": round(wins / n * 100, 1),
                "expectancy_r": round(sum(r for r, _ in pairs) / n, 3)}

    return {
        "signals": {s: _agg(v) for s, v in per_sig.items()},
        "combos": {c: _agg(v) for c, v in per_combo.items()},
        "regimes": {reg: _agg(v) for reg, v in per_regime.items()},
        "quality": {k: _agg(v) for k, v in quality.items()},
        "overall": _agg(all_r),
    }


def setup_regime_stats(setup: str) -> dict[str, dict]:
    """Per-tape stats for ONE signal. Never the global regime blend.

    A setup that paid in HEALTHY tape and leaked in NARROW must not inherit
    the book-wide regime averages. Empty when this signal has no closed rows
    in that tape.
    """
    key = str(setup or "").strip()
    if not key:
        return {}
    buckets: dict[str, list[tuple[float, int]]] = {}
    for row in _closed_rows():
        parts = {p.strip() for p in str(row.get("archetype") or "").split("|") if p.strip()}
        if key not in parts:
            continue
        r = _row_r(row)
        if r is None:
            continue
        reg = str(row.get("regime") or "").strip()
        if not reg:
            continue
        buckets.setdefault(reg, []).append((r, int(row.get("worked") or 0)))
    out: dict[str, dict] = {}
    for name, pairs in buckets.items():
        n = len(pairs)
        if not n:
            continue
        wins = sum(w for _, w in pairs)
        out[name] = {
            "n": n,
            "wins": wins,
            "win_rate": round(wins / n * 100.0, 1),
            "expectancy_r": round(sum(r for r, _ in pairs) / n, 3),
        }
    return out


def symbol_edge(min_n: int = 5) -> dict[str, dict]:
    """🧠 SYMBOL MEMORY — har stock ka apna charitra hota hai. Kuch naam
    breakout respect karte hain; kuch SERIAL FALSE-BREAKERS hain jo har
    baar retail ko phansaate hain. Firms per-instrument models rakhti
    hain; retail kabhi nahi — humare paas data pehle se tha (signal_log).

    {symbol: {n, win_rate, expectancy_r}} — sirf min_n+ outcomes waale
    (per-symbol data dheere banta hai, isliye bar chhota par claims sirf
    demote ke liye)."""
    acc: dict[str, list] = {}
    for row in _closed_rows():
        r = _row_r(row)
        if r is None:
            continue
        sym = str(row.get("symbol") or "").upper()
        if sym:
            acc.setdefault(sym, []).append((r, int(row.get("worked") or 0)))
    out: dict[str, dict] = {}
    for sym, pairs in acc.items():
        n = len(pairs)
        if n < min_n:
            continue
        wins = sum(w for _, w in pairs)
        out[sym] = {"n": n, "win_rate": round(wins / n * 100, 1),
                    "expectancy_r": round(sum(r for r, _ in pairs) / n, 3)}
    return out


def serial_losers(min_n: int = 5, max_expectancy: float = -0.30) -> set[str]:
    """Stocks jinhone humein baar-baar kata — is naam pe measured expectancy
    strongly negative hai. DEMOTE-ONLY consumer ke liye (gate/filter);
    kisi symbol ko kabhi PROMOTE nahi karta."""
    return {sym for sym, d in symbol_edge(min_n).items()
            if d["expectancy_r"] <= max_expectancy}


def regime_calibration(regime: str, min_n: int = _MIN_N) -> dict[str, float]:
    """{signal: multiplier} learned ONLY from outcomes logged in `regime`.

    A signal can be gold in a trending tape and poison in distribution — the
    lifetime average blends the two. This conditions the calibration on the
    CURRENT tape so the scorer can demote a signal that leaks *in this regime*
    even when it looks fine overall. Gated at min_n same-regime outcomes; empty
    (no claim) for an unknown regime or thin data."""
    # UNAVAILABLE = the regime engine withheld a read (e.g. stale index
    # history). Rows logged then span many tapes, so they are not a regime.
    if not regime or str(regime).strip().upper() in ("", "UNKNOWN", "UNAVAILABLE"):
        return {}
    reg = str(regime).strip()
    per_sig: dict[str, list[float]] = {}
    for row in _closed_rows():
        if str(row.get("regime") or "").strip() != reg:
            continue
        r = _row_r(row)
        if r is None:
            continue
        for sig in str(row.get("archetype") or "").split("|"):
            sig = sig.strip()
            if sig:
                per_sig.setdefault(sig, []).append(r)
    out: dict[str, float] = {}
    for sig, rs in per_sig.items():
        if len(rs) >= min_n:
            out[sig] = _bucket(sum(rs) / len(rs))
    if out:
        log.info("regime_calibration_ready", regime=reg, signals=len(out))
    return out


def rolling_expectancy(windows: tuple = (50, 100, 250)) -> dict[int, float]:
    """Edge-decay lens: expectancy over the LAST 50/100/250 outcomes
    (chronological). A 250-window healthy but 50-window sinking = edge dying
    NOW — funds kill strategies, retail marries them. Windows without enough
    data are omitted (no claim)."""
    rows = _closed_rows()
    rs: list[float] = []
    for row in rows:                      # insertion order = logged order
        r = _row_r(row)
        if r is not None:
            rs.append(r)
    out: dict[int, float] = {}
    for w in windows:
        if len(rs) >= w:
            tail = rs[-w:]
            out[w] = round(sum(tail) / w, 3)
    return out


def live_calibration(min_n: int = _MIN_N) -> dict[str, float]:
    """{signal: score_multiplier} from live outcomes, gated at min_n.

    Only signals with a real sample are returned; everything else is left
    for the caller to default to 1.0. The caller blends this CONSERVATIVELY
    (see UnifiedScanner) so live data can demote a leaky signal but never
    inflate one the backtest already distrusts."""
    prof = profile_edge()
    try:
        from scan.signal_registry import signal_ids
        canonical = set(signal_ids())
    except Exception:
        canonical = set(prof.get("signals") or {})
    out: dict[str, float] = {}
    for sig, a in prof["signals"].items():
        if sig not in canonical:
            continue
        if a["n"] >= min_n:
            out[sig] = _bucket(a["expectancy_r"])
    if out:
        excluded = []
        for sig in sorted(canonical):
            n = int((prof.get("signals", {}).get(sig) or {}).get("n") or 0)
            if n < min_n:
                excluded.append({"signal_id": sig, "n": n, "min_n": int(min_n)})
        log.info(
            "live_calibration_ready",
            signals=len(out),
            scanner_catalog=len(canonical),
            min_n=int(min_n),
            excluded=excluded,
        )
    return out
