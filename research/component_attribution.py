"""Component-replacement attribution of the equity rulebook (PR-2026-12-26-COMPONENTS). Research only.

    PYTHONPATH=. python -m research.component_attribution run --window EXPLORATORY --out <dir>
    PYTHONPATH=. python -m research.component_attribution run --window CONFIRMATION --out <dir>
    PYTHONPATH=. python -m research.component_attribution decide --exploratory <json> --confirmation <json> --out <json>

The design is fixed by docs/research/preregistration_component_attribution_2026-12-26.md (read it first). In short:
the baseline B0 is the production equity rulebook as executed (production scanner detections, top five by score ->
the plan's buy-stop under ``product.trade_contract.PAPER_PRODUCTION_EOD`` -> 1% risk / 10% name-cap sizing -> India
cash costs + slippage). Each arm replaces exactly ONE component with a control; every arm calls the same
``settle()`` (run at zero cost so costs are charged once) and the same :func:`economics`. Paired contrasts per
decision session are tested with ``research.overlap_inference`` and Holm across the family; a contrast is CONFIRMED
only when the confirmation window replicates the exploratory sign.

Nothing here reaches production: no runtime file is read or written (the scanner runs inside the caller's
QT_RUNTIME_ROOT, which the queue job points at a scratch directory), no network, no broker. The protected holdout
(bars dated >= 2025-11-01) is refused by the loader.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from product.trade_contract import (FILLED_STATUSES, LABEL_STATUSES, PAPER_PRODUCTION_EOD, Outcome, TradeContract,
                                    absolute_viability, settle)
from research.auto_research.costs import india_cash_costs

PREREG_ID = "PR-2026-12-26-COMPONENTS"
PREREG_PATH = Path(__file__).resolve().parents[1] / "docs" / "research" / \
    "preregistration_component_attribution_2026-12-26.md"
HOLDOUT_START = "2025-11-01"
PANELS = "/Volumes/QuantTermStorage/QuantTermResearch/panels"
WINDOWS = {
    "EXPLORATORY": {"panel": f"{PANELS}/legacy-cm-752d5067-2014-bridged-v2", "start": "2014-01-01",
                    "end": "2019-09-30"},
    "CONFIRMATION": {"panel": f"{PANELS}/full-da58279f-2019-bridged-v3", "start": "2019-10-01",
                     "end": "2025-10-31"},
}
SEED = 20261226
N_SEEDS = 100
K_BOOK = 5
GRID_STEP = 5
WARMUP = 260
HIST_BARS = 300
CAPITAL = 1_00_00_000.0
CAPITAL_SMALL = 1_00_000.0
RISK_PCT = 1.0
CAP_PCT = 10.0
SLIP_BP_PER_SIDE = 5.0
MIN_TURNOVER_LACS = 100.0
PRICE_FLOOR = 20.0
ATR_KS = (1.0, 1.5, 2.0)
TIME_EXITS = (5, 10, 20)
OK_STATUSES = ("OK", "FIRST_OBSERVATION", "RENAME_BRIDGED")
HORIZON = PAPER_PRODUCTION_EOD.required_sessions          # 11: the overlap horizon of a B0 order

#: B0's execution rules with costs removed (costs are charged once, by :func:`economics`).
BASE = PAPER_PRODUCTION_EOD.derive(cost_round_trip_pct=0.0, slippage_pct_per_side=0.0,
                                   note="PAPER_PRODUCTION_EOD at zero cost; costs applied by economics()")
#: E1: fills at the plan entry, stops/targets at their levels (no gap-through). Non-executable upper bound.
IDEAL = BASE.derive(name="IDEAL_FILL", max_entry_pct=None, gap_aware_exits=False)
_TINY, _HUGE = 1e-9, 1e12                                  # an exit level that can never trade


def time_exit_contract(n: int) -> TradeContract:
    """H_n: the same entry rules as B0; no stop, no target, no trail; exit at the close of the n-th marked session."""
    return BASE.derive(name=f"TIME_EXIT_{n}", max_hold_sessions=int(n), breakeven_trigger_pct=None)


MAX_NEED = max(BASE.required_sessions, *(time_exit_contract(n).required_sessions for n in TIME_EXITS))

FAMILY = ("SELECT_EW_UNIVERSE", "TIMING_NEXT_OPEN", "EXECUTION_IDEAL", "STOP_ATR_1.0", "STOP_ATR_1.5",
          "STOP_ATR_2.0", "EXIT_TIME_5", "EXIT_TIME_10", "EXIT_TIME_20", "REGIME_FILTER_ON", "SIZE_EQUAL_NOTIONAL")


# ── economics: the ONE place costs and sizing are applied ────────────────────────────────────────────────────────

def economics(fill: float, exit_px: float, risk_stop: float, *, capital: float = CAPITAL, sizing: str = "RISK",
              cost_mult: float = 1.0) -> dict | None:
    """Rs economics of one filled long trade. None when the size rounds to zero (not placed)."""
    risk = fill - risk_stop
    if not (fill > 0 and exit_px > 0 and risk > 0):
        return None
    if sizing == "RISK":
        qty = math.floor(min(capital * RISK_PCT / 100.0 / risk, capital * CAP_PCT / 100.0 / fill))
    elif sizing == "EQUAL_NOTIONAL":
        qty = math.floor(capital * CAP_PCT / 100.0 / fill)
    else:
        raise ValueError(f"unknown sizing {sizing!r}")
    if qty <= 0:
        return None
    gross = qty * (exit_px - fill)
    cost = cost_mult * (india_cash_costs(fill, exit_px, qty) + qty * (fill + exit_px) * SLIP_BP_PER_SIDE / 1e4)
    net = gross - cost
    return {"qty": qty, "notional": qty * fill, "gross": gross, "cost": cost, "net": net,
            "net_r": net / (qty * risk), "gross_r": gross / (qty * risk)}


# ── one order under one arm ───────────────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Order:
    """A detection's plan on decision session ``t`` (absolute prices, CA-adjusted) and its PIT context."""
    t: int
    symbol: str
    entry: float
    stop: float
    target: float
    close: float
    atr: float
    score: float = 0.0
    signals: tuple = ()


def _ideal_bars(bars: Mapping[str, Sequence[float]], entry: float) -> dict:
    """E1's bars: on the validity session a resting stop is assumed to fill AT the entry (open/low clipped to it)."""
    b = {k: list(v) for k, v in bars.items()}
    if b["high"] and b["high"][0] >= entry:
        b["open"][0] = min(b["open"][0], entry)
        b["low"][0] = min(b["low"][0], entry)
    return b


def settle_arm(arm: str, order: Order, bars: Mapping[str, Sequence[float]]) -> tuple[Outcome | None, float]:
    """(Outcome, sizing stop) of ``order`` under ``arm``; (None, nan) when the arm places no order."""
    e, s, tg = order.entry, order.stop, order.target
    if arm in ("B0", "REGIME_FILTER_ON", "SIZE_EQUAL_NOTIONAL", "COST_ZERO", "COST_2X", "SELECT"):
        return settle(BASE, (e, s, tg), bars), s
    if arm == "TIMING_NEXT_OPEN":
        o0 = float(bars["open"][0]) if bars and len(bars["open"]) else float("nan")
        if not (math.isfinite(o0) and s < o0 < tg):
            return None, float("nan")
        return settle(BASE, (o0, s, tg), bars), s
    if arm == "EXECUTION_IDEAL":
        return settle(IDEAL, (e, s, tg), _ideal_bars(bars, e)), s
    if arm.startswith("STOP_ATR_"):
        k = float(arm.rsplit("_", 1)[1])
        s2 = e - k * order.atr
        if not (order.atr > 0 and 0 < s2 < e):
            return None, float("nan")
        return settle(BASE, (e, s2, tg), bars), s2
    if arm.startswith("EXIT_TIME_"):
        n = int(arm.rsplit("_", 1)[1])
        return settle(time_exit_contract(n), (e, _TINY, max(_HUGE, tg)), bars), s
    raise ValueError(f"unknown arm {arm!r}")


ARM_SIZING = {"SIZE_EQUAL_NOTIONAL": "EQUAL_NOTIONAL"}
ARM_COST = {"COST_ZERO": 0.0, "COST_2X": 2.0}


def evaluate(arm: str, order: Order, bars, *, capital: float = CAPITAL) -> dict:
    """One row: status + economics of ``order`` under ``arm`` (economics None for a no-fill/unknown/not placed)."""
    out, rstop = settle_arm(arm, order, bars)
    if out is None:
        return {"status": "NOT_PLACED", "known": True, "filled": False, "econ": None, "outcome": None}
    known = out.status in LABEL_STATUSES
    filled = out.status in FILLED_STATUSES
    econ = None
    if filled:
        econ = economics(out.fill_price, out.exit_price, rstop, capital=capital,
                         sizing=ARM_SIZING.get(arm, "RISK"), cost_mult=ARM_COST.get(arm, 1.0))
        if econ is None:
            return {"status": "NOT_PLACED", "known": True, "filled": False, "econ": None, "outcome": None}
        econ["held"] = out.holding_sessions
    return {"status": out.status, "known": known, "filled": filled, "econ": econ, "outcome": out}


def relative_plan(order: Order, close_k: float) -> tuple[float, float, float]:
    """B0's plan geometry moved to another name: same entry/stop/target ratios to the decision close."""
    f = close_k / order.close
    return order.entry * f, order.stop * f, order.target * f


# ── panel loading (holdout refused) ───────────────────────────────────────────────────────────────────────────────

@dataclass
class Panel:
    dates: np.ndarray            # 'YYYY-MM-DD' strings, the panel's session calendar
    symbols: np.ndarray
    open: np.ndarray             # (T, N) CA-adjusted, NaN where the name did not trade
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    raw_close: np.ndarray
    volume: np.ndarray
    deliv: np.ndarray
    turnover: np.ndarray         # Rs lakh
    bad: np.ndarray              # bool: a return status that is not OK on that session
    events: dict                 # symbol -> [(ex_date, factor)] for raw_price_multiplier
    integrity: dict

    def bars(self, j: int, t: int, need: int) -> dict | None:
        """open/high/low/close of the ``need`` sessions after ``t`` for name ``j``; None if any is unknown."""
        a, b = t + 1, t + 1 + need
        if b > len(self.dates) or self.bad[a:b, j].any():
            return None
        out = {"open": self.open[a:b, j], "high": self.high[a:b, j], "low": self.low[a:b, j],
               "close": self.close[a:b, j]}
        if not all(np.isfinite(v).all() for v in out.values()):
            return None                                # a session without a trade: unknown for EVERY arm
        return out


def adjust_multiplier(dates: Sequence[str], events: Sequence[tuple[str, float]]) -> np.ndarray:
    """Per-session divisor turning raw prices into back-adjusted ones: product of factors with ex-date > session."""
    m = np.ones(len(dates))
    d = np.asarray(dates)
    for ex, f in events:
        if f and f > 0 and f != 1.0:
            m[d < ex] *= float(f)
    return m


def load_panel(panel_dir: str, start: str, end: str) -> Panel:
    import pandas as pd
    import pyarrow.parquet as pq
    if end >= HOLDOUT_START:
        raise SystemExit("refused: the window reaches the protected holdout (>= 2025-11-01)")
    p = Path(panel_dir)
    b = pq.read_table(p / "bars.parquet", columns=["date", "symbol", "series", "open", "high", "low", "close", "volume",
                                                    "turnover_lacs", "deliv_pct", "isin", "ordinary", "entity"],
                      read_dictionary=["symbol", "series", "entity"]).to_pandas()
    b["date"] = pd.to_datetime(b["date"]).dt.strftime("%Y-%m-%d")
    b = b[(b["date"] >= start) & (b["date"] <= end) & b["ordinary"].astype(bool)
          & b["isin"].astype(str).str.startswith("INE") & b["series"].astype(str).isin(["EQ", "BE", "BZ"])]
    r = pq.read_table(p / "returns.parquet", columns=["date", "symbol", "factor", "status"],
                      read_dictionary=["symbol", "status"]).to_pandas()
    r["date"] = pd.to_datetime(r["date"]).dt.strftime("%Y-%m-%d")
    r = r[(r["date"] >= start) & (r["date"] <= end)]
    m = b.merge(r, on=["date", "symbol"], how="left")
    if (m["date"] >= HOLDOUT_START).any():
        raise SystemExit("refused: holdout bars present after filtering")
    m["key"] = m["entity"].astype(object).where(m["entity"].notna(), m["symbol"].astype(object)).astype(str)
    m = m.sort_values(["date", "key"]).drop_duplicates(["date", "key"], keep="last")
    dates = np.array(sorted(m["date"].unique()))
    syms = np.array(sorted(m["key"].unique()))
    di = {d: i for i, d in enumerate(dates)}
    si = {s: i for i, s in enumerate(syms)}
    ti, sj = m["date"].map(di).to_numpy(), m["key"].map(si).to_numpy()
    T, N = len(dates), len(syms)

    def grid(col, fill=np.nan, dtype=float):
        g = np.full((T, N), fill, dtype=dtype)
        g[ti, sj] = m[col].to_numpy(dtype=dtype)
        return g

    raw = {c: grid(c) for c in ("open", "high", "low", "close")}
    st = m["status"].astype(object).fillna("MISSING").astype(str).to_numpy()
    bad = np.zeros((T, N), dtype=bool)
    bad[ti, sj] = ~np.isin(st, OK_STATUSES)
    fac = m["factor"].to_numpy(dtype=float)
    ev_rows = np.where(np.isfinite(fac) & (fac > 0) & (np.abs(fac - 1.0) > 1e-12))[0]
    events: dict[str, list] = {}
    for k in ev_rows:
        events.setdefault(syms[sj[k]], []).append((dates[ti[k]], float(fac[k])))
    div = np.ones((T, N))
    for s, ev in events.items():
        div[:, si[s]] = adjust_multiplier(dates, ev)
    adj = {c: raw[c] / div for c in raw}
    vol = grid("volume") * div                         # shares scale with the split (volume x factor before ex)
    integ = {}
    try:
        integ = json.loads((p / "integrity.json").read_text()).get("content_sha256", {})
    except Exception:
        pass
    return Panel(dates, syms, adj["open"], adj["high"], adj["low"], adj["close"], raw["close"], vol,
                 grid("deliv_pct"), grid("turnover_lacs"), bad, events, integ)


# ── point-in-time context ─────────────────────────────────────────────────────────────────────────────────────────

def eligibility(P: Panel) -> np.ndarray:
    """(T, N) bool: liquidity, price floor, history and a clean lookback, all using sessions <= t."""
    import pandas as pd
    tv = pd.DataFrame(P.turnover)
    med = tv.rolling(20, min_periods=15).median().to_numpy()
    present = np.isfinite(P.close)
    hist = np.cumsum(present, axis=0)
    badc = np.cumsum(P.bad, axis=0)
    bad_lb = badc - np.vstack([np.zeros((WARMUP, P.bad.shape[1])), badc[:-WARMUP]]) if len(badc) > WARMUP else badc
    return present & (med >= MIN_TURNOVER_LACS) & (P.raw_close >= PRICE_FLOOR) & (hist >= WARMUP) & (bad_lb == 0)


def ew_index_risk_off(P: Panel, elig: np.ndarray) -> np.ndarray:
    """(T,) bool: the PIT equal-weight eligible index has SMA50 < SMA200 (core.regime_engine's RISK_OFF rule)."""
    import pandas as pd
    c = P.close
    ret = np.full_like(c, np.nan)
    ret[1:] = c[1:] / c[:-1] - 1.0
    ret = np.clip(ret, -0.2, 0.2)
    import warnings
    ret[1:][~elig[:-1]] = np.nan                       # members as of the prior session
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        daily = np.nanmean(ret, axis=1) if ret.size else np.array([])
    daily = np.nan_to_num(daily, nan=0.0)
    level = pd.Series(np.cumprod(1.0 + daily))
    s50, s200 = level.rolling(50).mean().to_numpy(), level.rolling(200).mean().to_numpy()
    return np.where(np.isfinite(s200), s50 < s200, False)


def atr14(P: Panel, j: int, t: int) -> float:
    h, lo, c = P.high[t - 14:t + 1, j], P.low[t - 14:t + 1, j], P.close[t - 15:t + 1, j]
    if len(h) < 15 or len(c) < 16:
        return float("nan")
    tr = np.maximum(h[1:] - lo[1:], np.maximum(np.abs(h[1:] - c[1:-1]), np.abs(lo[1:] - c[1:-1])))
    v = float(np.mean(tr))
    return v if math.isfinite(v) else float("nan")


# ── detections: the production scanner, resumable ─────────────────────────────────────────────────────────────────

def decision_grid(P: Panel, first: str | None = None, last: str | None = None) -> list[int]:
    T = len(P.dates)
    out = []
    for t in range(WARMUP, T - MAX_NEED):
        if t % GRID_STEP:
            continue
        d = P.dates[t]
        if (first and d < first) or (last and d > last):
            continue
        out.append(t)
    return out


def _frame(P: Panel, j: int, t: int):
    import pandas as pd
    lo = max(0, t - HIST_BARS + 1)
    sl = slice(lo, t + 1)
    ok = np.isfinite(P.close[sl, j])
    idx = pd.DatetimeIndex(P.dates[sl][ok])
    df = pd.DataFrame({"open": P.open[sl, j][ok], "high": P.high[sl, j][ok], "low": P.low[sl, j][ok],
                       "close": P.close[sl, j][ok], "volume": P.volume[sl, j][ok],
                       "deliv_per": P.deliv[sl, j][ok]}, index=idx)
    ev = P.events.get(P.symbols[j])
    if ev:
        df.attrs["ca_events"] = list(ev)
    return df


def detect(P: Panel, elig: np.ndarray, grid: Iterable[int], cache: Path, *, analyze: Callable | None = None,
           max_symbols: int | None = None, log=print) -> dict[int, list[Order]]:
    """Production scanner detections per decision session; appended to ``cache`` (jsonl) so a restart resumes."""
    done: dict[int, list[Order]] = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue                               # a torn last line from an interrupted run is redone
            done[int(rec["t"])] = [Order(**{**o, "signals": tuple(o.get("signals") or ())}) for o in rec["orders"]]
    if analyze is None:
        from scan.unified_scanner import UnifiedScanner
        sc = UnifiedScanner(evidence_gate=False)
        analyze = sc._analyze
    t0 = time.perf_counter()
    grid = list(grid)
    for n, t in enumerate(grid):
        if t in done:
            continue
        cols = np.where(elig[t])[0]
        if max_symbols:
            cols = cols[np.linspace(0, len(cols) - 1, min(max_symbols, len(cols))).astype(int)] if len(cols) else cols
        orders = []
        for j in cols:
            try:
                res = analyze(str(P.symbols[j]), _frame(P, j, t))
            except Exception:
                continue
            if res is None or not getattr(res, "signals", None):
                continue
            e, s, tg = float(res.entry), float(res.stop), float(res.target)
            if not (all(math.isfinite(v) for v in (e, s, tg)) and 0 < s < e < tg):
                continue
            orders.append(Order(t=int(t), symbol=str(P.symbols[j]), entry=e, stop=s, target=tg,
                                close=float(P.close[t, j]), atr=atr14(P, j, t), score=float(res.score or 0.0),
                                signals=tuple(res.signals)))
        done[t] = orders
        with cache.open("a") as fh:
            fh.write(json.dumps({"t": int(t), "date": P.dates[t], "orders": [o.__dict__ | {"signals": list(o.signals)}
                                                                          for o in orders]}) + "\n")
        if n % 10 == 0:
            log(f"detect {P.dates[t]} ({n + 1}/{len(grid)}): {len(orders)} detections, "
                f"{time.perf_counter() - t0:.0f}s")
    return {t: done.get(t, []) for t in grid}


def book(orders: Sequence[Order], k: int | None = K_BOOK) -> list[Order]:
    ranked = sorted(orders, key=lambda o: (-o.score, o.symbol))
    return ranked if k is None else ranked[:k]


# ── the experiment on one window ──────────────────────────────────────────────────────────────────────────────────

ARMS = ("B0", "SELECT_EW_UNIVERSE", "TIMING_NEXT_OPEN", "EXECUTION_IDEAL", "STOP_ATR_1.0", "STOP_ATR_1.5",
        "STOP_ATR_2.0", "EXIT_TIME_5", "EXIT_TIME_10", "EXIT_TIME_20", "REGIME_FILTER_ON", "SIZE_EQUAL_NOTIONAL",
        "COST_ZERO", "COST_2X")


def _need(arm: str) -> int:
    return time_exit_contract(int(arm.rsplit("_", 1)[1])).required_sessions if arm.startswith("EXIT_TIME_") \
        else BASE.required_sessions


def _universe_rows(P: Panel, elig: np.ndarray, t: int, order: Order, capital: float) -> list[dict]:
    """Every eligible name on t (with known bars) under B0's relative plan: the selection control's population."""
    rows = []
    for j in np.where(elig[t])[0]:
        bars = P.bars(int(j), t, MAX_NEED)
        if bars is None:
            continue
        e, s, tg = relative_plan(order, float(P.close[t, j]))
        o = Order(t=t, symbol=str(P.symbols[j]), entry=e, stop=s, target=tg, close=float(P.close[t, j]),
                  atr=float("nan"))
        r = evaluate("SELECT", o, bars, capital=capital)
        if r["known"]:
            rows.append(r)
    return rows


def run_window(P: Panel, detections: Mapping[int, Sequence[Order]], elig: np.ndarray, *,
               capital: float = CAPITAL, k: int | None = K_BOOK, n_seeds: int = N_SEEDS,
               with_selection: bool = True) -> dict:
    """Every arm on identical decision sessions. Returns per-session returns, per-order rows and summaries."""
    risk_off = ew_index_risk_off(P, elig)
    sess = sorted(detections)
    per = {a: {} for a in ARMS}                       # arm -> {t: net Rs}
    rows = {a: [] for a in ARMS}                      # arm -> [(t, row)]
    s1 = {i: {} for i in range(n_seeds)}
    s1_rows0: list = []
    unknown_b0 = 0
    col = {s: i for i, s in enumerate(P.symbols)}
    for t in sess:
        bk = book(detections[t], k)
        if not bk:
            continue
        for a in ARMS:
            per[a].setdefault(t, 0.0)
        for i in range(n_seeds):
            s1[i].setdefault(t, 0.0)
        for oi, o in enumerate(bk):
            j = col[o.symbol]
            bars = P.bars(j, t, MAX_NEED)
            if bars is None:
                unknown_b0 += 1
                continue
            for a in ARMS:
                if a == "SELECT_EW_UNIVERSE":
                    continue
                if a == "REGIME_FILTER_ON" and risk_off[t]:
                    rows[a].append((t, {"status": "NOT_PLACED", "known": True, "filled": False, "econ": None,
                                        "outcome": None}))
                    continue
                r = evaluate(a, o, bars, capital=capital)
                rows[a].append((t, r))
                if r["econ"]:
                    per[a][t] += r["econ"]["net"]
            if with_selection:
                uni = _universe_rows(P, elig, t, o, capital)
                if uni:
                    per["SELECT_EW_UNIVERSE"][t] += float(np.mean([u["econ"]["net"] if u["econ"] else 0.0
                                                                   for u in uni]))
                    rows["SELECT_EW_UNIVERSE"].append((t, {"status": "EW", "known": True, "filled": True,
                                                           "econ": {"net": float(np.mean([u["econ"]["net"] if u["econ"]
                                                                                          else 0.0 for u in uni])),
                                                                    "names": len(uni)}, "outcome": None}))
                    rng = np.random.default_rng(SEED + 7919 * int(t) + oi)
                    picks = rng.integers(0, len(uni), size=n_seeds)
                    for i, pk in enumerate(picks):
                        u = uni[int(pk)]
                        s1[i][t] += u["econ"]["net"] if u["econ"] else 0.0
                        if i == 0:
                            s1_rows0.append((t, u))
    return {"per_session": per, "rows": rows, "s1": s1, "s1_rows0": s1_rows0, "risk_off": risk_off,
            "unknown_b0_orders": unknown_b0, "capital": capital}


def _maxdd(x: Sequence[float]) -> float:
    c = np.cumsum(np.asarray(x, dtype=float))
    peak = np.maximum.accumulate(np.r_[0.0, c])[1:]
    return float(np.max(peak - c)) if len(c) else 0.0


def summarise_arm(arm: str, per: Mapping[int, float], rows: Sequence[tuple[int, dict]], capital: float) -> dict:
    ts = sorted(per)
    ret = np.array([per[t] / capital for t in ts])
    filled = [r for _t, r in rows if r["filled"] and r["econ"] and "net_r" in r["econ"]]
    placed = [r for _t, r in rows if r["status"] != "NOT_PLACED"]
    known = [r for _t, r in rows if r["known"] and r["status"] != "NOT_PLACED"]
    out = {"sessions": len(ts), "orders": len(rows), "placed": len(placed), "known": len(known),
           "filled": len(filled), "fill_rate": (len(filled) / len(known)) if known else None,
           "mean_session_return_on_capital": float(ret.mean()) if len(ret) else None,
           "annualised_simple": float(ret.mean() * 248.0 / GRID_STEP) if len(ret) else None,
           "max_drawdown_on_capital": _maxdd(ret)}
    if filled:
        nr = np.array([r["econ"]["net_r"] for r in filled])
        out.update(hit_rate=float(np.mean([r["econ"]["net"] > 0 for r in filled])), mean_net_r=float(nr.mean()),
                   mean_gross_r=float(np.mean([r["econ"]["gross_r"] for r in filled])),
                   gross_rs=float(sum(r["econ"]["gross"] for r in filled)),
                   cost_rs=float(sum(r["econ"]["cost"] for r in filled)),
                   net_rs=float(sum(r["econ"]["net"] for r in filled)),
                   turnover_per_session=float(sum(2 * r["econ"]["notional"] for r in filled) / capital / max(1, len(ts))),
                   capital_utilisation=float(sum(r["econ"]["notional"] * r["econ"].get("held", 0) for r in filled)
                                             / (capital * GRID_STEP * max(1, len(ts)))))
        st: dict[str, list] = {}
        for r in filled:
            st.setdefault(r["status"], []).append(r["econ"]["net_r"])
        out["exit_reasons"] = {k: {"n": len(v), "share": len(v) / len(filled), "mean_net_r": float(np.mean(v))}
                               for k, v in sorted(st.items())}
    nf: dict[str, int] = {}
    for r in known:
        if not r["filled"]:
            nf[r["status"]] = nf.get(r["status"], 0) + 1
    out["no_fill_reasons"] = nf
    return out


def viability(arm: str, rows: Sequence[tuple[int, dict]], dates: Sequence[str]) -> dict:
    """absolute_viability on per-order NET R (economics), clustered by decision session."""
    pairs = []
    for t, r in rows:
        o = r.get("outcome")
        if o is None:
            continue
        if r["filled"] and r["econ"] and "net_r" in r["econ"]:
            o = replace(o, r=float(r["econ"]["net_r"]), y=float(r["econ"]["net_r"]))
        elif r["filled"]:
            continue                                   # size rounded to zero: not a trade
        pairs.append((dates[t], o))
    return absolute_viability(pairs)


def paired(per_arm: Mapping[int, float], per_b0: Mapping[int, float], capital: float) -> dict:
    from research.overlap_inference import cells_from_pairs, overlap_robust_test
    ts = sorted(set(per_b0))
    pairs = [(t, (per_arm.get(t, 0.0) - per_b0[t]) / capital) for t in ts]
    res = overlap_robust_test(cells_from_pairs(pairs), HORIZON)
    return {k: res.get(k) for k in ("n", "sessions", "independent_sessions", "mean", "se", "t", "df", "p_two_sided",
                                    "lower_95_one_sided", "ci95", "status")}


def holm(pvals: Mapping[str, float | None]) -> dict[str, float | None]:
    """Holm step-down adjusted p-values (None stays None and counts as untestable, adjusted 1.0)."""
    items = sorted(((p if p is not None else 1.0), k) for k, p in pvals.items())
    m, run, out = len(items), 0.0, {}
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run if pvals[k] is not None else None
    return out


def analyse(res: Mapping[str, Any], dates: Sequence[str]) -> dict:
    cap = res["capital"]
    per, rows = res["per_session"], res["rows"]
    arms = {a: summarise_arm(a, per[a], rows[a], cap) for a in ARMS}
    for a in ARMS:
        if a != "SELECT_EW_UNIVERSE":
            arms[a]["viability"] = viability(a, rows[a], dates)
    contrasts = {a: paired(per[a], per["B0"], cap) for a in FAMILY}
    p2 = {a: (c["p_two_sided"] if c.get("status") == "OK" else None) for a, c in contrasts.items()}
    adj = holm(p2)
    for a in FAMILY:
        contrasts[a]["holm_p_two_sided"] = adj[a]
    b0 = arms["B0"]
    be = None
    if b0.get("cost_rs"):
        be = b0["gross_rs"] / b0["cost_rs"]            # cost multiplier at which net = 0
    s1 = res["s1"]
    s1_means = [float(np.mean([v / cap for v in s1[i].values()])) for i in s1 if s1[i]]
    b0m = b0.get("mean_session_return_on_capital")
    s1_rows0 = res.get("s1_rows0") or []
    return {"arms": arms, "contrasts": contrasts,
            "break_even_cost_multiplier": be,
            "select_random": {"seeds": len(s1_means), "mean_of_seed_means": float(np.mean(s1_means)) if s1_means else None,
                              "p05_p50_p95": [float(np.percentile(s1_means, q)) for q in (5, 50, 95)] if s1_means else None,
                              "share_of_seeds_beating_B0": float(np.mean([m > b0m for m in s1_means]))
                              if s1_means and b0m is not None else None,
                              "viability_seed0": viability("SELECT_RANDOM", s1_rows0, dates) if s1_rows0 else None},
            "risk_off_share_of_sessions": float(np.mean([res["risk_off"][t] for t in per["B0"]])) if per["B0"] else None,
            "unknown_b0_orders": res["unknown_b0_orders"]}


def provenance(P: Panel, window: str, extra: Mapping | None = None) -> dict:
    root = Path(__file__).resolve().parents[1]
    try:
        sha = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10).stdout.strip()
    except Exception:
        sha = ""
    pre = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest() if PREREG_PATH.exists() else ""
    return {"prereg_id": PREREG_ID, "prereg_sha256": pre, "git_sha": sha, "window": window,
            "panel": WINDOWS.get(window, {}).get("panel"), "panel_content_sha256": P.integrity,
            "first_session": str(P.dates[0]), "last_session": str(P.dates[-1]), "holdout_start": HOLDOUT_START,
            "contracts": {"B0": BASE.contract_id, "IDEAL": IDEAL.contract_id,
                          **{f"TIME_{n}": time_exit_contract(n).contract_id for n in TIME_EXITS}},
            "capital": CAPITAL, "k_book": K_BOOK, "grid_step": GRID_STEP, "seed": SEED, "n_seeds": N_SEEDS,
            "evidence": "EXPLORATORY" if window == "EXPLORATORY" else "CONFIRMATION (replication check)",
            **dict(extra or {})}


def run(window: str, out_dir: str, *, first: str | None = None, last: str | None = None,
        max_symbols: int | None = None, n_seeds: int = N_SEEDS, label: str = "") -> dict:
    w = WINDOWS[window]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{window.lower()}{('_' + label) if label else ''}"
    t0 = time.perf_counter()
    P = load_panel(w["panel"], w["start"], w["end"])
    print(f"panel {window}: {len(P.dates)} sessions x {len(P.symbols)} names ({time.perf_counter() - t0:.0f}s)",
          flush=True)
    elig = eligibility(P)
    grid = decision_grid(P, first, last)
    det = detect(P, elig, grid, out / f"{tag}_detections.jsonl", max_symbols=max_symbols,
                 log=lambda m: print(m, flush=True))
    report: dict[str, Any] = {"provenance": provenance(P, window, {"decision_sessions": len(grid),
                                                                   "first_decision": P.dates[grid[0]] if grid else None,
                                                                   "last_decision": P.dates[grid[-1]] if grid else None,
                                                                   "max_symbols": max_symbols, "label": label}),
                              "detections": int(sum(len(v) for v in det.values())),
                              "sessions_with_detections": int(sum(1 for v in det.values() if v))}
    print("arms: primary (C = Rs 1 crore, K = 5)", flush=True)
    report["primary"] = analyse(run_window(P, det, elig, capital=CAPITAL, n_seeds=n_seeds), P.dates)
    print("reference: every detection", flush=True)
    report["reference_all_detections"] = analyse(run_window(P, det, elig, capital=CAPITAL, k=None, n_seeds=0,
                                                            with_selection=False), P.dates)
    print("reference: capital Rs 1 lakh", flush=True)
    report["reference_capital_1_lakh"] = analyse(run_window(P, det, elig, capital=CAPITAL_SMALL, n_seeds=0,
                                                            with_selection=False), P.dates)
    report["elapsed_s"] = round(time.perf_counter() - t0, 1)
    (out / f"{tag}.json").write_text(json.dumps(report, indent=1, default=_json_default))
    return report


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


# ── the confirmation decision ────────────────────────────────────────────────────────────────────────────────────

def decide(exp: Mapping[str, Any], conf: Mapping[str, Any]) -> dict:
    """Apply the pre-registered rule: same sign + confirmation Holm one-sided p < 0.05."""
    ce, cc = exp["primary"]["contrasts"], conf["primary"]["contrasts"]
    one: dict[str, float | None] = {}
    for a in FAMILY:
        me, mc = ce[a].get("mean"), cc[a].get("mean")
        p2 = cc[a].get("p_two_sided")
        if me is None or mc is None or p2 is None or cc[a].get("status") != "OK" or ce[a].get("status") != "OK" \
                or me == 0:
            one[a] = None
            continue
        one[a] = p2 / 2.0 if (mc > 0) == (me > 0) else 1.0 - p2 / 2.0
    adj = holm(one)
    table = {}
    for a in FAMILY:
        me, mc = ce[a].get("mean"), cc[a].get("mean")
        same = me is not None and mc is not None and me != 0 and (me > 0) == (mc > 0)
        ok = bool(same and adj[a] is not None and adj[a] < 0.05)
        table[a] = {"exploratory_mean": me, "confirmation_mean": mc, "same_sign": same,
                    "confirmation_one_sided_p": one[a], "confirmation_holm_p": adj[a],
                    "verdict": "CONFIRMED" if ok else "NOT_CONFIRMED",
                    "confirmation_arm_viability": (conf["primary"]["arms"].get(a, {}).get("viability") or {}).get("verdict")}
    winners = sorted((a for a in FAMILY if table[a]["verdict"] == "CONFIRMED" and table[a]["confirmation_mean"] > 0),
                     key=lambda a: -table[a]["confirmation_mean"])
    return {"prereg_id": PREREG_ID, "contrasts": table,
            "single_best_intervention": winners[0] if winners else None,
            "answer": (f"{winners[0]} improves net return per session on capital by "
                       f"{table[winners[0]]['confirmation_mean']:.5f} (confirmation); its absolute viability: "
                       f"{table[winners[0]]['confirmation_arm_viability']}") if winners else
                      "none: no component replacement is CONFIRMED to improve net economics",
            "baseline_viability": {"exploratory": exp["primary"]["arms"]["B0"].get("viability", {}).get("verdict"),
                                   "confirmation": conf["primary"]["arms"]["B0"].get("viability", {}).get("verdict")}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--window", choices=sorted(WINDOWS), required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--first-decision")
    r.add_argument("--last-decision")
    r.add_argument("--max-symbols", type=int)
    r.add_argument("--seeds", type=int, default=N_SEEDS)
    r.add_argument("--label", default="")
    d = sub.add_parser("decide")
    d.add_argument("--exploratory", required=True)
    d.add_argument("--confirmation", required=True)
    d.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        rep = run(a.window, a.out, first=a.first_decision, last=a.last_decision, max_symbols=a.max_symbols,
                  n_seeds=a.seeds, label=a.label)
        b0 = rep["primary"]["arms"]["B0"]
        print(json.dumps({"detections": rep["detections"], "B0": {k: b0.get(k) for k in
                          ("sessions", "filled", "mean_session_return_on_capital", "mean_net_r")},
                          "elapsed_s": rep["elapsed_s"]}, default=_json_default))
        return 0
    res = decide(json.loads(Path(a.exploratory).read_text()), json.loads(Path(a.confirmation).read_text()))
    Path(a.out).write_text(json.dumps(res, indent=1, default=_json_default))
    print(res["answer"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
