"""Executable small-account book: what ₹1 lakh under the approved limits can actually hold.

Broad-universe research measures information (a 50-200 name quantile).  This
simulator answers the separate question the account faces: take the same daily
score, buy at most ``max_positions`` names in WHOLE shares at the next open,
cap each at ``max_weight`` of equity, pay every statutory charge and the fixed
DP charge, keep idle cash idle, and hold with a turnover buffer.  The gap
between the two is the implementation shortfall; it is reported, never assumed
away.  A 70-name book's return is not what its top five earn.

Methodology studied 29 Nov 2026 (ideas only, no code copied):
* Qlib @54355232 ``qlib/contrib/strategy/signal_strategy.py`` TopkDropoutStrategy
  (hold top-k, replace at most ``n_drop`` per rebalance): here a rank buffer
  plus a minimum holding period, because costs are fixed per trade.
* Qlib ``qlib/backtest/exchange.py`` (``trade_unit``, ``min_cost``, limit
  thresholds): whole shares and a fixed per-sell charge.
* PyPortfolioOpt @a6638d2e ``pypfopt/discrete_allocation.py`` greedy whole-share
  allocation and its leftover-cash report.
* LEAN @c1c7ef32 ``Common/Orders/Fills/EquityFillModel.cs``: fills only on a real
  bar; no fill on stale data.

Costs come from ``research.auto_research.costs`` (the same rulebook as the
paper book).  Corporate actions follow the research panel: a share-count factor
multiplies held shares on its apply date, a dividend is credited as cash, and
a holding whose day is unmeasurable (suspect, unresolved, missing) is marked at
its last valid close and flagged, never revalued by guesswork.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from research.auto_research import costs as C


@dataclass(frozen=True)
class BookRules:
    capital: float = 100_000.0           # approved paper capital
    max_positions: int = 5               # MAX_OPEN_POSITIONS
    max_weight: float = 0.10             # MAX_POSITION_SIZE_PCT (of current equity)
    rebalance_every: int = 20            # sessions between decisions
    min_hold_sessions: int = 60          # a holding is not sold before this, unless untradeable
    keep_rank: int = 15                  # buffer: a holding survives while ranked within this
    slippage_bps_per_side: float = 4.0   # scenario; spreads are unmeasured
    risk_per_trade: float = 0.01         # RISK_PER_TRADE_PCT of equity at the stop
    stop_loss_pct: float | None = 0.10   # protective stop below the fill; None = no stop (research only)
    # Optional FIXED rupee cap per new position (research structures whose slot is a
    # fixed share of an account larger than this book); None keeps the equity rules.
    max_position_rupees: float | None = None


@dataclass
class _Pos:
    shares: float
    entry_session: int
    last_close: float
    cost_basis: float
    stop: float | None = None


@dataclass
class BookResult:
    nav: pd.Series
    trades: pd.DataFrame
    summary: dict = field(default_factory=dict)


def simulate_book(scores: pd.DataFrame, bars: pd.DataFrame, returns: pd.DataFrame,
                  rules: BookRules = BookRules(), *, eligible: pd.DataFrame | None = None) -> BookResult:
    """Run the executable book.

    ``scores``: date, symbol, value (known at that date's close; higher = buy).
    ``bars``: date, symbol, open, low, close (raw prices).
    ``returns``: the research panel's date, symbol, factor, dividend, status.
    ``eligible``: optional point-in-time universe (date, symbol).
    Decisions are taken on every ``rebalance_every``-th session that has scores;
    orders fill at the NEXT session's open (unfilled if that open is missing).
    """
    b = bars[["date", "symbol", "open", "low", "close"]].copy()
    b["date"] = pd.to_datetime(b["date"]).astype("datetime64[ns]")
    rr = returns[["date", "symbol", "factor", "dividend", "status"]].copy()
    rr["date"] = pd.to_datetime(rr["date"]).astype("datetime64[ns]")
    px = b.merge(rr, on=["date", "symbol"], how="left")
    sessions = [pd.Timestamp(x) for x in sorted(px["date"].unique())]   # one key type everywhere
    pos_of = {d: i for i, d in enumerate(sessions)}
    by_day = {pd.Timestamp(d): g.set_index("symbol") for d, g in px.groupby("date", sort=True)}
    sc = scores[["date", "symbol", "value"]].copy()
    sc["date"] = pd.to_datetime(sc["date"]).astype("datetime64[ns]")
    sc = sc[np.isfinite(sc["value"].astype(float))]
    if eligible is not None:
        el = eligible[["date", "symbol"]].assign(date=lambda x: pd.to_datetime(x["date"]).astype("datetime64[ns]"))
        sc = sc.merge(el.drop_duplicates(), on=["date", "symbol"], how="inner")
    score_days = [pd.Timestamp(d) for d in sorted(sc["date"].unique()) if pd.Timestamp(d) in pos_of]
    decisions = set(score_days[:: rules.rebalance_every])
    ranked = {pd.Timestamp(d): g.sort_values("value", ascending=False, kind="mergesort")["symbol"].tolist()
              for d, g in sc.groupby("date") if pd.Timestamp(d) in decisions}

    cash = rules.capital
    book: dict[str, _Pos] = {}
    pending: list[tuple[str, str]] = []           # (side, symbol) to execute at the next open
    trades, nav, flags = [], [], {"unfilled_buys": 0, "unfilled_sells": 0, "stale_marks": 0}
    slip = rules.slippage_bps_per_side / 1e4

    for i, d in enumerate(sessions):
        day = by_day.get(d)
        # 1. corporate actions effective today (before the open)
        if day is not None:
            for s, p in book.items():
                if s in day.index:
                    f = day.at[s, "factor"]
                    if pd.notna(f) and f != 1.0:
                        p.shares *= float(f)            # a split/bonus changes the count, not the value
                        p.last_close /= float(f)
                        if p.stop is not None:
                            p.stop /= float(f)
                    dv = day.at[s, "dividend"]
                    if pd.notna(dv) and dv > 0:
                        cash += p.shares * float(dv)
        # 2. execute yesterday's decisions at today's open: sells first, then buys
        equity_open = None                     # QT-07: measured AFTER the sells, at observable opens
        for side, s in [o for o in pending if o[0] == "SELL"] + [o for o in pending if o[0] == "BUY"]:
            if side == "BUY" and equity_open is None:
                def _open_mark(sym, p):
                    o2 = day.at[sym, "open"] if day is not None and sym in day.index else np.nan
                    return p.shares * (o2 if np.isfinite(o2) and o2 > 0 else p.last_close)   # stale: last close
                equity_open = cash + sum(_open_mark(sym, p) for sym, p in book.items())
            o = day.at[s, "open"] if day is not None and s in day.index else np.nan
            if not (np.isfinite(o) and o > 0):
                flags["unfilled_sells" if side == "SELL" else "unfilled_buys"] += 1
                continue
            if side == "SELL" and s in book:
                p = book.pop(s)
                fill = o * (1 - slip)
                value = p.shares * fill
                fee = C.sell_side_cost(value)
                cash += value - fee
                trades.append({"date": d, "symbol": s, "side": "SELL", "shares": p.shares, "price": fill,
                               "fees": fee, "pnl": value - fee - p.cost_basis})
            elif side == "BUY" and s not in book and len(book) < rules.max_positions:
                fill = o * (1 + slip)
                weight = rules.max_weight
                if rules.stop_loss_pct:
                    weight = min(weight, rules.risk_per_trade / rules.stop_loss_pct)   # 1% at the stop
                budget = min(weight * equity_open, cash)
                if rules.max_position_rupees is not None:
                    budget = min(budget, float(rules.max_position_rupees))
                shares = math.floor(budget / (fill * (1 + C._STT + C._STAMP_BUY + 1e-4)))
                while shares > 0 and shares * fill + C.buy_side_cost(shares * fill) > cash:
                    shares -= 1
                if shares <= 0:
                    flags["unfilled_buys"] += 1
                    continue
                value = shares * fill
                fee = C.buy_side_cost(value)
                cash -= value + fee
                stop = fill * (1 - rules.stop_loss_pct) if rules.stop_loss_pct else None
                book[s] = _Pos(float(shares), i, o, value + fee, stop)
                trades.append({"date": d, "symbol": s, "side": "BUY", "shares": float(shares), "price": fill,
                               "fees": fee, "pnl": None})
        pending = []
        # 2b. protective stops: an open at/below the stop fills at the open (gap), else at the stop
        for s in [s for s, p in book.items() if p.stop is not None]:
            if day is None or s not in day.index:
                continue
            p, o, lo = book[s], day.at[s, "open"], day.at[s, "low"]
            if not (np.isfinite(o) and np.isfinite(lo)):
                continue
            hit = o if o <= p.stop else (p.stop if lo <= p.stop else None)
            if hit is None:
                continue
            fill = hit * (1 - slip)
            value = p.shares * fill
            fee = C.sell_side_cost(value)
            cash += value - fee
            trades.append({"date": d, "symbol": s, "side": "STOP", "shares": p.shares, "price": fill,
                           "fees": fee, "pnl": value - fee - p.cost_basis, "gap": bool(o <= p.stop)})
            del book[s]
        # 3. mark at today's close (stale if unmeasurable)
        for s, p in book.items():
            c = day.at[s, "close"] if day is not None and s in day.index else np.nan
            st = day.at[s, "status"] if day is not None and s in day.index else None
            if np.isfinite(c) and c > 0 and st in ("OK", "FIRST_OBSERVATION", None):
                p.last_close = float(c)
            else:
                flags["stale_marks"] += 1
        equity = cash + sum(p.shares * p.last_close for p in book.values())
        nav.append((d, equity, cash, len(book)))
        # 4. decide at today's close, for tomorrow's open
        if d in decisions and i + 1 < len(sessions):
            order = ranked[d]
            rank = {s: k for k, s in enumerate(order)}
            keep = []
            for s, p in book.items():
                held = i - p.entry_session
                if rank.get(s, 10**9) >= rules.keep_rank and held >= rules.min_hold_sessions:
                    pending.append(("SELL", s))
                else:
                    keep.append(s)
            slots = rules.max_positions - len(keep)
            for s in order:
                if slots <= 0:
                    break
                if s not in book:
                    pending.append(("BUY", s))
                    slots -= 1

    navs = pd.DataFrame(nav, columns=["date", "equity", "cash", "positions"]).set_index("date")
    tr = pd.DataFrame(trades)
    rets = navs["equity"].pct_change().dropna()
    years = max(len(navs) / 250.0, 1e-9)
    summary = {
        "sessions": int(len(navs)), "final_equity": float(navs["equity"].iloc[-1]) if len(navs) else None,
        "cagr": float((navs["equity"].iloc[-1] / rules.capital) ** (1 / years) - 1) if len(navs) else None,
        "vol_annual": float(rets.std() * math.sqrt(250)) if len(rets) > 1 else None,
        "max_drawdown": float((navs["equity"] / navs["equity"].cummax() - 1).min()) if len(navs) else None,
        "mean_positions": float(navs["positions"].mean()) if len(navs) else None,
        "mean_cash_share": float((navs["cash"] / navs["equity"]).mean()) if len(navs) else None,
        "trades": int(len(tr)), "fees_total": float(tr["fees"].sum()) if len(tr) else 0.0,
        "fees_per_year_pct_of_capital": float(tr["fees"].sum() / rules.capital / years) if len(tr) else 0.0,
        **flags,
        "rules": rules.__dict__,
    }
    return BookResult(nav=navs, trades=tr, summary=summary)


def implementation_gap(book: BookResult, broad_daily_returns: pd.Series) -> dict:
    """Executable book vs the broad research portfolio it was meant to express."""
    e = book.nav["equity"].pct_change().dropna()
    j = pd.concat([e.rename("book"), broad_daily_returns.rename("broad")], axis=1, sort=True).dropna()
    if len(j) < 2:
        return {"sessions": int(len(j))}
    diff = j["book"] - j["broad"]
    return {"sessions": int(len(j)),
            "book_annual": float(j["book"].mean() * 250), "broad_annual": float(j["broad"].mean() * 250),
            "shortfall_annual": float(-diff.mean() * 250),
            "tracking_error_annual": float(diff.std() * math.sqrt(250)),
            "correlation": float(j.corr().iloc[0, 1])}
