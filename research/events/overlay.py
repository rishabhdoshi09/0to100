"""Fixed-slot event accounting: no re-equalisation of holdings.

Two uses, kept separate on purpose:

* :func:`slot_book` — the INFORMATION view.  Every slot keeps its own value
  from its entry open to its scheduled exit close; the book's daily return is the
  start-of-day value-weighted mean of its slots.  Comparing an event book with a
  matched-control book that has identical slot timing isolates what the event
  adds over comparable stocks.  Gross of costs.
* :func:`funding_overlay` — the ECONOMICS view.  Capital sits in a funding
  asset (an investable index or the registered basket).  Each event sells one
  slot (fixed fraction of current NAV) of the funding asset at the open and buys
  the stock; at the scheduled exit close the stock is sold and the funding asset
  rebought.  Fees on both legs, capacity enforced, nothing re-equalised.  The
  daily excess is the book's return minus the funding asset's own return.

Position fields: ``Index_id``, ``symbol`` (or ``returns`` for a synthetic
control), ``k_entry``, ``k_exit``, optional ``k_break``, ``exit_at_mark``.
Stock legs follow the panel conventions: price-only overnight gap ``PG`` (share
factor included), intraday ``ID``, cash dividend ``DY`` on prior-close value at
the close; a withheld status (or issuer break) freezes a slot at its mark; a
market-wide missing session contributes nothing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MARKET_GAP = "NONADJACENT_SESSION"


def _legs(PG, ID, DY, S, j, t):
    """(gap, intraday, dividend, freeze?) for column j on row t; unknown legs are 0."""
    g, i, d, st = PG[t, j], ID[t, j], DY[t, j], S[t, j]
    freeze = (not np.isfinite(g)) and isinstance(st, str) and st not in ("OK", MARKET_GAP)
    return (g if np.isfinite(g) else 0.0, i if np.isfinite(i) else 0.0,
            d if np.isfinite(d) else 0.0, freeze)


def slot_book(positions, PG, ID, DY, S, *, control_returns=None):
    """Daily start-of-day value-weighted book return of independent slots (gross).

    ``control_returns``: optional {Index_id: array of daily returns aligned to the
    panel rows} used instead of stock legs (a matched-control basket slot); index
    ``k`` of the array is the return earned on panel row ``k`` (the entry-row value
    must already be the open-to-close return).
    """
    T = PG.shape[0]
    cols = {s: j for j, s in enumerate(PG.columns)}
    PGv, IDv, DYv, Sv = (x.to_numpy() for x in (PG, ID, DY, S))
    starts: dict[int, list] = {}
    for p in positions.itertuples(index=False):
        if int(p.k_entry) < T:
            starts.setdefault(int(p.k_entry), []).append(p)
    live: dict[int, dict] = {}
    out_ret, out_n = np.zeros(T), np.zeros(T, dtype=int)
    for t in range(T):
        for p in starts.get(t, []):
            j = cols.get(getattr(p, "symbol", None))
            if control_returns is None and j is None:
                continue
            live[int(p.Index_id)] = {"v": 1.0, "j": j, "k0": t, "exit": int(p.k_exit),
                                     "brk": int(getattr(p, "k_break", T) if pd.notna(getattr(p, "k_break", T)) else T),
                                     "mark": bool(getattr(p, "exit_at_mark", False)), "frozen": False}
        if not live:
            continue
        start_val, end_val = 0.0, 0.0
        for pid, h in list(live.items()):
            v0 = h["v"]
            start_val += v0
            if control_returns is not None:
                r = control_returns[pid][t]
                h["v"] = v0 * (1 + (r if np.isfinite(r) else 0.0))
            elif not h["frozen"] and not (h["mark"] and t == h["exit"]):
                if t >= h["brk"]:
                    h["frozen"] = True
                else:
                    g, i, d, frz = _legs(PGv, IDv, DYv, Sv, h["j"], t)
                    if frz:
                        h["frozen"] = True
                    elif t == h["k0"]:
                        h["v"] = v0 * (1 + i)                   # bought at the open
                    else:
                        h["v"] = v0 * (1 + g) * (1 + i) + v0 * d
            end_val += h["v"]
            if t >= h["exit"]:
                del live[pid]
        out_ret[t] = end_val / start_val - 1 if start_val > 0 else 0.0
        out_n[t] = len(live)
    return pd.DataFrame({"ret": out_ret, "n": out_n}, index=PG.index)


def funding_overlay(positions, PG, ID, DY, S, fund_gap, fund_intra, fund_div, *, slot_weight, max_slots,
                    cost_stock, cost_fund, open_ok=None, close_ok=None):
    """Daily NAV of the funding asset plus fixed slots; returns excess over the funding asset.

    ``fund_gap``/``fund_intra``/``fund_div``: the funding asset's overnight, intraday
    and dividend legs per row (its own close-to-close return is
    (1+gap)(1+intra)-1+div).  ``cost_stock``: {Index_id: one-way fraction}.
    A slot is opened only if a slot is free and the funding asset can pay for it.
    """
    T = PG.shape[0]
    cols = {s: j for j, s in enumerate(PG.columns)}
    PGv, IDv, DYv, Sv = (x.to_numpy() for x in (PG, ID, DY, S))
    OOK = open_ok.to_numpy() if open_ok is not None else np.isfinite(IDv)
    COK = close_ok.to_numpy() if close_ok is not None else np.isfinite(IDv)
    fg, fi, fd = (np.nan_to_num(np.asarray(x, dtype=float)) for x in (fund_gap, fund_intra, fund_div))
    starts: dict[int, list] = {}
    for p in positions.itertuples(index=False):
        if int(p.k_entry) < T and p.symbol in cols:
            starts.setdefault(int(p.k_entry), []).append(p)
    F, held = 1.0, {}
    rows, skipped = [], {"capacity": 0, "funding": 0, "untradeable_open": 0}
    for t in range(T):
        nav0 = F + sum(h["v"] for h in held.values())
        F_prev = F                                                 # units held at the ex-date open
        prior = {pid: h["v"] for pid, h in held.items()}
        fee = 0.0
        F *= 1 + fg[t]
        for h in held.values():                                    # overnight
            if h["frozen"] or (h["mark"] and t == h["exit"]):
                continue
            if t >= h["brk"]:
                h["frozen"] = True
                continue
            g, _, _, frz = _legs(PGv, IDv, DYv, Sv, h["j"], t)
            if frz:
                h["frozen"] = True
            else:
                h["v"] *= 1 + g
        nav_open = F + sum(h["v"] for h in held.values())
        for p in starts.get(t, []):                                # open: fund new slots
            j = cols[p.symbol]
            if len(held) >= max_slots:
                skipped["capacity"] += 1
                continue
            if not OOK[t, j]:
                skipped["untradeable_open"] += 1
                continue
            A = slot_weight * nav_open
            if A > F:
                skipped["funding"] += 1
                continue
            cs = cost_stock.get(int(p.Index_id), 0.0)
            F -= A
            f = A * cost_fund + A * (1 - cost_fund) * cs
            fee += f
            held[int(p.Index_id)] = {"v": A - f, "j": j, "exit": int(p.k_exit), "cs": cs,
                                     "brk": int(getattr(p, "k_break", T) if pd.notna(getattr(p, "k_break", T)) else T),
                                     "mark": bool(getattr(p, "exit_at_mark", False)), "frozen": False}
        F *= 1 + fi[t]                                             # intraday
        for h in held.values():
            if not h["frozen"] and not (h["mark"] and t == h["exit"]):
                _, i, _, _ = _legs(PGv, IDv, DYv, Sv, h["j"], t)
                h["v"] *= 1 + i
        for pid, base in prior.items():                            # close: stock dividends
            h = held.get(pid)
            if h and not h["frozen"] and not (h["mark"] and t == h["exit"]):
                _, _, d, _ = _legs(PGv, IDv, DYv, Sv, h["j"], t)
                h["v"] += base * d
        for pid in [pid for pid, h in held.items() if h["exit"] <= t]:   # close: scheduled exits
            h = held.pop(pid)
            proceeds = h["v"] * (1 - h["cs"])
            f = h["v"] * h["cs"] + proceeds * cost_fund
            fee += f
            F += proceeds * (1 - cost_fund)
        F += F_prev * fd[t]                                        # funding cash dividend on prior-close units
        nav1 = F + sum(h["v"] for h in held.values())
        fund_ret = (1 + fg[t]) * (1 + fi[t]) - 1 + fd[t]
        book_ret = nav1 / nav0 - 1
        rows.append({"book": book_ret, "fund": fund_ret, "excess": book_ret - fund_ret, "slots": len(held),
                     "cost": fee / nav0})
        if nav1 <= 0:
            break
    out = pd.DataFrame(rows, index=PG.index[:len(rows)])
    out.attrs["skipped"] = skipped
    return out
