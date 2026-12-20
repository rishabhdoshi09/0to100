"""Offline comparison of admission orders on frozen daily bars. Never writes to a book."""
import numpy as np
import pandas as pd

from .outcomes import HORIZON, NAME_CAP, RISK_BUDGET


def replay(picks, calendar, *, priority="rank", max_open=10, per_day=5, funded=False):
    """Return admission counts and realized net rupees on the supplied common window.

    Daily bars give no intraday order. Treat triggers as simultaneous and
    release an occupied slot only on the session following the recorded exit.
    """
    if priority not in ("rank", "source") or not (1 <= max_open <= 10 and 1 <= per_day <= 5):
        raise ValueError("Invalid admission policy")
    days = pd.DatetimeIndex(calendar)
    if (days.empty or days.hasnans or not days.is_unique or not days.is_monotonic_increasing
            or days.tz is not None or not days.equals(days.normalize()) or days[-1] >= pd.Timestamp("2025-11-01")):
        raise ValueError("Need ordered, unique discovery sessions")
    if (picks.duplicated(["date", "symbol"]).any() or not picks.date.isin(days).all()
            or not picks.bs_filled.isin([0, 1]).all()):
        raise ValueError("Invalid selection or incomplete calendar")
    events = []
    for order, row in enumerate(picks.itertuples(index=False)):
        if not row.bs_filled:
            continue
        f, e = row.bs_fill_off, row.bs_exit_off
        if not (0 <= f <= e < HORIZON and f == int(f) and e == int(e)):
            raise ValueError("Invalid offsets")
        origin = days.get_loc(row.date)
        if origin + 1 + e >= len(days):
            raise ValueError("Calendar ends before settlement")
        if (not isinstance(row.symbol, str) or not row.symbol.strip() or not np.isfinite(row.bs_y)
                or not 0 < row.bs_capital <= NAME_CAP + 1e-6 or not 1 <= row.admission_rank <= 5):
            raise ValueError("Invalid position or rank")
        key = (row.admission_rank, origin, row.symbol) if priority == "rank" else (origin, order)
        events.append((origin + 1 + int(f), key, origin + 1 + int(e), row))
    events.sort(key=lambda x: x[:2])
    if funded:
        return _funded(events, days, len(picks), max_open, per_day)
    active = {}
    accepted, reasons = [], {"name_open": [], "book_full": [], "daily_limit": []}
    realized = pd.Series(0., index=days)
    last, count, peak, daily_peak = -1, 0, 0, 0
    for day, _, end, row in events:
        symbol, net = row.symbol, row.bs_y
        if day != last:
            active = {s: t for s, t in active.items() if t >= day}
            last, count = day, 0
        if symbol in active:
            reasons["name_open"].append(net)
        elif len(active) >= max_open:
            reasons["book_full"].append(net)
        elif count >= per_day:
            reasons["daily_limit"].append(net)
        else:
            active[symbol] = end
            accepted.append(net)
            count += 1
            peak, daily_peak = max(peak, len(active)), max(daily_peak, count)
            realized.iat[end] += net * RISK_BUDGET
    curve = realized.cumsum()
    def summary(values):
        return {"count": len(values), "net_r_mean": float(np.mean(values)) if values else None}
    return {"admitted": summary(accepted), "rejected": {k: summary(v) for k, v in reasons.items()},
            "unfilled": len(picks) - len(events), "peak_open": peak, "peak_daily": daily_peak,
            "net_rupees": float(curve.iloc[-1]), "realized_drawdown_rupees": float((curve.cummax() - curve).max())}, realized


def _funded(events, days, slots, max_open, per_day):
    """Long cash equities. Reserve full round-trip costs, release capital after close.

    Equity is based on realized results. No gains from open trades are spendable.
    Original outcomes include proportional costs, so only scale the original net once.
    """
    from collections import defaultdict
    from math import floor, isfinite
    from core.costs import round_trip_cost_pct

    fee = round_trip_cost_pct("CNC") / 100
    if not isfinite(fee) or fee <= 0:
        raise ValueError("Funded comparison requires positive CNC costs")
    initial = equity = low_cash = 10_000_000.
    active, by_day = {}, defaultdict(list)
    for day, _, end, row in events:
        by_day[day].append((end, row))
    rejected = dict.fromkeys(["name_open", "book_full", "daily_limit", "cash", "risk", "name_cap"], 0)
    peak = daily_peak = admitted = reduced = 0
    pnl = pd.Series(0., index=days)
    gross = charges = turnover = 0.
    for i in range(len(days)):
        today = 0
        for end, r in by_day[i]:
            price, stop = r.bs_fill, r.stop
            if not (0 < stop < price and isfinite(price) and isfinite(r.bs_exit) and r.bs_exit >= 0):
                raise ValueError("Invalid price or stop in funded book")
            if r.symbol in active:
                rejected["name_open"] += 1
                continue
            if len(active) >= max_open or today >= per_day:
                rejected["book_full" if len(active) >= max_open else "daily_limit"] += 1
                continue
            free = equity - sum(x[1] for x in active.values())
            open_risk = sum(x[2] for x in active.values())
            unit_risk = price - stop + price * fee
            limits = {"cash": free / (price * (1 + fee)),
                      "risk": min(RISK_BUDGET, equity * .005, equity * .05 - open_risk) / unit_risk,
                      "name_cap": min(NAME_CAP, equity * .1, r.bs_capital) / price}
            reason = min(limits, key=limits.get)
            qty = floor(limits[reason])
            if qty < 1:
                rejected[reason] += 1
                continue
            principal = price * qty
            reserved = principal * (1 + fee)
            low_cash = min(low_cash, free - reserved)
            reduced += int(qty < floor(r.bs_capital / price))
            active[r.symbol] = (end, reserved, unit_risk * qty, r, principal)
            today += 1
            admitted += 1
            peak, daily_peak = max(peak, len(active)), max(daily_peak, today)
        for symbol, (end, _, _, r, principal) in list(active.items()):
            if end != i:
                continue
            net = r.bs_y * RISK_BUDGET * principal / r.bs_capital
            raw = principal * (r.bs_exit / r.bs_fill - 1)
            if not np.isclose(raw - principal * fee, net, rtol=1e-6, atol=.05):
                raise ValueError("Frozen P&L differs from configured CNC costs or fill prices")
            pnl.iat[i] += net
            gross += raw
            charges += principal * fee
            turnover += 2 * principal + raw
            del active[symbol]
        equity += pnl.iat[i]
    if active or min(equity, low_cash) < -.00001 or not np.isclose(gross - charges, pnl.sum(), atol=.05):
        raise ValueError("Funded book failed settlement reconciliation")
    curve = initial + pnl.cumsum()
    return {"starting_rupees": initial, "ending_rupees": float(equity), "min_free_cash_rupees": float(low_cash),
            "min_realized_equity_rupees": float(curve.min()), "net_rupees": float(pnl.sum()),
            "gross_rupees": float(gross), "round_trip_cost_pct": fee * 100, "cost_rupees": float(charges),
            "two_way_turnover_rupees": float(turnover), "peak_open": peak, "peak_daily": daily_peak,
            "realized_drawdown_rupees": float((curve.cummax() - curve).max()),
            "admitted": admitted, "downsized": reduced, "rejected": rejected, "unfilled": slots - len(events)}, pnl
