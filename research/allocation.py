"""Non-predictive allocation-structure assessment: a passive core plus a limited active sleeve.

No signal is involved. The active sleeve trades RANDOM scores through
``research.execution_sim`` under the approved per-trade limits, so what is
measured is the STRUCTURE: cash drag, costs, tracking error and the skill an
active sleeve would need just to keep up with the core.

Slots stay those of the approved limits on the ₹1 lakh account: ₹10,000 per
name and ₹1,000 risk per trade. A sleeve of capital C therefore runs with
``max_weight = 10,000 / C`` and ``risk_per_trade = 1,000 / C``.

Some structures assessed here (any core above 10% in one ETF) are NOT allowed
under the current limits. The ETF counts as one name capped at 10%
(``risk/position_sizer.py``, ``risk/portfolio_risk.py``). They are shown so
that the owner can decide; nothing here changes a limit.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from research import execution_sim as es

ACCOUNT = 100_000.0
SLOT = 10_000.0
RISK_RS = 1_000.0
ONE_WAY_COST_CORE = 0.0010 + 0.0004     # STT-like 0.1% + 4 bp slippage; ETF STT is unverified (stated)


def sleeve_rules(sleeve_capital: float, n_positions: int, base: es.BookRules | None = None) -> es.BookRules:
    """Rules for an active sleeve whose slots stay ₹10k and ₹1k risk at the stop.

    The caps are FIXED rupees at execution (``max_position_rupees``), not ratios
    of the sleeve's own equity, which would let slots drift as the sleeve gains
    or loses (review QT-C5-10). At a 10% stop, ₹1k risk also gives ₹10k.
    """
    if sleeve_capital <= 0:
        raise ValueError("sleeve capital must be positive")
    b = base or es.BookRules()
    stop = b.stop_loss_pct or 1.0
    cap = min(SLOT, RISK_RS / stop)
    return replace(b, capital=float(sleeve_capital), max_positions=int(n_positions),
                   max_weight=1.0, risk_per_trade=stop, max_position_rupees=cap)


def core_nav(daily_index_total_return: pd.Series, capital: float, td_per_year: float) -> pd.Series:
    """Buy-and-hold core: index total return less the ETF's measured tracking difference.

    A one-way entry cost is charged on day one. No exit is charged (held
    throughout). A NaN index day contributes 0 and is counted by the caller.
    """
    r = daily_index_total_return.fillna(0.0) - td_per_year / 252.0
    nav = capital * (1 - ONE_WAY_COST_CORE) * (1 + r).cumprod()
    return nav


def composite(core: pd.Series | None, active: pd.Series | None, cash: float, index: pd.Index) -> pd.Series:
    """Account NAV = core NAV + active-sleeve NAV + idle cash (earning nothing; stated)."""
    total = pd.Series(float(cash), index=index)
    for part in (core, active):
        if part is not None:
            total = total + part.reindex(index).ffill().fillna(part.iloc[0] if len(part) else 0.0)
    return total


def metrics(nav: pd.Series, benchmark_daily: pd.Series | None = None) -> dict:
    r = nav.pct_change().dropna()
    years = len(r) / 252.0
    out = {"cagr": float((nav.iloc[-1] / nav.iloc[0]) ** (1 / years) - 1) if years > 0 else np.nan,
           "vol_annual": float(r.std() * np.sqrt(252)),
           "max_drawdown": float((nav / nav.cummax() - 1).min())}
    if benchmark_daily is not None:
        b = benchmark_daily.reindex(r.index).fillna(0.0)
        d = r - b
        out["excess_annual"] = float(d.mean() * 252)
        out["tracking_error_annual"] = float(d.std() * np.sqrt(252))
        # Each leg compounded on its own per calendar year, then compared
        # (compounding the daily DIFFERENCES can reverse the verdict: QT-C5-10).
        own = (1 + r).groupby(r.index.year).prod()
        bench = (1 + b).groupby(b.index.year).prod()
        out["share_of_years_behind_benchmark"] = float((own < bench).mean())
    return out


def downside_and_utilisation(nav: pd.Series, invested: pd.Series | None = None,
                             benchmarks: dict[str, pd.Series] | None = None) -> dict:
    """Downside risk, capital utilisation and benchmark sensitivity of one account NAV.

    * worst rolling 252-session return, and the 5% CVaR of daily returns;
    * mean invested share (``invested`` = rupees in positions, core included);
    * for each benchmark (daily returns): annual excess, tracking error and the
      share of calendar years behind, so that no single benchmark or the
      2015-2025 rising market is the only yardstick.
    """
    r = nav.pct_change().dropna()
    roll = (nav / nav.shift(252) - 1).dropna()
    q = r.quantile(0.05) if len(r) else np.nan
    out = {"worst_12m_return": float(roll.min()) if len(roll) else None,
           "cvar_5pct_daily": float(r[r <= q].mean()) if len(r) else None,
           "max_drawdown": float((nav / nav.cummax() - 1).min())}
    if invested is not None:
        inv = (invested.reindex(nav.index).ffill().fillna(0.0) / nav).clip(lower=0)
        out["mean_invested_share"] = float(inv.mean())
    for name, bench in (benchmarks or {}).items():
        m = metrics(nav, bench)
        out[f"vs_{name}"] = {k: m[k] for k in ("excess_annual", "tracking_error_annual", "share_of_years_behind_benchmark")}
    return out
