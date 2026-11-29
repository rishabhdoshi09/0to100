"""The executable ₹1-lakh book: whole shares, limits, next-open fills, stops, actions, costs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research import execution_sim as es
from research.auto_research import costs as C


def _market(T=30, symbols=("A", "B", "C", "D", "E", "F", "G"), price=100.0):
    dates = pd.bdate_range("2023-01-02", periods=T)
    bars, rets = [], []
    for s in symbols:
        for d in dates:
            bars.append((d, s, price, price * 0.99, price))
            rets.append((d, s, 1.0, 0.0, "OK"))
    return (pd.DataFrame(bars, columns=["date", "symbol", "open", "low", "close"]),
            pd.DataFrame(rets, columns=["date", "symbol", "factor", "dividend", "status"]), dates)


def _scores(dates, order):
    return pd.DataFrame([(d, s, float(len(order) - k)) for d in dates for k, s in enumerate(order)],
                        columns=["date", "symbol", "value"])


def test_buys_top_k_whole_shares_at_the_next_open_within_limits():
    bars, rets, dates = _market()
    rules = es.BookRules(rebalance_every=100, slippage_bps_per_side=0.0)
    out = es.simulate_book(_scores(dates, list("ABCDEFG")), bars, rets, rules)
    buys = out.trades[out.trades.side == "BUY"]
    assert list(buys.symbol) == list("ABCDE") and (buys.date == dates[1]).all()      # decided d0, filled d1 open
    # 10% of ₹1,00,000 at ₹100 incl. buy-side charges -> 99 whole shares, never fractional
    assert (buys.shares == 99).all()
    assert buys.fees.iloc[0] == pytest.approx(C.buy_side_cost(9_900))
    assert out.summary["mean_positions"] <= 5
    # ≤ 50% deployed: about half the account stays in cash under 5 x 10%
    assert out.summary["mean_cash_share"] > 0.49


def test_buffer_and_minimum_hold_limit_turnover():
    bars, rets, dates = _market(T=80)
    churn = pd.concat([_scores(dates[k:k + 1], list("ABCDEFG") if k % 2 else list("BACDEFG"))   # top-2 swap
                       for k in range(len(dates))])
    rules = es.BookRules(rebalance_every=5, min_hold_sessions=40, keep_rank=6, stop_loss_pct=None)
    out = es.simulate_book(churn, bars, rets, rules)
    sells = out.trades[out.trades.side == "SELL"]
    assert len(sells) == 0                      # rank wiggles inside the buffer never trade
    leave = pd.concat([_scores(dates[k:k + 1], list("ABCDEFG") if k < 30 else list("FGBCDEA"))
                       for k in range(len(dates))])
    out2 = es.simulate_book(leave, bars, rets, rules)
    sold = out2.trades[out2.trades.side == "SELL"]
    assert list(sold.symbol) == ["A"]           # A falls outside the buffer: sold only after the 40-session hold
    assert (sold.date.iloc[0] - out2.trades.date.iloc[0]).days >= 40


def test_gap_through_the_stop_fills_at_the_open_not_the_stop():
    bars, rets, dates = _market()
    i = bars.index[(bars.symbol == "A") & (bars.date == dates[5])]
    bars.loc[i, ["open", "low", "close"]] = [80.0, 79.0, 81.0]                        # opens 20% down
    j = bars.index[(bars.symbol == "B") & (bars.date == dates[6])]
    bars.loc[j, ["open", "low", "close"]] = [99.0, 85.0, 95.0]                        # trades through intraday
    out = es.simulate_book(_scores(dates, list("ABCDEFG")), bars, rets,
                           es.BookRules(rebalance_every=100, slippage_bps_per_side=0.0))
    stops = out.trades[out.trades.side == "STOP"].set_index("symbol")
    assert stops.loc["A", "price"] == pytest.approx(80.0) and bool(stops.loc["A", "gap"])
    assert stops.loc["B", "price"] == pytest.approx(90.0) and not bool(stops.loc["B", "gap"])
    loss = -stops.loc["A", "pnl"] / out.summary["rules"]["capital"]
    assert loss > 0.01                          # a gap makes the realised loss exceed the planned 1%


def test_split_and_dividend_keep_value_and_credit_cash():
    bars, rets, dates = _market(T=12)
    k = (bars.symbol == "A") & (bars.date >= dates[4])
    bars.loc[k, ["open", "low", "close"]] = bars.loc[k, ["open", "low", "close"]] / 2           # 1:1 bonus
    rets.loc[(rets.symbol == "A") & (rets.date == dates[4]), "factor"] = 2.0
    rets.loc[(rets.symbol == "B") & (rets.date == dates[6]), "dividend"] = 5.0
    out = es.simulate_book(_scores(dates, list("ABCDEFG")), bars, rets,
                           es.BookRules(rebalance_every=100, slippage_bps_per_side=0.0))
    assert out.trades[out.trades.side == "STOP"].empty                              # the split is not a stop-out
    eq = out.nav["equity"]
    assert eq.loc[dates[4]] == pytest.approx(eq.loc[dates[3]])                        # value unchanged by the split
    assert eq.loc[dates[6]] - eq.loc[dates[5]] == pytest.approx(99 * 5.0)             # dividend credited as cash


def test_missing_open_leaves_the_order_unfilled_and_cash_idle():
    bars, rets, dates = _market(T=10)
    bars = bars[~((bars.symbol == "C") & (bars.date == dates[1]))]
    out = es.simulate_book(_scores(dates, list("ABCDEFG")), bars, rets, es.BookRules(rebalance_every=100))
    assert "C" not in set(out.trades.symbol) and out.summary["unfilled_buys"] == 1


def test_implementation_gap_reports_shortfall_and_tracking():
    bars, rets, dates = _market(T=40)
    out = es.simulate_book(_scores(dates, list("ABCDEFG")), bars, rets, es.BookRules(rebalance_every=100))
    broad = pd.Series(0.0005, index=dates)
    gap = es.implementation_gap(out, broad)
    assert gap["sessions"] == 39 and gap["shortfall_annual"] > 0


def test_review_replacement_uses_equity_after_gap_sale():
    bars, returns, days = _market(T=3, symbols=("A", "B"))
    scores = pd.concat([_scores(days[:1], ["A", "B"]), _scores(days[1:2], ["B", "A"])])
    bars.loc[(bars.date == days[2]) & (bars.symbol == "A"), ["open", "low", "close"]] = [50, 49, 50]
    rules = es.BookRules(max_positions=1, rebalance_every=1, min_hold_sessions=0, keep_rank=1,
                         slippage_bps_per_side=0, stop_loss_pct=None)
    result = es.simulate_book(scores, bars, returns, rules)
    sell, buy = result.trades[result.trades.date == days[2]].itertuples(index=False)
    assert sell.side == "SELL" and buy.side == "BUY"
    equity = result.nav.loc[days[1], "cash"] + sell.shares * sell.price - sell.fees
    assert buy.shares * buy.price <= 0.10 * equity
