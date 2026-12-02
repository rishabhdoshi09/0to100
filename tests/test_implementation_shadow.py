"""Implementation shadow: same rankings, different rules; exact cost and turnover behaviour."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.prospective import implementation_shadow as I

NAMES = [f"N{i}" for i in range(20)]


def _R(n=121, shuffle=False, edge=0.0, seed=0):
    rng = np.random.default_rng(seed)
    sessions = list(pd.bdate_range("2027-01-04", periods=n))
    ranked = {}
    for s in sessions:
        order = list(NAMES)
        if shuffle:
            rng.shuffle(order)
        ranked[s] = order
    ret = pd.DataFrame(0.0, index=sessions, columns=NAMES)
    ret[NAMES[:5]] += edge
    return I.Rankings(sessions, ranked, ret, ret.copy())


def test_stable_rankings_cost_the_same_under_every_rule():
    """Review L1: on a CONSTANT ranking any real implementation holds the same 5 names throughout. Retained names
    are carried, never sold and re-bought (FIXED_H and TRANCHES used to pay 15 trades, overstating buffering)."""
    R = _R()
    runs = {v: I.run(R, v, h=60) for v in I.VARIANTS}
    assert {v: r["trades"] for v, r in runs.items()} == {v: 5 for v in I.VARIANTS}
    costs = {round(r["costs_pct_of_sleeve"], 12) for r in runs.values()}
    assert len(costs) == 1


def test_a_rank_driven_sale_executes_at_the_next_open_and_carries_the_overnight_gap():
    """Review M6: the ranking of day t is formed from day-t closes, so a sale it decides executes at the t+1 open;
    the close(t) -> open(t+1) gap of the sold name belongs to the book (it was silently dropped before)."""
    sessions = list(pd.bdate_range("2027-01-04", periods=121))
    ranked = {s: list(NAMES) for s in sessions}
    t = 30
    for s in sessions[t:]:
        ranked[s] = NAMES[1:] + NAMES[:1]                 # N0 leaves the top 10 on day t
    for gap in (0.10, -0.10):
        ret = pd.DataFrame(0.0, index=sessions, columns=NAMES)
        ent = ret.copy()
        ret.loc[sessions[t + 1], "N0"] = gap              # close(t) -> close(t+1) is all overnight
        b = I.run(I.Rankings(sessions, ranked, ret, ent), "BUFFERED", buffer=10)
        assert b["trades"] == 5 + 2                       # sell N0, buy its replacement
        assert b["sleeve_net_return"] == pytest.approx(gap / 5 - b["costs_pct_of_sleeve"], abs=1e-12)


def test_tranches_are_fully_invested_and_open_books_pay_their_exit():
    """Review L2: TRANCHES fills every sleeve at the first ranking (it used to sit partly in cash for 2h/3
    sessions while its P&L was divided by the full sleeve), and the open book is valued net of its exit cost."""
    R = _R(edge=0.002)
    tr, fixed = I.run(R, "TRANCHES", h=60, tranches=3), I.run(R, "FIXED_H", h=60)
    assert tr["sleeve_net_return"] == pytest.approx(fixed["sleeve_net_return"], abs=1e-12)
    flat = I.run(_R(), "FIXED_H", h=60)
    # entry + exit of the book: exactly one round trip per slot (the "round_trip" field is rounded to 5 places)
    assert flat["costs_pct_of_sleeve"] == pytest.approx(I.round_trip_cost(10_000.0), rel=1e-12)
    assert flat["open_book_exit_cost_pct_of_sleeve"] > 0


def test_shuffled_rankings_buffering_and_dropout_cut_turnover():
    R = _R(shuffle=True)
    churn = I.run(R, "BUFFERED", buffer=5)                               # buffer = k: sells whatever leaves the top 5
    buf = I.run(R, "BUFFERED", buffer=10)
    td = I.run(R, "TOPK_DROPOUT", every=20, n_drop=1)
    assert buf["turnover_per_year"] < churn["turnover_per_year"]
    assert td["trades"] <= 5 + 2 * (121 // 20 + 1)                       # at most one swap per rebalance


def test_larger_slots_cost_less_per_rupee():
    R = _R()
    small, large = I.run(R, "FIXED_H", slot=10_000), I.run(R, "FIXED_H", slot=50_000)
    assert large["costs_pct_of_sleeve"] < small["costs_pct_of_sleeve"] and large["round_trip"] < small["round_trip"]


def test_tranches_stagger_entries_and_an_edge_shows_net_of_costs():
    R = _R(edge=0.002)
    tr = I.run(R, "TRANCHES", h=60, tranches=3)
    fixed = I.run(R, "FIXED_H", h=60)
    assert tr["sleeve_net_return"] > 0 and fixed["sleeve_net_return"] > 0
    flat = I.run(_R(), "FIXED_H", h=60)
    assert flat["sleeve_net_return"] == pytest.approx(-flat["costs_pct_of_sleeve"], abs=1e-9)
