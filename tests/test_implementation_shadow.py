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


def test_stable_rankings_buffered_never_churns_and_fixed_rolls_each_horizon():
    R = _R()
    fixed = I.run(R, "FIXED_H", h=60)
    buf = I.run(R, "BUFFERED")
    assert buf["trades"] == 5 and fixed["trades"] == 5 + 5 + 5            # buy, roll at 60 (sell 5 + buy 5)
    assert buf["costs_pct_of_sleeve"] < fixed["costs_pct_of_sleeve"]
    td = I.run(R, "TOPK_DROPOUT", every=20, n_drop=1)
    assert td["trades"] == 5                                              # holdings are the best: nothing sold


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
