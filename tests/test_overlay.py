"""Fixed-slot accounting: isolated controls (synthetic only; no market outcomes)."""
import numpy as np
import pandas as pd
import pytest

from research.events import overlay as ov


def _m(n, syms, v=0.0):
    idx = pd.bdate_range("2023-01-02", periods=n)
    return idx, pd.DataFrame(v, index=idx, columns=syms), pd.DataFrame("OK", index=idx, columns=syms).astype(object)


def _pos(rows):
    return pd.DataFrame(rows, columns=["Index_id", "symbol", "k_entry", "k_exit"])


def test_flat_world_loses_exactly_the_round_trip_fees():
    idx, z, s = _m(10, ["A"])
    cs, cf, w = 0.0030, 0.0005, 0.10
    out = ov.funding_overlay(_pos([(0, "A", 2, 5)]), z, z, z, s, np.zeros(10), np.zeros(10), np.zeros(10),
                             slot_weight=w, max_slots=10, cost_stock={0: cs}, cost_fund=cf)
    entry = w * (cf + (1 - cf) * cs)
    slot = w - entry
    exit_ = slot * cs + slot * (1 - cs) * cf
    assert (1 + out["excess"]).prod() - 1 == pytest.approx(-(entry + exit_), rel=1e-9)
    assert out["slots"].tolist()[2:5] == [1, 1, 1] and out["slots"].iloc[5] == 0


def test_slot_capturing_a_stock_move_earns_its_weight_and_nothing_is_reequalised():
    idx, z, s = _m(6, ["A", "B"])
    intra = z.copy()
    intra.loc[idx[2], "A"] = 0.10
    out = ov.funding_overlay(_pos([(0, "A", 1, 4), (1, "B", 1, 4)]), z, intra, z, s, np.zeros(6), np.zeros(6),
                             np.zeros(6), slot_weight=0.10, max_slots=10, cost_stock={}, cost_fund=0.0)
    assert out.loc[idx[2], "excess"] == pytest.approx(0.10 * 0.10)
    assert out["cost"].sum() == 0


def test_stock_identical_to_funding_has_zero_excess_through_gaps_and_dividends():
    idx, z, s = _m(5, ["A"])
    pg, it, dy = z.copy(), z.copy(), z.copy()
    pg.iloc[2, 0], it.iloc[2, 0], dy.iloc[2, 0] = -0.20, 0.25, 0.20    # ex-dividend day
    out = ov.funding_overlay(_pos([(0, "A", 1, 4)]), pg, it, dy, s, pg["A"].to_numpy(), it["A"].to_numpy(),
                             dy["A"].to_numpy(), slot_weight=0.5, max_slots=1, cost_stock={}, cost_fund=0.0)
    assert np.allclose(out["excess"], 0.0) and out.loc[idx[2], "fund"] == pytest.approx(0.20)


def test_capacity_is_enforced_and_counted():
    idx, z, s = _m(5, ["A", "B", "C"])
    out = ov.funding_overlay(_pos([(0, "A", 1, 3), (1, "B", 1, 3), (2, "C", 1, 3)]), z, z, z, s, np.zeros(5),
                             np.zeros(5), np.zeros(5), slot_weight=0.3, max_slots=2, cost_stock={}, cost_fund=0.0)
    assert out.attrs["skipped"]["capacity"] == 1 and out["slots"].max() == 2


def test_frozen_slot_keeps_its_mark_and_book_never_reequalises():
    idx, z, s = _m(6, ["A", "B"])
    pg, it = z.copy(), z.copy()
    pg.loc[idx[2], "A"], s.loc[idx[2], "A"] = np.nan, "UNRESOLVED_ACTION"
    it.loc[idx[3]:, "A"] = 0.5                                       # would be gains if not frozen
    it.loc[idx[3], "B"] = 0.10
    book = ov.slot_book(_pos([(0, "A", 1, 5), (1, "B", 1, 5)]), pg, it, z, s)
    assert book.loc[idx[3], "ret"] == pytest.approx(0.10 / 2)       # A frozen at 1.0, B 1.0 -> 1.1


def test_control_slots_use_supplied_basket_returns():
    idx, z, s = _m(4, ["A"])
    book = ov.slot_book(_pos([(0, "A", 1, 3)]), z, z, z, s, control_returns={0: np.array([0, 0.01, 0.02, 0.0])})
    assert book["ret"].round(6).tolist() == [0.0, 0.01, 0.02, 0.0]
