"""product.trade_contract: one versioned contract per strategy, settled by a pure function. Synthetic bars only."""
import ast
import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from product import trade_contract as TC
from product.adaptive.service import settle_plan

PLAN = (100.0, 95.0, 110.0)


def bars(rows):
    """rows: (open, high, low, close) per session."""
    o, h, l, c = (list(x) for x in zip(*rows))
    return {"open": o, "high": h, "low": l, "close": c}


QUIET = (98.0, 99.0, 97.0, 98.5)          # never reaches the 100 entry


def test_rulebook_contract_reproduces_the_learners_labels_exactly():
    rng = np.random.default_rng(11)
    for _ in range(3000):
        p = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 10)))
        o = p * np.exp(rng.normal(0, 0.01, 10))
        h = np.maximum(o, p) * np.exp(np.abs(rng.normal(0, 0.01, 10)))
        lo = np.minimum(o, p) * np.exp(-np.abs(rng.normal(0, 0.01, 10)))
        e = 100 * (1 + rng.uniform(0, 0.05))
        plan = (e, e * (1 - rng.uniform(0.02, 0.08)), e * (1 + rng.uniform(0.02, 0.15)))
        b = {"open": o, "high": h, "low": lo, "close": p}
        old = settle_plan(plan, b, status="COMPLETE")
        new = TC.settle(TC.RULEBOOK_COUNTERFACTUAL_10D, plan, b)
        assert old["filled"] == new.filled
        assert abs(old["y"] - new.y) < 1e-9


def test_delayed_touch_is_a_fill_for_the_counterfactual_but_expired_for_paper():
    rows = [QUIET] * 3 + [(99.0, 101.0, 98.5, 100.5)] + [(100.5, 101.0, 99.5, 100.2)] * 7
    b = bars(rows)
    cf = TC.settle(TC.RULEBOOK_COUNTERFACTUAL_10D, PLAN, b)
    assert cf.filled and cf.fill_offset == 3 and cf.status == TC.TIME and cf.exit_offset == 9
    paper = TC.settle(TC.PAPER_NEXT_SESSION, PLAN, b)
    assert paper.status == TC.EXPIRED and not paper.filled and paper.y == 0.0 and paper.late_touch_offset == 3
    assert TC.settle(TC.PAPER_NEXT_SESSION, PLAN, bars([QUIET] * 10)).status == TC.NOT_TRIGGERED


def test_gap_past_target_is_skipped_by_paper_and_scratched_by_the_counterfactual():
    rows = [(111.0, 112.0, 110.5, 111.5)] + [QUIET] * 9
    paper = TC.settle(TC.PAPER_NEXT_SESSION, PLAN, bars(rows))
    assert paper.status == TC.GAPPED_PAST_TARGET and paper.y == 0.0
    cf = TC.settle(TC.RULEBOOK_COUNTERFACTUAL_10D, PLAN, bars(rows))
    assert cf.status == TC.SCRATCH_AT_FILL and cf.filled and cf.y < 0      # costs only


def test_production_band_refuses_a_gap_above_the_tolerance_unless_price_returns():
    gap = [(103.0, 104.0, 102.0, 103.5)] + [QUIET] * 10
    assert TC.settle(TC.PAPER_PRODUCTION_EOD, PLAN, bars(gap)).status == TC.GAPPED_PAST_MAX_ENTRY
    back = [(103.0, 104.0, 99.0, 101.0)] + [(101.0, 102.0, 100.5, 101.5)] * 10
    out = TC.settle(TC.PAPER_PRODUCTION_EOD, PLAN, bars(back))
    assert out.filled and out.fill_price == pytest.approx(100.0) and out.status == TC.TIME
    assert out.exit_offset == 10                                          # ten marked sessions after the fill session


def test_hold_counts_from_the_fill_and_production_skips_the_fill_session():
    # fills on session 0; session 0 also trades through the stop intraday
    rows = [(99.0, 100.5, 94.0, 99.0)] + [(99.0, 100.0, 98.0, 99.5)] * 10
    assert TC.settle(TC.PAPER_NEXT_SESSION, PLAN, bars(rows)).status == TC.STOP
    prod = TC.settle(TC.PAPER_PRODUCTION_EOD, PLAN, bars(rows))
    assert prod.status == TC.TIME and prod.exit_offset == 10
    nxt = TC.settle(TC.PAPER_NEXT_SESSION, PLAN, bars([(99.0, 100.5, 98.0, 99.0)] + [(99.0, 100.0, 98.0, 99.5)] * 9))
    assert nxt.status == TC.TIME and nxt.exit_offset == 9


def test_gap_through_the_stop_exits_at_the_open_and_stop_wins_inside_one_bar():
    rows = [(99.5, 100.5, 99.0, 100.0), (93.0, 94.0, 92.0, 93.5)] + [QUIET] * 8
    out = TC.settle(TC.PAPER_NEXT_SESSION, PLAN, bars(rows))
    assert out.status == TC.STOP and out.exit_offset == 1 and out.r < -1.0
    both = [(99.5, 100.5, 99.0, 100.0), (100.0, 111.0, 94.0, 100.0)] + [QUIET] * 8
    assert TC.settle(TC.PAPER_NEXT_SESSION, PLAN, bars(both)).status == TC.STOP
    tgt = TC.settle(TC.PAPER_NEXT_SESSION.derive(stop_before_target=False), PLAN, bars(both))
    assert tgt.status == TC.TARGET


def test_unknown_outcomes_are_never_zero():
    short = TC.settle(TC.PAPER_PRODUCTION_EOD, PLAN, bars([QUIET] * 10))
    assert short.status == TC.MISSING_DATA and math.isnan(short.y) and not short.is_label
    nan = TC.settle(TC.PAPER_NEXT_SESSION, PLAN, bars([QUIET] * 9 + [(float("nan"),) * 4]))
    assert nan.status == TC.MISSING_DATA
    bad = TC.settle(TC.PAPER_NEXT_SESSION, PLAN, bars([QUIET] * 9 + [(98.0, 97.0, 99.0, 98.0)]))
    assert bad.status == TC.INVALID_DATA
    assert TC.settle(TC.PAPER_NEXT_SESSION, (100.0, 101.0, 110.0), bars([QUIET] * 10)).status == TC.INVALID_PLAN
    assert TC.settle(TC.PAPER_NEXT_SESSION, PLAN, None).status == TC.MISSING_DATA


def test_contracts_are_immutable_versioned_and_distinct():
    c = TC.PAPER_NEXT_SESSION
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.entry_valid_sessions = 10
    ids = {k.contract_id for k in TC.CONTRACTS.values()}
    assert len(ids) == 3
    assert c.derive(max_hold_sessions=5).contract_id != c.contract_id      # a rule change changes the id
    assert c.derive(note="x").contract_id == c.contract_id                 # a note does not
    assert c.contract_id.startswith("PAPER_NEXT_SESSION/v1/")
    with pytest.raises(ValueError):
        TC.TradeContract(name="X", version=1, entry_valid_sessions=11, max_entry_pct=None,
                         hold_origin=TC.HOLD_FROM_SIGNAL, max_hold_sessions=10)
    with pytest.raises(ValueError):
        TC.TradeContract(name="X", version=0, entry_valid_sessions=1, max_entry_pct=None)
    assert TC.RULEBOOK_COUNTERFACTUAL_10D.required_sessions == 10
    assert TC.PAPER_NEXT_SESSION.required_sessions == 10
    assert TC.PAPER_PRODUCTION_EOD.required_sessions == 11


def test_module_stays_inside_the_product_closure():
    src = Path(TC.__file__).read_text(encoding="utf-8")
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    assert not any(m == "research" or m.startswith("research.") for m in mods)


# ── 25 Dec: MAE/MFE recording and the absolute net-profitability gate ───────────────────────────────────────────────
import math as _math

from product import trade_contract as _TC


def _bars_of(rows):
    return {k: [r[i] for r in rows] for i, k in enumerate(("open", "high", "low", "close"))}


def test_mae_mfe_recorded_in_r_on_filled_trades():
    c = _TC.PAPER_NEXT_SESSION.derive(cost_round_trip_pct=0.0, breakeven_trigger_pct=None, max_hold_sessions=3)
    # entry 100, stop 95 (risk 5), target 110; fill day 0 at 100, dips to 97 on day 1, peaks 104, TIME exit
    rows = [(99, 101, 98.5, 100.5), (100, 102, 97, 101), (101, 104, 100, 103)]
    o = _TC.settle(c, (100, 95, 110), _bars_of(rows))
    assert o.status == _TC.TIME and o.filled
    assert o.mae_r == pytest.approx((97 - 100) / 5)
    assert o.mfe_r == pytest.approx((104 - 100) / 5)
    assert o.holding_sessions == 3


def test_no_fill_has_no_excursion():
    c = _TC.PAPER_NEXT_SESSION
    o = _TC.settle(c, (100, 95, 110), _bars_of([(90, 91, 89, 90)] * c.required_sessions))
    assert o.status in _TC.NO_FILL_STATUSES and _math.isnan(o.mae_r) and o.holding_sessions == 0


def _o(r, cid="X/v1/abc", status=_TC.TIME, filled=True):
    return _TC.Outcome(cid, status, filled, r, r)


def test_absolute_gate_underpowered_below_thirty_trades():
    rows = [(f"2026-01-{d:02d}", _o(0.5)) for d in range(1, 21)]
    assert _TC.absolute_viability(rows)["verdict"] == _TC.UNDERPOWERED


def test_absolute_gate_rejects_relative_winner_that_loses_money():
    rows = [(f"2026-01-{1 + i % 15:02d}", _o(-0.05 + (0.3 if i % 3 == 0 else -0.1))) for i in range(60)]
    g = _TC.absolute_viability(rows)
    assert g["mean_net_r"] < 0 and g["verdict"] == _TC.NOT_VIABLE


def test_absolute_gate_passes_only_a_credibly_positive_book():
    rows = [(f"2026-02-{1 + i % 20:02d}", _o((0.4 if (i // 20) % 4 else -0.6) + 0.01 * (i % 3))) for i in range(80)]
    g = _TC.absolute_viability(rows)
    assert g["lower_95_session_mean_r"] > 0 and g["verdict"] == _TC.VIABLE


def test_absolute_gate_never_pools_contracts_and_excludes_unknowns():
    mixed = [("2026-01-01", _o(1.0, cid="A")), ("2026-01-02", _o(1.0, cid="B"))]
    assert _TC.absolute_viability(mixed)["verdict"] == _TC.MIXED_CONTRACTS
    unk = [("2026-01-01", _TC.Outcome("A", _TC.MISSING_DATA, False, float("nan"), float("nan")))]
    g = _TC.absolute_viability(unk)
    assert g["unknown_excluded"] == 1 and g["filled"] == 0 and g["verdict"] == _TC.UNDERPOWERED


def test_learner_labels_name_the_contract_that_produced_them():
    from product.adaptive.service import label_contract_id
    assert label_contract_id() == _TC.RULEBOOK_COUNTERFACTUAL_10D.contract_id
    assert label_contract_id(stop_mult=1.5) != label_contract_id()
    assert label_contract_id(breakeven=False) != label_contract_id()
