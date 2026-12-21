"""Execution intelligence: observed trades only, decomposed by exit kind, timing, direction, stops and costs."""
from __future__ import annotations

from product import execution_intelligence as EI


def _t(reason, net, *, entry=100.0, stop=60.0, qty=10, exit_px=None, typ="CE", opened="2026-12-14T09:31:00", costs=5.0):
    return {"exit_reason": reason, "net_pnl": net, "gross_pnl": net + costs, "costs": costs, "entry_price": entry,
            "stop_price": stop, "quantity": qty, "exit_price": exit_px if exit_px is not None else entry + net / qty,
            "option_type": typ, "opened_at": opened, "option_symbol": f"X{reason}"}


def test_gap_exits_are_separated_from_planned_exits_and_stops_measured_against_plan():
    rows = [_t("STOP", -400.0, exit_px=60.0), _t("GAP_STOP", -600.0, exit_px=40.0), _t("TARGET", 800.0),
            _t("TRAIL_STOP", 50.0, exit_px=105.0), _t("MAX_HOLD", -20.0, typ="PE", opened="2026-12-14T10:20:00")]
    rep = EI.decompose(rows)
    assert rep["claim"] == "NONE" and rep["total"]["trades"] == 5
    assert rep["by_exit_kind"]["GAP_EXIT"]["net_rupees"] == -600.0 and rep["by_exit_kind"]["GAP_EXIT"]["mean_R"] == -1.5
    assert rep["stops"]["count"] == 2 and rep["stops"]["planned_loss_rupees"] == 800.0
    assert rep["stops"]["actual_loss_rupees"] == 1000.0 and rep["stops"]["loss_beyond_plan_rupees"] == 200.0
    assert rep["by_direction"]["PE"]["trades"] == 1 and rep["by_entry_timing"]["LATER"]["trades"] == 1
    assert rep["costs"]["costs_rupees"] == 25.0


def test_nothing_closed_means_nothing_claimed():
    assert EI.decompose([])["available"] is False
