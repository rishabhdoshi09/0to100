"""Synthetic fixtures. Never read market outcomes or write to the host ledger."""
import numpy as np
import pandas as pd
import pytest

from research.native_discovery.economics import COST, top_five


def panel():
    calendar = pd.bdate_range("2021-01-01", periods=21)
    ids = [f"S{i:02d}" for i in range(20)]
    elig = pd.MultiIndex.from_product([calendar, ids], names=["date", "symbol"]).to_frame(index=False)
    f = elig.assign(value=np.tile(np.arange(20), len(calendar)))
    fw = elig.assign(fwd=f.value * .001, fwd_status="OK")
    return f, elig, fw, calendar


def test_top_five_fixed_direction_and_cost():
    f, e, fw, dates = panel()
    # 20 holding days in 21 sessions, two complete next-open cohorts.
    a = top_five(f, e, fw, dates, 10, 1)
    b = top_five(f, e, fw, dates, 10, -1)
    assert a["cohorts"] == 2 and a["scheduled"] == 2 and a["authority"] == "diagnostic_only"
    assert a["top5_net"] == pytest.approx(.017 - .00456)
    assert b["top5_net"] == pytest.approx(.002 - COST)
    assert a["vs_equal_cost_universe"] == pytest.approx(.017 - .0095)
    assert a["vs_gross_universe"] == pytest.approx(.017 - COST - .0095)


@pytest.mark.parametrize("i,missing", [(19, 1), (2, 0)])
def test_no_replacement_or_invisible_denominator_loss(i, missing):
    f, e, fw, dates = panel()
    result = top_five(f, e, fw.drop(index=i), dates, 10, 1)
    assert result["status"] == "INCOMPLETE_OUTCOMES"
    assert result["missing_picks"] == missing and result["missing_universe"] == 1
    assert "top5_net" not in result


def test_no_future_selection_or_partial_window():
    f, e, fw, dates = panel()
    fw.loc[fw.date == dates[-1], "fwd"] = 100
    f.loc[f.date == dates[0], "value"] = np.nan
    a = top_five(f, e, fw, dates, 10, 1)
    assert a["too_few"] == 1 and a["cohorts"] == 1
    assert a["top5_net"] == pytest.approx(.017 - COST)
    with pytest.raises(ValueError):
        top_five(f, e, fw, dates, 10, 0)
    with pytest.raises(ValueError):
        top_five(pd.concat([f, f]), e, fw, dates, 10, 1)
