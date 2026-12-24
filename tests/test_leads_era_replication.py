"""PR-2026-12-25-LEADS-ERA driver helpers (synthetic, network-free)."""
import numpy as np
import pandas as pd

from research.replication import leads_era as LE


def test_holm_step_down_and_none():
    adj = LE.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": None})
    assert adj["d"] is None
    assert abs(adj["a"] - 0.03) < 1e-12 and abs(adj["c"] - 0.06) < 1e-12 and abs(adj["b"] - 0.06) < 1e-12


def test_one_sided_p_respects_direction():
    assert LE.one_sided_p({"t": 3.0, "df": 50}, 1) < 0.01
    assert LE.one_sided_p({"t": 3.0, "df": 50}, -1) > 0.99
    assert LE.one_sided_p({"t": None, "df": 50}, 1) is None


def test_composite_needs_three_of_four(monkeypatch):
    idx = pd.date_range("2015-01-01", periods=3)
    cols = ["A", "B", "C"]
    base = pd.DataFrame(np.arange(9, dtype=float).reshape(3, 3), index=idx, columns=cols)
    vals = {"max5_of_21": base, "overnight_mean_21": base, "delivery_z_60": base.copy(), "reversal_5": base}
    vals["delivery_z_60"].loc[:, "A"] = np.nan
    vals["reversal_5"] = base.copy()
    vals["reversal_5"].loc[:, "A"] = np.nan
    monkeypatch.setattr(LE.PR, "compute", lambda name, wide: vals[name])
    c = LE.composite({})
    assert c["A"].isna().all() and c["B"].notna().all()
