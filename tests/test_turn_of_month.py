"""H-TOM-01 protocol tests (synthetic, TEST_FIXTURE)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from research import turn_of_month as TOM


def test_window_is_last_session_plus_first_three():
    idx = pd.bdate_range("2021-01-01", "2021-02-26")
    w = TOM.tom_windows(idx)
    marked = list(w.dropna().index.strftime("%m-%d"))
    assert marked == ["01-01", "01-04", "01-05", "01-29", "02-01", "02-02", "02-03", "02-26"]
    assert set(w.dropna()[-5:-1]) == {"2021-02"}


def test_planted_effect_is_found_and_noise_is_not():
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2000-01-03", "2016-12-30")
    base = rng.normal(0.0002, 0.012, len(idx))
    planted = base + np.where(TOM.tom_windows(idx).notna(), 0.003, 0.0)
    TOM.N_BOOT = 400
    good = TOM._window_test(pd.Series(100 * np.cumprod(1 + planted), index=idx))
    noise = TOM._window_test(pd.Series(100 * np.cumprod(1 + base), index=idx))
    assert good["p_window"] < 0.05 and good["p_daily_diff"] < 0.05
    assert noise["p_daily_diff"] > 0.05
