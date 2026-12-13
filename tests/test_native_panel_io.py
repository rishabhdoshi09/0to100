"""The memory-light loader is EQUAL to the frozen primitives.load_panel for what a primitive reads."""
import pandas as pd
import pytest

from research.native_discovery import panel_io as IO
from research.native_discovery import primitives as PR
from tests.test_native_discovery import _panel


@pytest.mark.parametrize("primitive", ["max5_of_21", "reversal_5", "overnight_mean_21", "delivery_z_60"])
def test_light_loader_equals_the_frozen_loader(tmp_path, primitive):
    pdir = _panel(tmp_path, n=25, start="2024-01-01", end="2025-10-31")
    r0, w0 = PR.load_panel(pdir, "2025-10-31")
    r1, w1 = IO.load_panel_light(pdir, "2025-10-31", primitive)
    pd.testing.assert_frame_equal(r0.reset_index(drop=True), r1.reset_index(drop=True), check_dtype=False,
                                  check_categorical=False)
    for key, frame in w1.items():
        if frame is not None:
            pd.testing.assert_frame_equal(w0[key], frame, check_dtype=False, check_names=False)
    pd.testing.assert_frame_equal(PR.compute(primitive, w0), PR.compute(primitive, w1), check_names=False)
    pd.testing.assert_frame_equal(PR.eligible(w0).reset_index(drop=True), PR.eligible(w1).reset_index(drop=True))
