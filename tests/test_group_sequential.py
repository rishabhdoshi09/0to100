"""Group-sequential confirmation: error controlled across planned looks and a family; power close to a single
final look; fat tails do not break it."""
from __future__ import annotations

import numpy as np
import pytest

from research.prospective import group_sequential as G

LOOKS = (3, 4, 6, 8, 10, 12)


def _rate(draw, m=1, reps=1500, seed=0):
    rng = np.random.default_rng(seed)
    return sum(G.evaluate(draw(rng), LOOKS, m=m)["confirmed"] for _ in range(reps)) / reps


def test_error_is_controlled_across_looks_gaussian_and_fat_tailed():
    assert _rate(lambda r: r.normal(0, 0.05, 12)) < 0.07
    assert _rate(lambda r: 0.05 * r.standard_t(3, 12) / np.sqrt(3)) < 0.07
    assert _rate(lambda r: r.normal(0, 0.05, 12), m=8) < 0.015


def test_power_is_close_to_a_single_final_look():
    p = _rate(lambda r: r.normal(0.03, 0.05, 12), seed=1)
    assert 0.5 < p < 0.7                                         # fixed final look: ~0.61


def test_design_validation_and_early_stop():
    with pytest.raises(ValueError):
        G.evaluate([0.1] * 5, (2, 4))
    r = G.evaluate([0.2, 0.21, 0.19, 0.2, 0.22, 0.2], LOOKS)
    # with 2 degrees of freedom even t ~ 35 maps to z ~ 3.3, under the first look's boundary 3.5: early looks are
    # deliberately hard (O'Brien-Fleming); it confirms at look 2
    assert r["confirmed"] and r["looks_done"][-1]["look"] == 2 and r["status"].startswith("CONFIRMED_INFORMATION")
    assert not r["looks_done"][0]["crossed"]
    assert G.evaluate([0.0, 0.01, -0.01], LOOKS)["status"] == "CONTINUE"
