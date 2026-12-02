"""Group-sequential confirmation (protocol amendment 3): the amendment-2 design's failure under dependence and
skew is reproduced; the adopted design holds on FRESH seeds across the envelope; every input the ChatGPT audit
(QT-GS-02) listed is validated; constant series, poor coverage and an envelope breach never confirm."""
from __future__ import annotations

import math

import numpy as np
import pytest

from research.prospective import group_sequential as G

ADOPTED = (12, 18, 24)
AUDIT_LOOKS = (3, 4, 6, 8, 10, 12)


def test_the_amendment_2_design_fails_under_dependence_and_negative_skew():
    """ChatGPT QT-GS-01, reproduced: iid-calibrated plain t at 60-session looks."""
    r = G.stress(AUDIT_LOOKS, 0.05, processes=(("GAUSS", 0.0, 0.0), ("AR", 0.3, 0.0), ("SKEW", 0.0, -2.0)),
                 reps=20000, calibration="iid", statistic="t")["rates"]
    assert 0.04 < r["GAUSS(rho=0.0,skew=0.0)"][0] < 0.06
    assert r["AR(rho=0.3,skew=0.0)"][0] > 0.10 and r["SKEW(rho=0.0,skew=-2.0)"][0] > 0.15


@pytest.mark.parametrize("alpha", [0.05, 0.0125])
def test_the_adopted_design_holds_across_the_envelope_on_fresh_seeds(alpha):
    r = G.stress(ADOPTED, alpha, processes=G.ENVELOPE, reps=20000, seed=31337)["rates"]
    se = math.sqrt(alpha * (1 - alpha) / 20000)
    for name, (rate, _, _) in r.items():
        assert rate <= alpha + 2.6 * se, (name, rate)


def test_the_adopted_design_keeps_some_power_and_says_how_little():
    p = G.stress(ADOPTED, 0.05, processes=(("GAUSS", 0.0, 0.0),), reps=20000, seed=4242,
                 mean_shift=0.6 / math.sqrt(3))["rates"]["GAUSS(rho=0.0,skew=0.0)"][0]
    assert 0.2 < p < 0.45                       # IC 0.03 over two years: about one chance in three, not 58%


@pytest.mark.parametrize("looks", [(), [], (3.5, 6), (True, 4), (2, 4), (6, 6), (9, 6), "12"])
def test_invalid_schedules_are_refused(looks):
    with pytest.raises(ValueError):
        G.evaluate([0.1] * 30, looks)


@pytest.mark.parametrize("kw", [{"alpha": 0.0}, {"alpha": 0.5}, {"alpha": -0.1}, {"alpha": True}, {"m": 0},
                                {"m": 1.5}, {"m": True}, {"statistic": "z"}, {"calibration": "none"}])
def test_invalid_parameters_are_refused(kw):
    with pytest.raises(ValueError):
        G.evaluate([0.1] * 30, ADOPTED, **kw)


def test_a_constant_series_gives_no_inference():
    r = G.evaluate([0.05] * 24, ADOPTED)
    assert r["status"].startswith("INVALID_CONSTANT_SERIES") and not r["confirmed"]


def test_missing_formations_are_counted_and_poor_coverage_never_confirms():
    rng = np.random.default_rng(5)
    strong = list(0.05 + rng.normal(0, 0.01, 24))
    ok = G.evaluate(strong, ADOPTED)
    assert ok["confirmed"] and ok["looks_done"][-1]["missing_share"] == 0
    holes = []
    for v in strong:
        holes += [v, None]                                  # every other planned formation lacks a statistic
    r = G.evaluate(holes, ADOPTED)
    assert r["formations_with_statistic"] == 24 and r["formations_seen"] == 48
    assert r["status"].startswith("EXPLORATORY_COVERAGE") and not r["confirmed"]


def test_a_series_outside_the_envelope_is_downgraded_not_confirmed():
    """A smooth positive trend is about as serially dependent as a series can be: it crosses, but the observed
    lag-1 autocorrelation is evidence of a breach, so it is exploratory."""
    trend = list(0.03 + 0.04 * np.sin(np.linspace(0, 1.2, 24)) + np.random.default_rng(6).normal(0, 0.001, 24))
    r = G.evaluate(trend, ADOPTED)
    env = r["looks_done"][-1]["envelope"]
    assert env["checked"] and env["breach"] and env["lag1_lower90"] > G.ENVELOPE_RHO
    assert r["status"].startswith("EXPLORATORY_ENVELOPE_BREACHED") and not r["confirmed"]


def test_too_short_to_check_never_confirms_and_monthly_inspection_adds_no_look():
    early = G.evaluate([0.2, 0.21, 0.19, 0.2, 0.22, 0.2], (3, 6))
    assert not early["confirmed"]
    assert early["status"].startswith(("EXPLORATORY_UNCHECKED", "CONTINUE", "NOT_CONFIRMED"))
    r = G.evaluate(list(np.random.default_rng(7).normal(0, 0.05, 17)), ADOPTED)
    assert [x["formations"] for x in r["looks_done"]] == [12] and r["status"] == "CONTINUE"
