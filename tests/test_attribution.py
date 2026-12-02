"""Attribution: information vs exposure vs redundancy vs luck; deterioration; coverage; promotion gate."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.prospective import attribution as A


def _world(seed=0, n=400, info=0.0, beta_pay=0.0, redundant_with=None):
    rng = np.random.default_rng(seed)
    idx = [f"N{i}" for i in range(n)]
    expo = pd.DataFrame({"beta": rng.normal(1, 0.4, n), "vol": rng.uniform(0.01, 0.04, n),
                         "liq": rng.normal(0, 1, n)}, index=idx)
    sig = pd.Series(rng.normal(0, 1, n), index=idx)
    other = sig + rng.normal(0, 0.05, n) if redundant_with else pd.Series(rng.normal(0, 1, n), index=idx)
    gross = pd.Series(beta_pay * expo["beta"] + info * sig + rng.normal(0, 0.05, n), index=idx)
    ranks = {"C": sig.rank(pct=True), "OTHER": other.rank(pct=True)}
    book = list(sig.sort_values(ascending=False).index[:5])
    return gross, expo, ranks, book


def test_pure_exposure_is_not_information():
    g, e, r, b = _world(beta_pay=0.05)
    r["C"] = e["beta"].rank(pct=True)                       # a "signal" that is just beta
    out = A.formation(g, 0.01, e, r, "C", list(e["beta"].sort_values().index[-5:]))
    assert abs(out["partial_information"]) < 0.005


def test_real_information_survives_exposures_but_redundancy_is_detected():
    g, e, r, b = _world(info=0.03)
    own = A.formation(g, 0.0, e, r, "C", b)
    assert own["partial_information"] > 0.02 and own["incremental_information"] > 0.02
    g2, e2, r2, b2 = _world(info=0.03, redundant_with=True)
    red = A.formation(g2, 0.0, e2, r2, "C", b2)
    assert red["partial_information"] > 0.02 and abs(red["incremental_information"]) < red["partial_information"] / 2
    assert red["uniqueness_vs_others"] < 0.01 and own["uniqueness_vs_others"] > 0.9


def test_luck_percentile_and_costs():
    g, e, r, b = _world(info=0.05)
    out = A.formation(g, 0.0, e, r, "C", b)
    assert out["exposure_matched_random_percentile"] > 0.9 and out["cost"] == pytest.approx(0.00456)
    assert out["net_after_market_and_cost"] == pytest.approx(out["selection_after_market"] - 0.00456)


def test_cusum_flags_a_sustained_shortfall_not_noise():
    rng = np.random.default_rng(1)
    ok = list(0.02 + rng.normal(0, 0.01, 40))
    bad = list(0.02 + rng.normal(0, 0.01, 20)) + list(-0.02 + rng.normal(0, 0.01, 20))
    assert not A.cusum_deterioration(ok, prior=0.02)["alarm"] and A.cusum_deterioration(bad, prior=0.02)["alarm"]


def test_coverage_detects_overconfident_ranges():
    rng = np.random.default_rng(2)
    real = list(rng.normal(0, 0.05, 200))
    assert A.coverage(real, [(-0.01, 0.01)] * 200)["coverage"] < 0.3
    assert A.coverage(real, [None] * 200)["coverage"] is None


def test_promotion_requires_enough_independent_evidence_and_survives_holm():
    rng = np.random.default_rng(3)
    base = list(rng.normal(0, 0.02, 600))
    better = [b + 0.01 + rng.normal(0, 0.01) for b in base]
    noise = [b + rng.normal(0, 0.01) for b in base]
    g = A.promotion_gate({"better": better, "noise": noise}, base, block=20)
    assert g["better"]["promote"] and not g["noise"]["promote"]
    short = A.promotion_gate({"better": better[:100]}, base[:100], block=20)
    assert not short["better"]["promote"] and short["better"]["reason"].startswith("INSUFFICIENT")
