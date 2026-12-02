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
    # not estimable -> an explicit, conservative 0.0 (a NaN would be dropped by the CUSUM and the promotion gate)
    assert out["exposure_only"] and out["partial_information"] == 0.0 and out["incremental_information"] == 0.0
    assert not out["redundant"] and out["uniqueness_vs_exposures"] < A.MIN_UNIQUENESS
    # a near-relabelling of beta (tiny noise) is treated the same way, not reported as a large unstable slope
    rng = np.random.default_rng(9)
    r["C"] = (e["beta"] + rng.normal(0, 0.02, len(e))).rank(pct=True)
    near = A.formation(g, 0.01, e, r, "C", b)
    assert near["exposure_only"] and near["partial_information"] == 0.0


def test_real_information_survives_exposures_but_redundancy_is_detected():
    g, e, r, b = _world(info=0.03)
    own = A.formation(g, 0.0, e, r, "C", b)
    assert own["partial_information"] > 0.02 and own["incremental_information"] > 0.02
    assert not own["redundant"] and not own["exposure_only"]
    g2, e2, r2, b2 = _world(info=0.03, redundant_with=True)
    red = A.formation(g2, 0.0, e2, r2, "C", b2)
    assert red["partial_information"] > 0.02 and abs(red["incremental_information"]) < red["partial_information"] / 2
    assert red["uniqueness_vs_others"] < 0.01 and own["uniqueness_vs_others"] > 0.9
    assert red["redundant"] and red["incremental_information"] == 0.0


def test_partial_information_is_not_attenuated_by_exposure_correlation():
    """Review M2: the own rank must be residualised on the exposures too (Frisch-Waugh). The value equals the
    own-rank coefficient of the joint regression; the pre-fix slope was smaller by the factor 1 - R^2."""
    rng = np.random.default_rng(4)
    n = 400
    idx = [f"N{i}" for i in range(n)]
    e = pd.DataFrame({"beta": rng.normal(1, 0.4, n), "vol": rng.uniform(0.01, 0.04, n),
                      "liq": rng.normal(0, 1, n)}, index=idx)
    sig = pd.Series(0.8 * (e["beta"] - 1) / 0.4 + 0.6 * rng.normal(0, 1, n), index=idx)  # corr ~0.8 with beta
    g = pd.Series(0.03 * sig + rng.normal(0, 0.05, n), index=idx)
    r = {"C": sig.rank(pct=True)}
    out = A.formation(g, 0.0, e, r, "C", list(sig.sort_values().index[-5:]))
    X = np.column_stack([np.ones(n), e.apply(A._z).to_numpy(), A._z(r["C"]).to_numpy()])
    joint = np.linalg.lstsq(X, g.to_numpy(), rcond=None)[0][-1]
    assert out["uniqueness_vs_exposures"] < 0.6          # the confounding is material in this world
    assert out["partial_information"] == pytest.approx(joint, rel=1e-9)
    assert out["incremental_information"] == out["partial_information"]   # no other candidates


def test_book_names_without_an_outcome_are_charged_the_worst_outcome():
    """Review L3: a suspended or delisted book name is charged the formation's worst outcome, never dropped;
    its ex-ante beta still counts in the market part."""
    g, e, r, b = _world(info=0.03)
    g2 = g.drop(b[0])
    out = A.formation(g2, 0.01, e, r, "C", b)
    assert out["book_names_without_outcome"] == 1
    assert out["book_gross"] == pytest.approx(np.mean(list(g2[b[1:]]) + [g2.min()]))
    assert out["market_part"] == pytest.approx(e.loc[b, "beta"].mean() * 0.01)
    assert out["book_gross"] < g2[b[1:]].mean()


def test_cusum_recovers_and_uses_a_preregistered_scale():
    """Review H3: the alarm is the CURRENT state (a sustained return to the prior clears it), the scale is the
    pre-registered sd when given, and a non-positive prior has nothing to deteriorate from."""
    rng = np.random.default_rng(5)
    noise = lambda m: list(rng.normal(0, 0.001, m))       # noqa: E731
    path = ([0.02 + v for v in noise(15)] + [-0.01 + v for v in noise(15)] + [0.02 + v for v in noise(20)])
    out = A.cusum_deterioration(path, prior=0.02, sd=0.01)
    assert out["alarms_at"] and out["cleared_at"] and out["cleared_at"][0] > out["alarms_at"][0]
    assert not out["alarm"] and out["status"] == "IN_CONTROL"
    still_bad = A.cusum_deterioration(path[:30], prior=0.02, sd=0.01)
    assert still_bad["alarm"] and still_bad["status"] == "DETERIORATED"
    assert out["sd_source"] == "pre-registered" and out["threshold"] == pytest.approx(-A.CUSUM_H_SD * 0.01)
    assert A.cusum_deterioration(path, prior=0.02)["sd_source"].startswith("realised")
    assert A.cusum_deterioration(path, prior=0.0)["status"] == "NOT_APPLICABLE_PRIOR_NOT_POSITIVE"


def test_cusum_rarely_alarms_in_control_over_two_years_of_monthly_blocks():
    rng = np.random.default_rng(6)
    ever = np.mean([bool(A.cusum_deterioration(list(0.02 + rng.normal(0, 0.01, 24)), prior=0.02,
                                               sd=0.01)["alarms_at"]) for _ in range(2000)])
    assert ever < 0.03


def test_promotion_gate_controls_false_promotions_on_overlapping_null_differences():
    """Review M3: with differences that overlap by block - 1 formations (a moving average of independent daily
    noise) and three null challengers, Holm over alternate-block t-tests must keep false promotions near the
    nominal 5% (the stationary bootstrap promoted 7-10% of null challengers at a nominal 2.5%)."""
    rng = np.random.default_rng(7)
    block, n, reps, hits = 20, 600, 400, 0
    kernel = np.ones(block) / block
    base = [0.0] * n
    for _ in range(reps):
        ch = {f"c{j}": list(np.convolve(rng.normal(0, 0.02, n + block - 1), kernel, mode="valid"))
              for j in range(3)}
        g = A.promotion_gate(ch, base, block=block)
        hits += any(v["promote"] for v in g.values())
    assert hits / reps < 0.08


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
