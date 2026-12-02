"""The learner's objective is net payoff: known answers on exposure, redundancy, costs, uncertainty, decay."""
from __future__ import annotations

import numpy as np

from research.prospective import net_learner as L


def _hist(rng, mean, n=20, sd=0.05):
    return list(rng.normal(mean, sd, n))


def test_signals_without_neutral_information_get_no_weight():
    rng = np.random.default_rng(0)
    sigs = [L.Signal("real", _hist(rng, 0.05), 0.02, 0.02, 0.5, 120),
            L.Signal("exposure_only", _hist(rng, 0.0), 0.02, 0.02, 0.5, 120)]     # its raw IC was only beta
    r = L.learn(sigs, np.eye(2))
    assert r["weights"]["real"] > 0.95 and r["weights"]["exposure_only"] < 0.05


def test_duplicates_share_rather_than_double_their_weight():
    rng = np.random.default_rng(1)
    h = _hist(rng, 0.05)
    sigs = [L.Signal("a", h, 0.02, 0.02, 0.5, 120), L.Signal("a_copy", h, 0.02, 0.02, 0.5, 120),
            L.Signal("b", h, 0.02, 0.02, 0.5, 120)]                      # same edge, independent scores
    C = np.array([[1, 0.99, 0], [0.99, 1, 0], [0, 0, 1]])
    w = L.learn(sigs, C)["weights"]
    assert abs((w["a"] + w["a_copy"]) - w["b"]) < 0.02                 # the pair counts as one signal


def test_a_high_turnover_signal_that_cannot_pay_its_costs_is_excluded():
    rng = np.random.default_rng(2)
    sigs = [L.Signal("fast_small", _hist(rng, 0.006, n=200, sd=0.02), 0.006, 0.003, 1.0, 5),
            L.Signal("slow", _hist(rng, 0.03), 0.02, 0.02, 0.4, 120)]
    r = L.learn(sigs, np.eye(2), round_trip=0.0456)                     # e.g. a 4.6% all-in cost on tiny slots
    assert r["signals"]["fast_small"]["status"] == "EXCLUDED_COST" and r["weights"]["fast_small"] == 0


def test_uncertainty_lowers_weight_and_decay_removes_a_signal():
    rng = np.random.default_rng(3)
    certain = L.Signal("certain", _hist(rng, 0.04, n=40, sd=0.03), 0.02, 0.02, 0.5, 120)
    unsure = L.Signal("unsure", _hist(rng, 0.04, n=4, sd=0.08), 0.02, 0.02, 0.5, 120)
    w = L.learn([certain, unsure], np.eye(2))["weights"]
    assert w["certain"] > w["unsure"]
    decayed = L.Signal("decayed", list(rng.normal(0.04, 0.01, 20)) + list(rng.normal(-0.04, 0.01, 20)), 0.04, 0.02,
                       0.5, 120)
    r = L.learn([certain, decayed], np.eye(2))
    assert r["signals"]["decayed"]["status"] == "EXCLUDED_DETERIORATION" and r["weights"]["decayed"] == 0


def test_nothing_worth_its_cost_means_nothing():
    rng = np.random.default_rng(4)
    r = L.learn([L.Signal("weak", _hist(rng, 0.001), 0.0, 0.01, 1.0, 20)], np.eye(1))
    assert r["decision"] == "NO_INFORMATION_WORTH_ITS_COST" and r["authority"] == "none"
