"""Off-policy evaluation recovers a target policy's value from randomised logs (IPS / SNIPS), and refuses thin data."""
from __future__ import annotations

import math
import random

import pytest

from research import ope


def _logs(n=4000, seed=0):
    rng = random.Random(seed)
    w = [math.exp(-k / 3.0) for k in range(4)]
    mean_by_rank = [0.5, 0.1, -0.1, -0.3]                     # rank 0 is truly best
    rounds = []
    for i in range(n):
        k = rng.choices(range(4), weights=w)[0]
        rounds.append({"reward": mean_by_rank[k] + rng.gauss(0, 0.5), "propensity": w[k] / sum(w), "rank": k,
                       "session": f"d{i // 4}"})
    return rounds


def test_ips_recovers_the_top_rank_policy_value():
    out = ope.estimate(_logs(), ope.top_rank_policy)
    assert out["verdict"] == "ESTIMATED" and abs(out["snips"] - 0.5) < 0.05 and abs(out["ips"] - 0.5) < 0.08
    assert out["logged_policy_mean_reward"] < 0.35 and out["effective_sample_size"] > 1000


def test_thin_logs_and_impossible_propensities_are_refused():
    assert ope.estimate(_logs(n=10), ope.top_rank_policy)["verdict"] == "INSUFFICIENT_EVIDENCE"
    bad = _logs(n=40)
    bad[3]["propensity"] = 0.0
    with pytest.raises(ValueError):
        ope.estimate(bad, ope.top_rank_policy)


def test_rounds_come_only_from_closed_trades_with_a_logged_draw():
    trades = [{"realized_R": 0.4, "entry_date": "2026-12-22", "card": {"exploration_selection": {"propensity": 0.4, "rank": 0}}},
              {"realized_R": None, "card": {"exploration_selection": {"propensity": 0.3, "rank": 1}}},
              {"realized_R": -1.0, "card": {}}]
    assert ope.rounds_from_trades(trades) == [{"reward": 0.4, "propensity": 0.4, "rank": 0, "session": "2026-12-22", "policy": None}]
