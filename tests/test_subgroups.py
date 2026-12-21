"""Subgroup discovery finds a planted conditional effect, survives multiple testing, and finds nothing in noise."""
from __future__ import annotations

import random

from research import subgroups as SG


def _rows(planted: bool, seed=0, days=12, per_day=40):
    rng = random.Random(seed)
    rows = []
    for d in range(days):
        day = f"2026-11-{d + 1:02d}"
        for i in range(per_day):
            setup = rng.choice(["VCP", "Breakout", "Pullback"])
            state = rng.choice(["watch", "near_setup"])
            mu = 0.6 if (planted and setup == "Pullback" and state == "near_setup") else -0.1
            rows.append({"decision_id": f"{day}|S{i}|REJECTED|LOW_QUALITY_SETUP|c", "symbol": f"S{i}", "group": "REJECTED",
                         "reason_code": "LOW_QUALITY_SETUP", "market_timestamp": day, "provenance": "REAL_FORWARD_MARKET",
                         "setup": setup, "entry_state": state,
                         "later_outcome": {"eval_spec": "sim:h10:be2:gap", "counterfactual_R": mu + rng.gauss(0, 0.8)}})
    return rows


def test_a_planted_subgroup_is_found_and_labelled_a_lead():
    out = SG.discover(_rows(True), attributes=("setup", "entry_state"))
    subs = [l["subgroup"] for l in out["leads"]]
    assert "setup=Pullback AND entry_state=near_setup" in subs or "setup=Pullback" in subs
    assert all(l["status"] == "LEAD_FOR_PROSPECTIVE_SHADOW" for l in out["leads"])


def test_pure_noise_yields_no_lead_and_thin_data_no_claim():
    found = sum(len(SG.discover(_rows(False, seed=s), attributes=("setup", "entry_state"))["leads"]) for s in range(5))
    assert found <= 1
    thin = SG.discover(_rows(True, days=3), attributes=("setup", "entry_state"))
    assert thin["evaluated"] == 0 and thin["leads"] == []
