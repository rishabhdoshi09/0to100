"""Explicit operating states (22 Dec 2026): READY only when no critical dependency is unavailable."""
from __future__ import annotations

import pytest

from product.runtime_lifecycle import OPERATING_STATES, operating_state

OK = {"storage_ok": True, "broker_ready": True, "history_current": True, "scan_stale": False, "degraded_components": []}


@pytest.mark.parametrize("change,state", [
    ({}, "READY"),
    ({"storage_ok": False, "broker_ready": False, "scan_stale": True}, "STORAGE_UNAVAILABLE"),
    ({"broker_ready": False, "scan_stale": True}, "BROKER_LOGIN_REQUIRED"),     # 21 Dec: 'scan stale' was the symptom
    ({"history_current": False}, "STALE_DATA"),
    ({"scan_stale": True}, "STALE_DATA"),
    ({"degraded_components": ["market_ops"]}, "DEGRADED"),
    ({"paper_eligibility": "NO_ELIGIBLE_TRADE"}, "NO_ELIGIBLE_TRADE"),
    ({"research_deferred": True, "research_reasons": ["LOW_SWAP:449MB"]}, "RESEARCH_DEFERRED"),
])
def test_the_most_severe_state_wins_and_all_flags_are_kept(change, state):
    out = operating_state({**OK, **change})
    assert out["state"] == state and out["text"]
    assert out["flags"][0] == state or state in out["flags"]
    assert all(f in OPERATING_STATES for f in out["flags"])


def test_an_unknown_broker_state_is_not_a_login_demand_and_not_ready_by_itself():
    assert operating_state({**OK, "broker_ready": None})["state"] == "READY"
    out = operating_state({**OK, "broker_ready": False, "paper_eligibility": "NO_ELIGIBLE_TRADE"})
    assert out["flags"] == ["BROKER_LOGIN_REQUIRED", "NO_ELIGIBLE_TRADE"]


def test_the_health_endpoint_carries_the_operating_state(monkeypatch):
    import product.runtime_lifecycle as RL
    from terminal_api import health
    monkeypatch.setattr(RL, "inspect_runtime", lambda api_serving=True: {
        "lifecycle": "DEGRADED", "reason": "x", "operating_state": {"state": "BROKER_LOGIN_REQUIRED", "flags": ["BROKER_LOGIN_REQUIRED"]}})
    assert health()["operating_state"]["state"] == "BROKER_LOGIN_REQUIRED"
    monkeypatch.setattr(RL, "inspect_runtime", lambda api_serving=True: (_ for _ in ()).throw(RuntimeError("boom")))
    assert health()["operating_state"]["state"] == "DEGRADED"
