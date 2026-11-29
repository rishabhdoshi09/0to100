from __future__ import annotations

import pytest

from product.learning_policy_store import (
    ACTIVE,
    ELIGIBLE,
    EXPERIMENTAL,
    _status_for,
)


@pytest.mark.parametrize(
    "source",
    [
        "backtest",
        "backtest_walkforward",
        "historical_replay",
        "decision_simulation",
        "pit_replay",
        "historical_virtual_paper",
    ],
)
def test_replay_only_sources_never_become_selection_active(source):
    assert _status_for(100, 1.0, source=source) == EXPERIMENTAL


def test_forward_paper_source_can_promote_after_sample_and_edge_floors():
    # Forward evidence is not caught by the historical-source guard: with the
    # sample, edge and session-diversity floors met it promotes.
    status = _status_for(100, 1.0, source="paper_forward", sessions=40)
    assert status in {ELIGIBLE, ACTIVE}


def test_forward_paper_source_without_session_coverage_fails_closed():
    assert _status_for(100, 1.0, source="paper_forward") not in {ELIGIBLE, ACTIVE}


@pytest.mark.parametrize("historical_first", [True, False])
@pytest.mark.parametrize("historical", ["isolated_historical_policy_comparison", "historical_replay"])
def test_historical_and_forward_outcomes_cannot_share_a_policy_or_claim(tmp_path, historical_first, historical):
    from product import learning_observations as observations
    from product import learning_policy_store as policies

    path = tmp_path / "policies.json"
    forward = "paper_forward"
    original, incompatible = (historical, forward) if historical_first else (forward, historical)
    args = dict(policy_id="SETUP::trend", dimension="setup", bucket="trend", path=path)
    policies.record_measured_outcome(
        **args, realized_R=2.0, source=original, observation_key="first", session="2025-04-01",
    )
    before = path.read_bytes()
    ledger = observations.ledger_path_for(path)
    with pytest.raises(ValueError, match="cannot share a policy"):
        policies.record_measured_outcome(
            **args, realized_R=2.0, source=incompatible, observation_key="collision", session="2025-04-02",
        )
    assert path.read_bytes() == before
    assert observations.distinct_sessions(ledger, args["policy_id"]) == 1

    # Legacy pending claim is reported without preventing recovery of an unrelated valid claim.
    pending = {k: v for k, v in args.items() if k != "path"}
    payload = {**pending, "realized_R": 2.0, "source": incompatible, "extra": {}}
    assert observations.claim(ledger, args["policy_id"], "old-collision", "2025-04-02", payload=payload)
    other = {**payload, "policy_id": "SETUP::other", "bucket": "other"}
    assert observations.claim(ledger, other["policy_id"], "other", "2025-04-02", payload=other)
    assert policies.recover_claims(path) == {"replayed": 1, "confirmed": 0, "corrupt": 1}
    rows = {row["policy_id"]: row for row in policies.load_policies(path)["policies"]}
    assert rows[args["policy_id"]]["sample_size"] == 1
    assert rows[args["policy_id"]]["evidence_source"] == original
    assert rows[other["policy_id"]]["sample_size"] == 1
    updated = policies.record_measured_outcome(
        **args, realized_R=2.0, source=original, observation_key="next", session="2025-04-03",
    )
    assert updated["sample_size"] == 2
    assert updated["sessions_observed"] == 2


@pytest.mark.parametrize("source", ["isolated_historical_policy_comparison", "historical_replay"])
def test_historical_policy_metadata_cannot_impart_production_authority(tmp_path, source):
    from product import learning_policy_store as policies
    from product.evidence_policy_engine import evaluate_policies

    row = policies.upsert_policy(
        policy_id="SETUP::fixture", dimension="setup", bucket="fixture", sample_size=48,
        expectancy_R=2.0, source=source, path=tmp_path / "policies.json",
        extra={
            "affects_selection": True, "evidence_source": "paper_forward", "production_status": "ACTIVE",
            "confidence": "MEASURED", "policy_id": "OTHER", "live_locked": False,
        },
    )
    assert row["policy_id"] == "SETUP::fixture"
    assert row["evidence_source"] == source
    assert row["production_status"] == EXPERIMENTAL
    assert row["affects_selection"] is False
    assert row["live_locked"] is True
    assert evaluate_policies({"setup_label": "fixture"}, policies=[row])["final_effect"] == "NEUTRAL"
    legacy = {**row, "production_status": ACTIVE, "confidence": "MEASURED", "affects_selection": True}
    assert evaluate_policies({"setup_label": "fixture"}, policies=[legacy])["final_effect"] == "NEUTRAL"


def test_locked_upsert_preserves_pending_evidence_before_rejecting_collision(tmp_path):
    from product import learning_observations as observations
    from product import learning_policy_store as policies

    path = tmp_path / "policies.json"
    ledger = observations.ledger_path_for(path)
    args = dict(policy_id="SETUP::trend", dimension="setup", bucket="trend")
    assert observations.claim(
        ledger, args["policy_id"], "pending", "2025-04-01",
        payload={**args, "realized_R": 2.0, "source": "historical_replay", "extra": {}},
    )
    with pytest.raises(ValueError, match="cannot share a policy"):
        policies.locked_upsert_policy(
            **args, sample_size=100, expectancy_R=2.0, source="paper_forward", path=path,
        )
    row, = policies.load_policies(path)["policies"]
    assert row["sample_size"] == 1
    assert row["evidence_source"] == "historical_replay"
    assert row["affects_selection"] is False
    assert policies.recover_claims(path) == {"replayed": 0, "confirmed": 0, "corrupt": 0}


def test_ordinary_replay_cannot_pass_the_reproduced_history_gate():
    from product.evidence_confidence import confidence_from_policies

    row = {
        "policy_id": "HIST_SETUP::trend", "production_status": ELIGIBLE,
        "historical_reproduced_positive": True, "generation_fingerprint": "current",
        "evidence_source": "historical_replay",
    }
    assert not confidence_from_policies(
        {"setup_label": "trend"}, [row], generation_fingerprint="current",
    )["paper_eligible"]


def test_controlled_mature_observations_abstain_on_sparse_and_contradictory_evidence(tmp_path):
    from datetime import date, timedelta
    from product.learning_policy_store import record_measured_outcome
    from product.evidence_policy_engine import evaluate_policies

    path = tmp_path / "policies.json"
    floors = dict(experimental=2, eligible=4, active=4, sessions_eligible=4, sessions_active=4)

    def observe(index, r):
        return record_measured_outcome(
            policy_id="SETUP::fixture", dimension="setup", bucket="fixture", realized_R=r,
            path=path, session=(date(2025, 4, 1) + timedelta(days=index)).isoformat(),
            observation_key=str(index), floors=floors,
        )

    def effect(row):
        return evaluate_policies({"setup_label": "fixture"}, policies=[row])["final_effect"]

    assert effect(observe(0, 2.0)) == "NEUTRAL"
    assert effect(observe(1, -2.0)) == "NEUTRAL"
    assert effect(observe(2, 2.0)) == "NEUTRAL"
    assert effect(observe(3, -2.0)) == "NEUTRAL"
    for index in range(4, 10):
        confirmed = observe(index, 2.0)
    assert effect(confirmed) == "SUPPORT"
    # A single contradictory observation does not flip an established view.
    assert effect(observe(10, -2.0)) == "SUPPORT"
