"""Experiment selection: underpowered, blocked or repeated proposals are refused before a look is spent."""
from __future__ import annotations

import pytest

from research.autonomy import experiment_selection as ES


def _p(**kw):
    base = dict(proposal_id="X", mechanism="m", information_channel="accounting surprise", mde=0.3,
                alpha_one_sided=0.05, plausible_effect=0.4, plausible_source="prior", cost_drag=0.05,
                required_capabilities=("historical_prices",), data_available=True)
    base.update(kw)
    return ES.Proposal(**base)


def test_power_formula_matches_the_mde_definition():
    # At effect == MDE the power is 80% by construction.
    r = ES.assess(_p(mde=0.5, plausible_effect=0.5))
    assert r["power_at_plausible_effect"] == pytest.approx(0.80, abs=0.005)
    assert ES._z(0.05) == pytest.approx(1.6449, abs=1e-3)


def test_underpowered_proposal_is_rejected_before_a_look():
    r = ES.assess(_p(mde=0.7, alpha_one_sided=0.05 / 6, plausible_effect=0.25))
    assert r["verdict"] == "REJECT_UNDERPOWERED" and r["power_at_plausible_effect"] < 0.5


def test_blocked_data_permission_repeat_and_costs_are_refused_in_that_order():
    assert ES.assess(_p(data_available=False))["verdict"] == "BLOCKED_DATA"
    assert ES.assess(_p(required_capabilities=("financial_statements",)),
                     permitted_capabilities=frozenset({"historical_prices"}))["verdict"] == "BLOCKED_PERMISSION"
    assert ES.assess(_p(information_channel="price pattern",
                        prior_negative_channels=("price pattern",)))["verdict"] == "REJECT_REPEAT"
    assert ES.assess(_p(cost_drag=0.5))["verdict"] == "REJECT_UNECONOMIC"
    assert ES.assess(_p(looks_available=0))["verdict"] == "NO_BUDGET"


def test_candidates_rank_by_decisiveness_after_costs():
    strong = _p(proposal_id="S", mde=0.2, plausible_effect=0.4)
    weak = _p(proposal_id="W", mde=0.35, plausible_effect=0.4)
    ranked = ES.rank([weak, strong, _p(proposal_id="B", data_available=False)])
    assert [r["proposal"]["proposal_id"] for r in ranked] == ["S", "W", "B"]
    assert ranked[0]["priority"] > ranked[1]["priority"] > 0 and ranked[2]["priority"] == 0


# ---------------------------------------------------------------- review 9 (QT-07)
def test_default_rank_requires_established_permission():
    """QT-07: with no explicit permission set the registry decides; absent permission is BLOCKED."""
    row = ES.rank([_p(required_capabilities=("financial_statements",))])[0]
    assert row["verdict"] == "BLOCKED_PERMISSION"
    assert ES.assess(_p(required_capabilities=("financial_statements",)))["verdict"] == "BLOCKED_PERMISSION"
    assert ES.assess(_p(required_capabilities=("historical_prices",)))["verdict"] == "CANDIDATE"
    assert "financial_statements" not in ES.registry_permitted_capabilities()
