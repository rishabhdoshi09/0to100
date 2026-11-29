from dataclasses import replace
from datetime import date, timedelta

import pytest

from research.autonomy.economic_ranking import Cohort, Outcome, Protocol, estimate, rank_fixture


AS_OF = date(2025, 3, 1)
PROTOCOL = Protocol("a" * 64, 5)


def cohort(gross, *, missing=False):
    outcomes = []
    for index, payoff in enumerate(gross):
        day = date(2025, 1, 1) + timedelta(days=10 * index)
        end = day + timedelta(days=7)
        outcomes.extend([
            Outcome("filled", day, end, "FILLED", payoff, .01),
            Outcome("other", day, end, "MISSING" if missing else "UNFILLED"),
        ])
    return Cohort("FIXTURE_COUNTERFACTUAL", "v1", PROTOCOL,
                  tuple((o.identity, o.formation) for o in outcomes), tuple(outcomes))


def test_economic_order_can_reverse_hit_rate_order():
    high_hit_rate = cohort([.02, .02, .02])
    higher_payoff = cohort([.11, .11, -.02])
    reports = dict(rank_fixture({"heuristic_favorite": high_hit_rate, "economic": higher_payoff},
                                as_of=AS_OF, minimum_periods=3, cash_hurdle=.005))
    assert list(reports) == ["economic", "heuristic_favorite"]
    assert reports["economic"]["entry_frequency"] == .5
    assert reports["economic"]["positive_net_given_fill_frequency"] == pytest.approx(2 / 3)
    assert reports["economic"]["net_payoff_above_cash"] == pytest.approx(.17 / 6 - .005)
    assert reports["economic"]["downside_contribution"] == pytest.approx(-.03 / 6)
    assert reports["economic"]["affects_selection"] is False


def test_missing_sparse_or_recent_outlier_cannot_imply_reliable_prediction():
    assert estimate(cohort([.02, .02, .02], missing=True), as_of=AS_OF,
                    minimum_periods=3)["status"] == "UNMEASURED"
    assert estimate(cohort([.02, .02, .02]), as_of=AS_OF, minimum_periods=4)["status"] == "UNMEASURED"
    summary = estimate(cohort([-.02, -.02, .40]), as_of=AS_OF, minimum_periods=3)
    assert summary["net_payoff_above_cash"] > 0 > summary["worst_leave_one_period_mean"]
    assert summary["status"] == "DESCRIPTIVE_ONLY"


def test_rejects_incomplete_denominator_future_overlap_and_real_ranking():
    base = cohort([.02, .02, .02])
    with pytest.raises(ValueError, match="denominator"):
        estimate(replace(base, outcomes=base.outcomes[:-1]), as_of=AS_OF, minimum_periods=3)
    with pytest.raises(ValueError, match="matured"):
        estimate(base, as_of=base.outcomes[-1].matured, minimum_periods=3)
    overlap = replace(base.outcomes[0], matured=base.outcomes[2].formation)
    with pytest.raises(ValueError, match="overlap"):
        estimate(replace(base, outcomes=(overlap, *base.outcomes[1:])), as_of=AS_OF, minimum_periods=3)
    with pytest.raises(ValueError, match="fixture-only"):
        rank_fixture({"real": replace(base, source="PROSPECTIVE_COUNTERFACTUAL")},
                     as_of=AS_OF, minimum_periods=3)
    with pytest.raises(ValueError, match="common execution"):
        rank_fixture({"first": base, "second": replace(base, protocol=Protocol("b" * 64, 5))},
                     as_of=AS_OF, minimum_periods=3)


def test_ranking_refuses_pruned_denominator_and_verifies_no_fill_economics():
    base = cohort([.02, .02, .02])
    smaller = replace(base, eligible=base.eligible[1:], outcomes=base.outcomes[1:])
    with pytest.raises(ValueError, match="denominator"):
        rank_fixture({"base": base, "smaller": smaller}, as_of=AS_OF, minimum_periods=3)
    unfilled = replace(base, outcomes=tuple(replace(row, state="UNFILLED", gross=None, cost=None)
                                           for row in base.outcomes))
    result = estimate(unfilled, as_of=AS_OF, minimum_periods=3, cash_hurdle=.005)
    assert result["entry_frequency"] == 0
    assert result["positive_net_given_fill_frequency"] is None
    assert result["net_payoff_above_cash"] == -.005
