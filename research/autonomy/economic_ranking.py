"""Isolated comparison of net economic payoff across frozen decision cohorts.

This module has no production caller or permission to emit recommendations.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import fsum, isfinite
from statistics import mean
from typing import Literal


@dataclass(frozen=True)
class Protocol:
    """One exact geometry, cost, horizon, liquidity and execution specification."""

    spec_sha256: str
    horizon: int

    def __post_init__(self):
        if (len(self.spec_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.spec_sha256)
                or self.horizon <= 0):
            raise ValueError("Invalid frozen execution protocol")


@dataclass(frozen=True)
class Outcome:
    identity: str
    formation: date
    matured: date
    state: Literal["FILLED", "UNFILLED", "MISSING"]
    gross: float | None = None
    cost: float | None = None


@dataclass(frozen=True)
class Cohort:
    source: Literal["FIXTURE_COUNTERFACTUAL", "HISTORICAL_COUNTERFACTUAL", "PROSPECTIVE_COUNTERFACTUAL"]
    model_version: str
    protocol: Protocol
    # Frozen full denominator, including rejected, unranked and eventually missing rows.
    eligible: tuple[tuple[str, date], ...]
    outcomes: tuple[Outcome, ...]


def estimate(cohort: Cohort, *, as_of: date, minimum_periods: int, cash_hurdle: float = 0.) -> dict:
    """Summarize nonoverlapping, matured formation cohorts in capital-return units.

    Equal-weight dates before averaging. The worst leave-one-period mean is an
    empirical sensitivity diagnostic. It has no confidence-level interpretation.
    The cash hurdle is the frozen opportunity cost per allocated horizon.
    """
    if cohort.source not in {"FIXTURE_COUNTERFACTUAL", "HISTORICAL_COUNTERFACTUAL",
                              "PROSPECTIVE_COUNTERFACTUAL"} or not cohort.model_version:
        raise ValueError("Unsupported research source or missing model version")
    if minimum_periods < 3 or not isfinite(cash_hurdle) or cash_hurdle < 0:
        raise ValueError("Invalid comparison criteria")
    expected = set(cohort.eligible)
    outcomes = {(o.identity, o.formation): o for o in cohort.outcomes}
    if len(expected) != len(cohort.eligible) or len(outcomes) != len(cohort.outcomes) or expected != outcomes.keys():
        raise ValueError("Outcome identities must match the frozen eligible denominator exactly")

    dates: dict[date, list[Outcome]] = {}
    for row in cohort.outcomes:
        if not row.formation < row.matured < as_of:
            raise ValueError("Outcome has not matured before the decision")
        if row.state == "FILLED":
            if (row.gross is None or row.cost is None or not isfinite(row.gross)
                    or not isfinite(row.cost) or row.cost < 0 or not isfinite(row.gross - row.cost)):
                raise ValueError("Filled outcomes need finite gross return and nonnegative costs")
        elif row.state not in {"MISSING", "UNFILLED"} or row.gross is not None or row.cost is not None:
            raise ValueError("Nonfills and missing outcomes cannot carry fills")
        dates.setdefault(row.formation, []).append(row)

    last_maturity = date.min
    for day, rows in sorted(dates.items()):
        if day <= last_maturity:
            raise ValueError("Formation periods overlap")
        last_maturity = max(row.matured for row in rows)

    missing = sum(row.state == "MISSING" for row in cohort.outcomes)
    filled = sum(row.state == "FILLED" for row in cohort.outcomes)
    report = {"status": "UNMEASURED", "source": cohort.source, "model_version": cohort.model_version,
              "protocol": cohort.protocol.spec_sha256, "horizon": cohort.protocol.horizon,
              "eligible": len(expected), "periods": len(dates), "missing": missing,
              "filled": filled, "unfilled": len(expected) - missing - filled,
              "promotion_eligible": False, "affects_selection": False}
    if missing or len(dates) < minimum_periods:
        return report

    net = {day: [row.gross - row.cost for row in rows if row.state == "FILLED"]
           for day, rows in dates.items()}
    fill_rates = [len(net[day]) / len(rows) for day, rows in dates.items()]
    positive_rates = [sum(value > 0 for value in net[day]) / len(rows) for day, rows in dates.items()]
    payoffs = [sum(net[day]) / len(rows) - cash_hurdle for day, rows in dates.items()]
    downside = [sum(min(value, 0.) for value in net[day]) / len(rows) for day, rows in dates.items()]
    worst_leave_one = (fsum(payoffs) - max(payoffs)) / (len(payoffs) - 1)
    entry_frequency = mean(fill_rates)
    return {**report, "status": "DESCRIPTIVE_ONLY", "entry_frequency": entry_frequency,
            "positive_net_given_fill_frequency": mean(positive_rates) / entry_frequency if filled else None,
            "net_payoff_above_cash": mean(payoffs), "downside_contribution": mean(downside),
            "worst_leave_one_period_mean": worst_leave_one}


def rank_fixture(cohorts: dict[str, Cohort], *, as_of: date, minimum_periods: int,
                 cash_hurdle: float = 0.) -> list[tuple[str, dict]]:
    """Exercise ordering only on fixtures. Real evidence needs independent validation."""
    if any(cohort.source != "FIXTURE_COUNTERFACTUAL" for cohort in cohorts.values()):
        raise ValueError("Economic ranking is fixture-only")
    if len({(cohort.protocol, cohort.model_version, frozenset(cohort.eligible))
            for cohort in cohorts.values()}) > 1:
        raise ValueError("Ranking requires a common execution protocol and frozen eligible denominator")
    reports = [(key, estimate(cohort, as_of=as_of, minimum_periods=minimum_periods,
                              cash_hurdle=cash_hurdle)) for key, cohort in cohorts.items()]
    return sorted(reports, key=lambda item: (-item[1].get("worst_leave_one_period_mean", float("-inf")), item[0]))


def fit_fixture(cohort: Cohort, *, as_of: date, minimum_periods: int) -> dict:
    """Fit a group mean and add-one Bernoulli reference models on matured fixtures."""
    if cohort.source != "FIXTURE_COUNTERFACTUAL":
        raise ValueError("Market model fitting requires an authorized research protocol")
    report = estimate(cohort, as_of=as_of, minimum_periods=minimum_periods)
    if report["status"] != "DESCRIPTIVE_ONLY":
        return report
    wins = sum(o.state == "FILLED" and o.gross > o.cost for o in cohort.outcomes)
    # Unit Dirichlet prior on no entry, nonpositive fill and positive fill.
    return {**report, "entry_probability": (report["filled"] + 2) / (report["eligible"] + 3),
            "positive_given_entry": (wins + 1) / (report["filled"] + 2),
            "positive_opportunity": (wins + 1) / (report["eligible"] + 3),
            "payoff_given_entry": (report["net_payoff_above_cash"] / report["entry_frequency"]
                                   if report["filled"] else None)}
