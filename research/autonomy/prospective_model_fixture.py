"""Chronological model acceptance exercise using only generated fixture receipts."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from datetime import date, timedelta
from math import log, prod
from statistics import mean

from core.atomic_io import atomic_write_text
from core.runtime_paths import REPO_ROOT
from product.learning_observations import writer_lock
from research.autonomy import economic_ranking as economic
from research.autonomy import prospective_collection as collection
from research.intelligence.data import nse_calendar as calendar

REGIMES = ("persistent", "reversing", "noisy", "contradictory")
WARMUP, WINDOW, PERIODS = 4, 6, 24
UNIVERSE = {"SIMAAA": "A", "SIMBBB": "B", "SIMCCC": "C"}


def _digest(payload):
    return hashlib.sha256(collection._encoded(payload)).hexdigest()


def _commit(root, name, payload):
    path = collection._scratch(root, name)
    serialized = collection._encoded(payload)
    if path.exists():
        if path.read_bytes() != serialized:
            raise ValueError(f"Immutable fixture differs: {name}")
    else:
        atomic_write_text(path, serialized.decode(), durable=True)
    return json.loads(path.read_bytes())


def _outcomes(regime, index, spec):
    rows = {}
    for symbol, feature in UNIVERSE.items():
        if (index + ord(feature)) % 11 == 0:
            rows[symbol] = {"state": "UNFILLED", "gross": None, "cost": None}
            continue
        if regime == "persistent":
            gross = .005 if index < WARMUP and feature == "A" else {"A": .04, "B": -.03, "C": -.01}[feature]
            if index < WARMUP and feature == "B":
                gross = .025
        elif regime == "reversing":
            gross = (.04 if feature == ("A" if index < 10 else "B") else -.03)
        elif regime == "noisy":
            gross = .02 if index < WARMUP and feature == "A" else (.025 if index % 2 else -.025)
        else:
            gross = {"A": .015, "B": -.01, "C": -.02}[feature]
            if index == 9 and feature == "B":
                gross = .18
        rows[symbol] = {"state": "FILLED", "gross": gross, "cost": spec["cost_bps"] / 10_000}
    return rows


def _fit(history, as_of, protocol):
    models = {}
    for feature in UNIVERSE.values():
        eligible, outcomes = [], []
        for receipt in history:
            observed = receipt["observation"]
            if receipt["observation_sha256"] != _digest(observed) or observed["protocol"] != protocol.spec_sha256:
                raise ValueError("Training receipt has invalid observation lineage")
            day = date.fromisoformat(observed["session"])
            end = date.fromisoformat(receipt["settled_session"])
            for symbol, group in observed["features"].items():
                if group == feature:
                    eligible.append((symbol, day))
                    outcomes.append(economic.Outcome(symbol, day, end, **receipt["rows"][symbol]))
        cohort = economic.Cohort("FIXTURE_COUNTERFACTUAL", "group-means-beta-v1", protocol,
                                 tuple(eligible), tuple(outcomes))
        models[feature] = economic.fit_fixture(cohort, as_of=as_of, minimum_periods=WARMUP)
    return models


def _rank(models):
    scores = {symbol: models[group].get("worst_leave_one_period_mean")
              for symbol, group in UNIVERSE.items()}
    return sorted(scores, key=lambda symbol: (scores[symbol] is None, -(scores[symbol] or 0.), symbol))


def _net(row):
    if row["state"] == "MISSING":
        return None
    return row["gross"] - row["cost"] if row["state"] == "FILLED" else 0.


def _metrics(periods, branch):
    returns, brier, losses, entry_brier, positive_given_fill_brier = [], [], [], [], []
    reliability = defaultdict(list)
    profitable_unselected, resolved_unselected = 0, 0
    payoff_errors = []
    fills, entries, unresolved, costs, allocations = 0, 0, 0, 0., 0.
    peak, equity, drawdown = 1., 1., 0.
    for period in periods:
        decision, receipt = period["freeze"], period["receipt"]
        symbol = decision["positions"][branch]
        row = receipt["rows"].get(symbol)
        allocation = decision["allocation"] if symbol else 0.
        allocations += allocation
        entries += int(symbol is not None)
        fills += int(row is not None and row["state"] == "FILLED")
        costs += (row["cost"] or 0.) * allocation if row else 0.
        realized = _net(row) if row else 0.
        if realized is None:
            unresolved += 1
        else:
            reward = realized * allocation
            returns.append(reward)
            equity *= 1 + reward
            peak = max(peak, equity)
            drawdown = max(drawdown, 1 - equity / peak)
        for name, outcome in receipt["rows"].items():
            forecast = decision["forecasts"][branch][UNIVERSE[name]]
            p = forecast.get("positive_opportunity")
            actual = _net(outcome)
            if name != symbol and actual is not None:
                resolved_unselected += 1
                profitable_unselected += int(actual > 0)
            if p is None or actual is None:
                continue
            positive = int(actual > 0)
            executed = outcome["state"] == "FILLED"
            brier.append((p - positive)**2)
            reliability[min(int(p * 5), 4)].append((p, positive))
            payoff_errors.append((forecast["net_payoff_above_cash"] - actual)**2)
            losses.append(-log(p if positive else 1-p))
            entry_brier.append((forecast["entry_probability"] - executed)**2)
            if executed and forecast["positive_given_entry"] is not None:
                positive_given_fill_brier.append((forecast["positive_given_entry"] - positive)**2)
    return {"net_return": None if unresolved else equity - 1,
            "expectancy": None if unresolved else mean(returns),
            "drawdown": None if unresolved else drawdown,
            "brier": mean(brier) if brier else None, "log_loss": mean(losses) if losses else None,
            "entry_brier": mean(entry_brier) if entry_brier else None,
            "payoff_mse": mean(payoff_errors) if payoff_errors else None,
            "profitable_unselected": profitable_unselected, "resolved_unselected": resolved_unselected,
            "scored_forecasts": len(brier), "eligible_forecasts": len(periods) * len(UNIVERSE),
            "reliability": {str(key): {"count": len(values), "forecast_mean": mean(v[0] for v in values),
                                         "positive_fraction": mean(v[1] for v in values)}
                            for key, values in reliability.items()},
            "conditional_brier": mean(positive_given_fill_brier) if positive_given_fill_brier else None,
            "capital_reserved_mean": allocations / len(periods), "turnover_at_entry_notional": fills * 2 * periods[0]["freeze"]["allocation"],
            "cost_sum_as_period_capital_fractions": costs, "submitted": entries, "filled": fills, "unfilled": entries - fills - unresolved, "unresolved": unresolved}


def run_model_fixture(root, regime):
    if regime not in REGIMES:
        raise ValueError("Unknown fixture regime")
    holidays = set(json.loads((REPO_ROOT / "data/nse_holidays.json").read_text()))
    manifest = calendar.load_manifest()
    special = calendar.documented_special_sessions(manifest)
    first = date(2026, 1, 12)
    sessions = [first + timedelta(days=i) for i in range(110)]
    sessions = [d for d in sessions if calendar.is_session(d, holidays) or d.isoformat() in special]
    pairs = [(a, b) for a, b in zip(sessions[::2], sessions[1::2])
             if a.isoformat() not in special and b.isoformat() not in special][:PERIODS]
    if len(pairs) != PERIODS:
        raise ValueError("The fixture execution protocol requires regular sessions")
    spec = {"regime": regime, "source": "FIXTURE_COUNTERFACTUAL", "model": "group-means-beta-v1",
            "warmup": WARMUP, "window": WINDOW, "allocation": .5, "cost_bps": 32,
            "minimum_prior_wins": 3, "minimum_mean_improvement": 0.,
            "selection": "worst_leave_one_period_mean_above_cash", "cash_hurdle": 0.,
            "horizon": 1, "universe": UNIVERSE, "calendar": [[a.isoformat(), b.isoformat()] for a, b in pairs],
            "calendar_generation": _digest(manifest), "holiday_generation": _digest(sorted(holidays))}
    history, periods, trials = [], [], []
    frozen = None
    namespace = f"model-{regime}"
    with writer_lock(collection._scratch(root, namespace)):
        _commit(root, f"{namespace}-protocol.json", spec)
        protocol = economic.Protocol(_digest(spec), spec["horizon"])
        for index, (day, end) in enumerate(pairs):
            observed = _commit(root, f"{namespace}-{index}-observation.json",
                               {"session": day.isoformat(), "protocol": protocol.spec_sha256,
                                "features": UNIVERSE, "source": spec["source"]})
            forecast = {}
            positions = {}
            ranks = {}
            if index >= WARMUP:
                if frozen is None:
                    frozen = _fit(history, day, protocol)
                challenger = _fit(history[-WINDOW:], day, protocol)
                # Previously frozen shadow decisions supply a distinct selection
                # target. A single period cannot authorize a model switch.
                recent = trials[-WINDOW:]
                use_challenger = (None not in recent and sum(x > 0 for x in recent) >= spec["minimum_prior_wins"]
                                  and mean(recent) > spec["minimum_mean_improvement"])
                forecast = {"frozen": frozen, "challenger": challenger,
                            "adaptive": challenger if use_challenger else frozen}
                ranks = {branch: _rank(model) for branch, model in forecast.items()}
                for branch, rank in ranks.items():
                    best = rank[0]
                    score = forecast[branch][UNIVERSE[best]].get("worst_leave_one_period_mean", 0.)
                    positions[branch] = best if score > spec["cash_hurdle"] else None
            freeze = _commit(root, f"{namespace}-{index}-freeze.json",
                             {"observation_sha256": _digest(observed), "allocation": spec["allocation"],
                              "forecasts": forecast, "model_versions": {key: _digest(value) for key, value in forecast.items()},
                              "training_generation": _digest(history), "positions": positions, "ranks": ranks,
                              "affects_selection": False})
            # The synthetic future is requested only after the decision is durable.
            receipt = _commit(root, f"{namespace}-{index}-settled.json",
                              {"observation": observed, "observation_sha256": _digest(observed),
                               "freeze_sha256": _digest(freeze), "settled_session": end.isoformat(),
                               "rows": _outcomes(regime, index, spec)})
            history.append(receipt)
            if forecast:
                periods.append({"freeze": freeze, "receipt": receipt})
                paired = [_net(receipt["rows"][positions[branch]]) if positions[branch] else 0.
                          for branch in ("challenger", "frozen")]
                trials.append(paired[0] - paired[1] if None not in paired else None)
        baseline = [[_net(row) for row in p["receipt"]["rows"].values()] for p in periods]
        basket_return = (prod(1 + mean(rows) * spec["allocation"] for rows in baseline) - 1
                         if all(None not in rows for rows in baseline) else None)
        return _commit(root, f"{namespace}-report.json",
                       {"source": spec["source"], "protocol": protocol.spec_sha256, "promotion_eligible": False,
                        "affects_selection": False, "periods": len(periods), "training_periods": WARMUP,
                        "changed_decisions": sum(p["freeze"]["positions"]["adaptive"] !=
                                                 p["freeze"]["positions"]["frozen"] for p in periods),
                        "frozen": _metrics(periods, "frozen"), "adaptive": _metrics(periods, "adaptive"),
                        "shadow_challenger": _metrics(periods, "challenger"),
                        "equal_weight_return": basket_return, "cash_return": 0.,
                        "receipt_chain": _digest(history)})
