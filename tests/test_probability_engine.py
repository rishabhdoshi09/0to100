"""Probability engine: settled outcomes only, chronological, session-clustered, gated. Synthetic data only."""
from __future__ import annotations

import json
import math
import random
from datetime import date, timedelta
from pathlib import Path

import pytest

from product import probability_engine as pe
from product.probability_engine import OutcomeRecord, TradePlan

FAM = "sim:h10:be2:gap"


def _sessions(n: int, start: date = date(2030, 1, 7)) -> list[date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def _book(n_sessions=20, per_session=6, seed=7, p_fill=0.7, p_win=0.4, strata=None, kind=False, mae=False):
    rng = random.Random(seed)
    recs = []
    for s in _sessions(n_sessions):
        for i in range(per_session):
            filled = rng.random() < p_fill
            r = None
            if filled:
                r = 1.9 if rng.random() < p_win else -1.05
            recs.append(OutcomeRecord(
                family=FAM, session=s, symbol=f"S{i}", filled=filled, r_net=r,
                positive=bool(r and r > 0), settled_on=s + timedelta(days=16),
                outcome_kind=(("WIN" if r and r > 0 else "LOSS") if filled else "NO_FILL") if kind else None,
                mae_r=(0.4 if filled else None) if mae else None,
                strata={"entry_state": (strata or ["near_setup"])[i % len(strata or ["near_setup"])]}))
    return recs


def _plan(decision=date(2030, 6, 3), **kw):
    return TradePlan(entry=100.0, stop=95.0, target=110.0, decision_date=decision, **kw)


# ---------------------------------------------------------------- maths
def test_beta_cdf_and_ppf_match_closed_forms():
    assert pe.beta_cdf(0.3, 1, 1) == pytest.approx(0.3, abs=1e-9)
    assert pe.beta_cdf(0.5, 4, 4) == pytest.approx(0.5, abs=1e-9)
    assert pe.beta_cdf(0.2, 2, 1) == pytest.approx(0.04, abs=1e-9)        # x^2
    assert pe.beta_ppf(0.95, 1, 1) == pytest.approx(0.95, abs=1e-6)
    assert pe.beta_ppf(0.5, 0.5, 0.5) == pytest.approx(0.5, abs=1e-6)


def test_weekdays_between_counts_only_weekdays_after_the_start():
    fri, mon = date(2030, 1, 4), date(2030, 1, 7)
    assert pe.weekdays_between(fri, mon) == 1
    assert pe.weekdays_between(mon, mon) == 0
    assert pe.weekdays_between(mon, mon + timedelta(days=14)) == 10


def test_same_session_outcomes_count_once_and_independent_ones_fully():
    clusters = [d for d in range(10) for _ in range(8)]
    identical = [float(d % 2) for d in clusters]                        # every trade copies its day
    n_eff, icc = pe.clustered_n_eff(identical, clusters)
    assert icc == pytest.approx(1.0) and n_eff == pytest.approx(10.0)
    rng = random.Random(1)
    indep = [float(rng.random() < 0.5) for _ in clusters]
    n_eff2, _ = pe.clustered_n_eff(indep, clusters)
    assert n_eff2 > 40                                                     # ICC ~ 0 (sampling noise only)
    assert pe.clustered_n_eff([1.0, 0.0], ["a", "a"])[0] == 1.0             # one session: n_eff = 1


# ---------------------------------------------------------------- gating
def test_thin_evidence_is_unavailable_with_a_reason_and_no_number():
    few = _book(n_sessions=4, per_session=12)                               # 48 outcomes, 4 sessions
    out = pe.estimate(_plan(), few)
    for name in ("p_fill", "p_net_R_positive_given_fill", "expected_net_R_given_fill", "q05_net_R"):
        q = out["quantities"][name]
        assert q["status"] == "UNAVAILABLE" and q["value"] is None
        assert "distinct sessions" in q["reason"]
    assert out["quantities"]["p_fill"]["credible_interval"] is None
    tiny = _book(n_sessions=12, per_session=2)                              # 24 outcomes
    assert "settled outcomes" in pe.estimate(_plan(), tiny)["quantities"]["p_fill"]["reason"]


def test_every_quantity_carries_provenance():
    out = pe.estimate(_plan(), _book())
    q = out["quantities"]["p_net_R_positive_given_fill"]
    for key in ("n", "n_eff", "sessions", "prior", "method", "as_of", "status"):
        assert key in q
    assert q["prior"].startswith("Jeffreys") and q["as_of"] == "2030-06-03"


# ---------------------------------------------------------------- chronology
def test_outcomes_inside_the_embargo_or_settled_later_are_never_read():
    base = _book()
    plan = _plan()
    ref = pe.estimate(plan, base)
    poison = []
    for s in (plan.decision_date, plan.decision_date - timedelta(days=3), plan.decision_date + timedelta(days=5)):
        for i in range(50):
            poison.append(OutcomeRecord(family=FAM, session=s, symbol=f"P{i}", filled=True, r_net=5.0,
                                        positive=True, settled_on=s, strata={"entry_state": "near_setup"}))
    old_but_late = [OutcomeRecord(family=FAM, session=date(2030, 1, 7), symbol=f"L{i}", filled=True, r_net=5.0,
                                  positive=True, settled_on=plan.decision_date, strata={})
                    for i in range(50)]
    out = pe.estimate(plan, base + poison + old_but_late)
    assert out["eligible_outcomes"] == ref["eligible_outcomes"]
    assert out["quantities"] == ref["quantities"]


def test_other_rulebooks_and_mismatched_horizons_never_pool():
    other = [OutcomeRecord(**{**r.__dict__, "family": "sim:h5:be2:gap"}) for r in _book()]
    out = pe.estimate(_plan(), other)
    assert out["eligible_outcomes"] == 0 and out["status"] == "UNAVAILABLE"
    bad = pe.estimate(_plan(horizon_sessions=5), _book())
    assert bad["status"] == "UNAVAILABLE" and "horizon" in bad["reason"]
    inv = pe.estimate(TradePlan(entry=100, stop=101, target=110, decision_date=date(2030, 6, 3)), _book())
    assert "invalid plan levels" in inv["reason"]


# ---------------------------------------------------------------- values
def test_sufficient_evidence_yields_consistent_values():
    recs = _book(n_sessions=25, per_session=8)
    out = pe.estimate(_plan(), recs)
    q = out["quantities"]
    elig = pe.eligible(recs, date(2030, 6, 3), 10, FAM)
    filled = [r for r in elig if r.filled]
    assert q["p_fill"]["status"] == "AVAILABLE"
    assert abs(q["p_fill"]["value"] - len(filled) / len(elig)) < 0.03
    lo, hi = q["p_fill"]["credible_interval"]
    assert lo < q["p_fill"]["value"] < hi
    mean_r = sum(r.r_net for r in filled) / len(filled)
    assert q["expected_net_R_given_fill"]["value"] == pytest.approx(mean_r, abs=1e-4)
    assert q["mean_gain_given_win_R"]["value"] == pytest.approx(1.9)
    assert q["mean_loss_given_loss_R"]["value"] == pytest.approx(1.05)
    assert q["breakeven_win_rate_empirical"]["value"] == pytest.approx(1.05 / 2.95, abs=1e-4)
    assert q["q05_net_R"]["value"] == pytest.approx(-1.05)
    assert q["expected_shortfall_05_R"]["value"] == pytest.approx(-1.05)
    assert q["expected_net_R_per_plan"]["value"] == pytest.approx(
        q["p_fill"]["value"] * q["expected_net_R_given_fill"]["value"], abs=1e-3)
    assert out["breakeven_win_rate_planned"]["value"] == pytest.approx(1 / 3, abs=1e-4)
    # not recorded by the source -> UNAVAILABLE, never guessed
    assert q["p_target_before_stop"]["status"] == "UNAVAILABLE"
    assert q["expected_adverse_excursion_R"]["status"] == "UNAVAILABLE"


def test_extra_costs_reduce_expectancy_and_raise_the_planned_breakeven():
    recs = _book(n_sessions=25, per_session=8)
    a = pe.estimate(_plan(), recs)
    b = pe.estimate(_plan(extra_cost_R=0.1), recs)
    assert b["quantities"]["expected_net_R_given_fill"]["value"] == pytest.approx(
        a["quantities"]["expected_net_R_given_fill"]["value"] - 0.1, abs=1e-4)
    assert b["breakeven_win_rate_planned"]["value"] > a["breakeven_win_rate_planned"]["value"]


def test_target_hit_and_mae_are_estimated_when_the_source_records_them():
    out = pe.estimate(_plan(), _book(n_sessions=25, per_session=8, kind=True, mae=True))
    assert out["quantities"]["p_target_before_stop"]["status"] == "AVAILABLE"
    assert out["quantities"]["expected_adverse_excursion_R"]["value"] == pytest.approx(0.4)


def test_a_small_stratum_is_shrunk_toward_the_pooled_rate():
    recs = _book(n_sessions=25, per_session=8, strata=["a", "b", "c", "d"])
    # a tiny, lucky stratum: 3 wins out of 3 on one day
    day = _sessions(25)[5]
    recs += [OutcomeRecord(family=FAM, session=day, symbol=f"Z{i}", filled=True, r_net=1.9, positive=True,
                           settled_on=day + timedelta(days=16), strata={"entry_state": "lucky"}) for i in range(3)]
    q = pe.estimate(_plan(strata={"entry_state": "lucky"}), recs)["quantities"]["p_net_R_positive_given_fill"]
    assert q["status"] == "AVAILABLE" and q["scope"] == "stratum"
    assert q["pooled"] <= q["value"] < 0.75                                 # raw cell rate is 1.0
    unseen = pe.estimate(_plan(strata={"entry_state": "never"}), recs)["quantities"]["p_net_R_positive_given_fill"]
    assert unseen["value"] == pytest.approx(unseen["pooled"], abs=1e-4)


# ---------------------------------------------------------------- ledger adapter
def _row(sym, day, cls, r=None, spec=FAM, ret=None, settled="2030-02-01T10:00:00+00:00", entry=100.0):
    lo = None if settled is None else {"settled_at": settled, "forward_return_pct": ret, "eval_spec": spec,
                                       "counterfactual_R": r, "provenance": "COUNTERFACTUAL", "not_pnl": True}
    return {"symbol": sym, "market_timestamp": day, "entry": entry, "stop": 95.0, "target": 110.0,
            "setup": "Watch", "entry_state": "watch", "counterfactual_classification": cls, "later_outcome": lo}


def test_ledger_rows_are_normalized_and_exclusions_named(tmp_path: Path):
    rows = [
        _row("AAA", "2030-01-07", "MISSED_WINNER", 1.8),
        _row("AAA", "2030-01-07", "MISSED_WINNER", 1.8),                    # later cycle: duplicate
        _row("BBB", "2030-01-07", "NOT_TRIGGERED", 0.0),
        _row("CCC", "2030-01-07", "UNMEASURED", None),
        _row("DDD", "2030-01-07", None, None, settled=None),
        _row("EEE", "2030-01-07", "MISSED_WINNER", None, spec=None, ret=3.2),  # legacy close-to-close
    ]
    path = tmp_path / "ledger.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n")
    before = path.read_bytes()
    recs, acc = pe.load_forward_ledger(path)
    assert path.read_bytes() == before                                      # read-only
    assert acc["families"] == {FAM: 2, pe.LEGACY_FAMILY: 1}
    assert sum(acc["excluded"].values()) == 4 and acc["rows_read"] == 7
    by = {r.symbol: r for r in recs}
    assert by["AAA"].filled and by["AAA"].r_net == 1.8
    assert by["BBB"].filled is False and by["BBB"].r_net is None
    assert by["EEE"].filled is None and by["EEE"].r_net is None and by["EEE"].positive is True


# ---------------------------------------------------------------- evaluator
def test_scores_have_known_values():
    assert pe.brier([0.5, 0.5], [1, 0]) == pytest.approx(0.25)
    assert pe.log_loss([0.5, 0.5], [1, 0]) == pytest.approx(math.log(2))
    table = pe.reliability_table([0.05, 0.15, 0.95], [0, 0, 1])
    assert [b["n"] for b in table] == [1, 1, 1]


def test_calibration_slope_is_near_one_for_calibrated_forecasts():
    rng = random.Random(3)
    ps = [rng.uniform(0.05, 0.95) for _ in range(4000)]
    ys = [1 if rng.random() < p else 0 for p in ps]
    cal = pe.calibration_slope_intercept(ps, ys)
    assert cal["status"] == "AVAILABLE"
    assert abs(cal["slope"] - 1) < 0.15 and abs(cal["intercept"]) < 0.15
    assert pe.calibration_slope_intercept([0.3] * 50, ys[:50])["status"] == "UNAVAILABLE"


def test_rolling_evaluation_is_chronological_and_skips_open_windows():
    recs = _book(n_sessions=40, per_session=6)
    ev = pe.evaluate_rolling(recs, FAM, horizon=10, target="p_fill")
    assert ev["forecasts"] > 0 and ev["brier_skill_vs_base"] is not None
    snap = max(r.settled_on for r in recs)
    for row in ev["per_session"]:
        s = date.fromisoformat(row["session"])
        if pe.weekdays_between(s, snap) <= 12:
            assert "window still open" in row["skipped"]
        if "train_n" in row and row.get("train_n"):
            assert row["train_n"] == len([r for r in pe.eligible(recs, s, 10)])


def test_product_module_does_not_import_research_or_score_inputs():
    import ast

    tree = ast.parse(Path(pe.__file__).read_text())
    mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not any(m == "research" or m.startswith("research.") for m in mods)
    assert "score" not in TradePlan.__dataclass_fields__
