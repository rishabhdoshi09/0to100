"""Economic diagnostic acceptance: each documented failure mode is detected on synthetic books with known truth."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.learning import economics as E


def _books(n=40, names=200, *, skill=0.0, market=0.0, beta_sel=1.0, deployed=1.0, cost=0.0, stop=None, seed=0,
           k=5):
    rng = np.random.default_rng(seed)
    out = []
    idx = [f"N{i}" for i in range(names)]
    for t in range(n):
        beta = pd.Series(rng.uniform(0.5, 1.5, names), index=idx)
        m = market + rng.normal(0, 0.03)
        quality = pd.Series(rng.normal(size=names), index=idx)
        hold = beta * m + skill * quality + rng.normal(0, 0.05, names)
        if beta_sel != 1.0:
            sel = tuple(beta.sort_values(ascending=beta_sel < 1).index[:k])
        else:
            sel = tuple(quality.sort_values(ascending=False).index[:k]) if skill else tuple(rng.choice(idx, k, False))
        realised = None
        if stop is not None:                                  # stops cut losers early and winners never reach far
            realised = hold.clip(lower=-stop, upper=stop * 0.6)
        out.append(E.FormationBook(session=f"2026-{t:04d}", hold=hold, selected=sel, realised=realised, beta=beta,
                                   score=quality, deployed=deployed, turnover=1.0, cost=cost))
    return out


def test_planted_selection_skill_is_seen_against_random_selection():
    d = E.diagnose(_books(skill=0.02, seed=1), n_boot=300)
    assert d["components"]["selection"]["ci_lower"] > 0 and d["random_selection"]["percentile"] > 0.95
    assert not d["evidence"] and d["label"].startswith("ENGINEERING_ONLY")


def test_market_exposure_is_not_skill():
    d = E.diagnose(_books(market=0.02, beta_sel=1.5, seed=2), n_boot=300)
    assert d["components"]["selection"]["mean"] > 0 and "MARKET_EXPOSURE_NOT_SKILL" in d["flags"]


def test_high_win_rate_with_negative_expected_value_is_flagged():
    # small frequent wins, rare large losses, plus costs: win rate > 50%, EV < 0
    books = []
    rng = np.random.default_rng(3)
    for t in range(40):
        hold = pd.Series(np.where(rng.random(100) < 0.75, 0.01, -0.06), index=[f"N{i}" for i in range(100)])
        books.append(E.FormationBook(session=str(t), hold=hold, selected=tuple(hold.index[:10]), cost=0.002))
    d = E.diagnose(books, n_boot=200)
    assert d["win_rate"] > 0.5 and "HIGH_WIN_RATE_NEGATIVE_EV" in d["flags"]


def test_cash_drag_and_costs_are_separated():
    d = E.diagnose(_books(skill=0.005, market=0.01, deployed=0.5, cost=0.00376, seed=4), n_boot=200)
    c = d["components"]
    assert c["cost_drag"]["mean"] == pytest.approx(-0.00376)
    assert c["allocation"]["mean"] < 0 and "CASH_DRAG_DOMINATES" in d["flags"]


def test_accurate_ranking_can_still_lose_money():
    d = E.diagnose(_books(skill=0.002, market=-0.005, cost=0.02, seed=5), n_boot=200)
    assert d["mean_rank_ic"] > 0 and "ACCURATE_BUT_UNPROFITABLE" in d["flags"]


def test_timing_rules_are_measured_against_holding_the_same_names():
    d = E.diagnose(_books(skill=0.01, stop=0.03, seed=6), n_boot=200)
    assert d["components"]["timing"]["mean"] < 0                     # tight stops and capped winners cost money



# ------------------------------------------------ independent review regressions
def test_trivial_cash_drag_does_not_dominate():
    idx = [f"N{i}" for i in range(50)]
    rng = np.random.default_rng(0)
    books = []
    for t in range(20):
        hold = pd.Series(0.01 + rng.normal(0, 0.001, 50), index=idx)
        hold[idx[:5]] = 0.008
        books.append(E.FormationBook(session=str(t), hold=hold, selected=tuple(idx[:5]), deployed=0.99))
    assert "CASH_DRAG_DOMINATES" not in E.diagnose(books, n_boot=100)["flags"]


def test_selected_name_without_outcome_does_not_crash():
    idx = [f"N{i}" for i in range(20)]
    ok = E.FormationBook(session="a", hold=pd.Series(0.01, index=idx), selected=("N0",))
    hold = pd.Series(0.01, index=idx)
    hold["N1"] = np.nan
    gone = E.FormationBook(session="b", hold=hold, selected=("N1",))
    assert E.diagnose([ok, gone, ok, ok, ok], n_boot=50)["formations"] == 4


def test_random_benchmark_never_credits_timing_as_selection():
    idx = [f"N{i}" for i in range(100)]
    rng = np.random.default_rng(1)
    books = []
    for t in range(30):
        hold = pd.Series(rng.normal(0, 0.05, 100), index=idx)
        books.append(E.FormationBook(session=str(t), hold=hold, selected=tuple(rng.choice(idx, 5, replace=False)),
                                     realised=hold + 0.02))
    d = E.diagnose(books, n_boot=100)
    assert d["random_selection"]["percentile"] < 0.95 and d["components"]["timing"]["mean"] > 0.019


def test_zero_alpha_low_beta_book_has_zero_exposure_matched_excess():
    idx = [f"N{i}" for i in range(20)]
    beta = pd.Series(1.0, index=idx)
    beta[idx[:5]] = 0.5
    cash = 0.005
    hold = pd.Series(0.01, index=idx)
    hold[idx[:5]] = cash + 0.5 * (0.01 - cash)
    basket = float(hold.mean())
    hold[idx[:5]] = cash + 0.5 * (basket - cash)
    r = E.decompose(E.FormationBook(session="x", hold=hold, selected=tuple(idx[:5]), beta=beta, cash=cash))
    assert abs(r["exposure_matched_excess"]) < 1e-3


def test_missing_beta_is_unmeasured_not_one():
    books = _books(skill=0.0, market=0.02, seed=9)
    books = [E.FormationBook(session=b.session, hold=b.hold, selected=b.selected) for b in books]
    d = E.diagnose(books, n_boot=100)
    assert "BETA_UNMEASURED" in d["flags"] and d["components"]["exposure_matched_excess"] is None
