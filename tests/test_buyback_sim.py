"""Tender-offer buyback simulator: acceptance arithmetic, tax eras, eligibility, costs and lock-up. Synthetic."""
from __future__ import annotations

from datetime import date

import pytest

from research.auto_research import costs as C
from research.events import buyback_sim as B

OFFER_C = B.Offer(buyback_price=500.0, record_date=date(2026, 11, 13), settlement_date=date(2026, 12, 3),
                  small_entitlement=4 / 57, general_entitlement=10 / 773)
NO_FRICTION = B.Prior(reject_prob=0.0, delay_prob=0.0)


def test_whole_share_entitlement_and_acceptance():
    assert B.accepted_shares(400, 4 / 57, 0.0) == 28                  # floor(28.07)
    assert B.accepted_shares(400, 4 / 57, 0.5) == 28 + 186             # + floor(372 x 0.5)
    assert B.accepted_shares(400, 4 / 57, 1.0) == 400
    assert B.max_small_shares(400.0, buffer=0.10) == 454               # 200000 // 440


def test_tax_eras_follow_the_buyback_date():
    assert B.era(date(2024, 9, 30)) == "A" and B.era(date(2024, 10, 1)) == "B"
    assert B.era(date(2026, 3, 31)) == "B" and B.era(date(2026, 4, 1)) == "C"
    assert B.stcg_rate(date(2024, 7, 22)) == pytest.approx(0.156) and B.stcg_rate(date(2024, 7, 23)) == pytest.approx(0.208)


def _hand(offer, era_rule, n=400, k=100, p0=420.0, p2=400.0):
    tv, sv, bv = k * offer.buyback_price, (n - k) * p2, n * p0
    costs = C.buy_side_cost(bv) + C.sell_side_cost(tv) + C.sell_side_cost(sv)
    deductible = costs - 0.001 * (bv + tv + sv)
    return tv, sv, bv, costs, deductible


def test_era_c_taxes_the_whole_trade_as_short_term_capital_gains():
    t = B.trade(OFFER_C, buy_price=420.0, buy_date=date(2026, 11, 5), shares=400, accepted=100, sale_price=400.0,
                sale_date=date(2026, 12, 4), payout_date=date(2026, 12, 3), prior=NO_FRICTION)
    tv, sv, bv, costs, ded = _hand(OFFER_C, "C")
    cg = (500 - 420) * 100 + (400 - 420) * 300 - ded
    assert t["era"] == "C" and t["tax"] == pytest.approx(0.208 * cg)
    assert t["net"] == pytest.approx(tv + sv - bv - costs - 0.208 * cg)


def test_era_b_taxes_proceeds_as_dividend_and_credits_the_cost_as_a_capital_loss():
    off = B.Offer(500.0, date(2025, 11, 13), date(2025, 12, 3), 4 / 57, 10 / 773)
    t = B.trade(off, buy_price=420.0, buy_date=date(2025, 11, 5), shares=400, accepted=100, sale_price=400.0,
                sale_date=date(2025, 12, 4), payout_date=date(2025, 12, 3), prior=NO_FRICTION)
    tv, sv, bv, costs, ded = _hand(off, "B")
    cg = (400 - 420) * 300 - 420 * 100 - ded                          # a loss: worth 20.8% if it offsets gains
    assert t["era"] == "B" and t["tax"] == pytest.approx(0.30 * 1.04 * tv + 0.208 * cg)
    no_offset = B.trade(off, buy_price=420.0, buy_date=date(2025, 11, 5), shares=400, accepted=100, sale_price=400.0,
                        sale_date=date(2025, 12, 4), payout_date=date(2025, 12, 3),
                        prior=B.Prior(loss_offset_value=0.0))
    assert no_offset["net"] < t["net"]                                 # an unusable loss makes era B worse


def test_era_a_exempts_the_accepted_part():
    off = B.Offer(500.0, date(2023, 11, 13), date(2023, 12, 4), 4 / 57, 10 / 773)
    t = B.trade(off, buy_price=420.0, buy_date=date(2023, 11, 5), shares=400, accepted=100, sale_price=400.0,
                sale_date=date(2023, 12, 5), payout_date=date(2023, 12, 4), prior=NO_FRICTION)
    tv, sv, bv, costs, ded = _hand(off, "A")
    cg = (400 - 420) * 300 - ded
    assert t["era"] == "A" and t["tax"] == pytest.approx(0.156 * cg)  # only the unaccepted part; STCG 15% then


def test_lock_up_and_opportunity_cost():
    t = B.trade(OFFER_C, buy_price=420.0, buy_date=date(2026, 11, 5), shares=400, accepted=400, sale_price=400.0,
                sale_date=date(2026, 12, 4), payout_date=date(2026, 12, 3), prior=NO_FRICTION)
    assert t["days"] == 29 and t["capital_days"] == pytest.approx(t["capital"] * 29)
    assert t["excess_over_risk_free"] == pytest.approx(t["return"] - 0.065 * 29 / 365)


def test_holding_above_the_cap_on_the_record_date_falls_into_the_general_category():
    # 470 shares at 420 = 1.97 lakh at purchase; a strong rise into the record date breaches 2 lakh
    up = B.Prior(drift_to_record=0.10, daily_vol=0.0001, reject_prob=0.0, delay_prob=0.0)
    r = B.simulate(OFFER_C, buy_price=420.0, buy_date=date(2026, 11, 5), shares=470, prior=up, reps=200, seed=1)
    assert r["small_shareholder_share"] == 0.0
    safe = B.simulate(OFFER_C, buy_price=420.0, buy_date=date(2026, 11, 5), shares=B.max_small_shares(420.0 * 1.1),
                      prior=up, reps=200, seed=1)
    assert safe["small_shareholder_share"] == 1.0 and safe["mean_accepted_share"] > r["mean_accepted_share"]


def test_break_even_acceptance_rises_as_the_unaccepted_shares_fall_further():
    kw = dict(buy_price=420.0, buy_date=date(2026, 11, 5), shares=400, prior=NO_FRICTION)
    mild, harsh = (B.break_even_acceptance(OFFER_C, sale_price=p, **kw) for p in (410.0, 360.0))
    assert mild is not None and harsh is not None and harsh > mild
    grid = B.acceptance_grid(OFFER_C, entitlement=4 / 57, sale_price=400.0, **kw)
    nets = [g["net"] for g in grid]
    assert nets == sorted(nets)                                        # more acceptance, more money


def test_purchase_on_the_record_date_is_too_late_and_simulation_is_reproducible():
    with pytest.raises(ValueError):
        B.simulate(OFFER_C, buy_price=420.0, buy_date=date(2026, 11, 13), shares=400)
    a = B.simulate(OFFER_C, buy_price=420.0, buy_date=date(2026, 11, 5), shares=400, reps=500, seed=7)
    b = B.simulate(OFFER_C, buy_price=420.0, buy_date=date(2026, 11, 5), shares=400, reps=500, seed=7)
    assert a == b and 0.0 <= a["prob_loss"] <= 1.0
