"""Tender-offer buyback simulator for a small Indian shareholder (research only; no orders, no recommendation).

A listed company buying back shares by TENDER OFFER (SEBI Buy-Back Regulations) reserves 15% of the offer (or the
small holders' proportionate entitlement, if higher) for SMALL SHAREHOLDERS: those whose holding on the record
date is worth at most Rs 2 lakh at that day's close on the exchange with the highest volume. A small holder's
ENTITLEMENT ratio is usually several times the general one (FDC, Nov 2026: 4 for every 57 vs 10 for every 773),
and shares tendered above entitlement are accepted in proportion to the capacity other holders leave unused.
The opportunity: buy at most Rs 2 lakh before the record date, tender, receive the buyback price on the accepted
part, take back and sell the unaccepted part. The risks: the final acceptance is unknown until after the tender,
the unaccepted shares usually fall back after the record date, the capital is locked up for weeks, and tax
depends on the rule era.

Facts verified on the FDC Letter of Offer (SEBI, Nov 2026, section 22 and the schedule):
- public announcement -> record date about 15 days -> tender 5 working days -> settlement and return of
  unaccepted shares about 5 working days after the close (FDC: 29 Oct, 13 Nov, 19-26 Nov, 3 Dec);
- settlement through the exchange mechanism: securities transaction tax applies to the accepted shares;
- TAX ERAS by the buyback (settlement) date:
  A. before 1 Oct 2024: tax paid by the company; proceeds exempt for the shareholder (no gain, no loss on the
     accepted shares);
  B. 1 Oct 2024 - 31 Mar 2026: proceeds taxed in full as a deemed dividend at the shareholder's slab rate; the
     cost of the accepted shares becomes a capital loss;
  C. from 1 Apr 2026 (Income-tax Act 2025): capital gains on (buyback price - cost): STCG 20% if held 12 months
     or less, LTCG 12.5% above Rs 1.25 lakh; plus surcharge and 4% cess; no TDS for residents.
  Short-term capital gains on listed equity: 15% before 23 Jul 2024, 20% from then.

Information discipline (ChatGPT audit QT-EVENT-01): ``Offer`` holds what is known at the public announcement;
the entitlement ratio is known only after the record date and the final acceptance only after the tender, so the
simulator draws both from priors unless they are given. The default acceptance prior is a PLACEHOLDER until the
historical study (post-offer announcements of final acceptance by category) replaces it; every summary therefore
also reports the result across a grid of acceptance outcomes and the break-even acceptance.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from research.auto_research import costs as C

SMALL_CAP_INR = 200_000.0
CESS = 0.04
ERA_B_START, ERA_C_START = date(2024, 10, 1), date(2026, 4, 1)
STCG_20_FROM = date(2024, 7, 23)


@dataclass(frozen=True)
class Offer:
    """Terms known at the public announcement (plus the ratios, once the letter of offer is out)."""
    buyback_price: float
    record_date: date
    settlement_date: date                       # scheduled payment and return of unaccepted shares
    small_entitlement: float | None = None      # known after the record date; None = draw from the prior
    general_entitlement: float | None = None


@dataclass(frozen=True)
class Prior:
    """What is uncertain at entry. Defaults are PLACEHOLDERS, not estimates."""
    small_entitlement: tuple = (0.03, 0.12)    # uniform range, if the offer does not state it
    general_entitlement: tuple = (0.005, 0.03)
    extra_acceptance_beta: tuple = (1.0, 3.0)  # share of the shares above entitlement that is accepted
    daily_vol: float = 0.02
    drift_to_record: float = 0.0               # total log drift from purchase to record date
    drift_after_record: float = -0.03          # total log drift from record date to the sale of unaccepted shares
    reject_prob: float = 0.01                  # tender rejected (documents, wrong account): everything returned
    delay_prob: float = 0.10                   # settlement later than scheduled
    delay_days: tuple = (1, 5)
    slab_rate: float = 0.30                    # era B: shareholder's marginal slab rate before cess
    loss_offset_value: float = 1.0             # share of a capital loss that offsets other gains (0..1)
    risk_free: float = 0.065                   # annual opportunity cost of the locked capital
    brokerage_per_leg: float = 0.0


def era(buyback_date: date) -> str:
    return "A" if buyback_date < ERA_B_START else "B" if buyback_date < ERA_C_START else "C"


def stcg_rate(sale_date: date) -> float:
    return (0.20 if sale_date >= STCG_20_FROM else 0.15) * (1 + CESS)


def max_small_shares(price: float, buffer: float = 0.10) -> int:
    """Largest holding that stays under the small-shareholder cap if the record-date close is up to ``buffer``
    above ``price``."""
    return int(SMALL_CAP_INR // (price * (1 + buffer)))


def accepted_shares(n: int, entitlement: float, extra_acceptance: float) -> int:
    """Whole shares: the entitlement (rounded down) plus the accepted share of the rest (rounded down)."""
    e = math.floor(n * entitlement + 1e-9)
    return e + math.floor((n - e) * extra_acceptance + 1e-9)


def trade(offer: Offer, *, buy_price: float, buy_date: date, shares: int, accepted: int, sale_price: float,
          sale_date: date, payout_date: date, prior: Prior = Prior()) -> dict:
    """Deterministic outcome once the acceptance and the sale price of the unaccepted shares are known."""
    if not 0 <= accepted <= shares:
        raise ValueError("accepted must be between 0 and shares")
    b = prior.brokerage_per_leg
    unacc = shares - accepted
    buy_value, tender_value, sale_value = shares * buy_price, accepted * offer.buyback_price, unacc * sale_price
    cost_buy = C.buy_side_cost(buy_value, brokerage=b)
    cost_tender = C.sell_side_cost(tender_value, brokerage=b) if accepted else 0.0
    cost_sale = C.sell_side_cost(sale_value, brokerage=b) if unacc else 0.0
    costs = cost_buy + cost_tender + cost_sale
    stt = C._STT * (buy_value + tender_value + sale_value)
    deductible = costs - stt                                     # STT is not deductible from capital gains
    gross = tender_value + sale_value - buy_value
    r = stcg_rate(sale_date)
    the_era = era(offer.settlement_date)
    cg_unacc = (sale_price - buy_price) * unacc
    if the_era == "A":
        cg, dividend_tax = cg_unacc, 0.0                         # accepted part exempt, no loss allowed
    elif the_era == "B":
        cg = cg_unacc - accepted * buy_price                     # cost of accepted shares becomes a capital loss
        dividend_tax = prior.slab_rate * (1 + CESS) * tender_value
    else:
        cg = cg_unacc + (offer.buyback_price - buy_price) * accepted
        dividend_tax = 0.0
    cg -= deductible
    cg_tax = r * cg if cg >= 0 else r * cg * prior.loss_offset_value   # a usable loss is worth a tax saving
    tax = dividend_tax + cg_tax
    net = gross - costs - tax
    capital = buy_value + cost_buy
    days = max((max(payout_date, sale_date) - buy_date).days, 1)
    ret = net / capital
    return {"era": the_era, "accepted": accepted, "unaccepted": unacc, "gross": gross, "costs": costs, "tax": tax,
            "net": net, "capital": capital, "days": days, "capital_days": capital * days, "return": ret,
            "annualised": (1 + ret) ** (365.0 / days) - 1 if ret > -1 else -1.0,
            "excess_over_risk_free": ret - prior.risk_free * days / 365.0}


def _trading_days(a: date, b: date) -> int:
    return max(int(np.busday_count(a, b)), 0)


def simulate(offer: Offer, *, buy_price: float, buy_date: date, shares: int, prior: Prior = Prior(),
             reps: int = 20000, seed: int = 0, sell_lag_days: int = 1) -> dict:
    """Monte Carlo over the record-date price (eligibility), entitlement, acceptance, rejection, settlement delay
    and the sale price of the unaccepted shares. Returns the distribution of net results."""
    if buy_date >= offer.record_date:
        raise ValueError("with T+1 settlement the purchase must be on or before the trading day before the record date")
    rng = np.random.default_rng(seed)
    d1 = max(_trading_days(buy_date, offer.record_date), 1)
    pr = buy_price * np.exp(prior.drift_to_record + prior.daily_vol * math.sqrt(d1) * rng.standard_normal(reps))
    small = shares * pr <= SMALL_CAP_INR
    e_small = (np.full(reps, offer.small_entitlement) if offer.small_entitlement is not None
               else rng.uniform(*prior.small_entitlement, reps))
    e_gen = (np.full(reps, offer.general_entitlement) if offer.general_entitlement is not None
             else rng.uniform(*prior.general_entitlement, reps))
    x = rng.beta(*prior.extra_acceptance_beta, reps)
    rejected = rng.random(reps) < prior.reject_prob
    delay = np.where(rng.random(reps) < prior.delay_prob, rng.integers(prior.delay_days[0], prior.delay_days[1] + 1,
                                                                       reps), 0)
    out = []
    for i in range(reps):
        payout = offer.settlement_date + timedelta(days=int(delay[i]))
        sale_date = payout + timedelta(days=sell_lag_days)
        d2 = max(_trading_days(offer.record_date, sale_date), 1)
        p2 = pr[i] * math.exp(prior.drift_after_record + prior.daily_vol * math.sqrt(d2) * rng.standard_normal())
        k = 0 if rejected[i] else accepted_shares(shares, e_small[i] if small[i] else e_gen[i], x[i])
        out.append(trade(offer, buy_price=buy_price, buy_date=buy_date, shares=shares, accepted=k, sale_price=p2,
                         sale_date=sale_date, payout_date=payout, prior=prior))
    net = np.array([o["net"] for o in out])
    ret = np.array([o["return"] for o in out])
    exc = np.array([o["excess_over_risk_free"] for o in out])
    return {"reps": reps, "shares": shares, "capital": out[0]["capital"], "era": out[0]["era"],
            "small_shareholder_share": float(small.mean()), "mean_net": float(net.mean()),
            "median_net": float(np.median(net)), "p05_net": float(np.quantile(net, 0.05)),
            "p95_net": float(np.quantile(net, 0.95)), "prob_loss": float((net < 0).mean()),
            "mean_return": float(ret.mean()), "mean_excess_over_risk_free": float(exc.mean()),
            "mean_days": float(np.mean([o["days"] for o in out])),
            "mean_accepted_share": float(np.mean([o["accepted"] / shares for o in out]))}


def acceptance_grid(offer: Offer, *, buy_price: float, buy_date: date, shares: int, entitlement: float,
                    sale_price: float, prior: Prior = Prior(), grid=(0.0, 0.1, 0.25, 0.5, 0.75, 1.0)) -> list:
    """Deterministic net result across acceptance outcomes at a given sale price of the unaccepted shares."""
    sale_date = offer.settlement_date + timedelta(days=1)
    return [{"extra_acceptance": x, **trade(offer, buy_price=buy_price, buy_date=buy_date, shares=shares,
                                           accepted=accepted_shares(shares, entitlement, x), sale_price=sale_price,
                                           sale_date=sale_date, payout_date=offer.settlement_date, prior=prior)}
            for x in grid]


def break_even_acceptance(offer: Offer, *, buy_price: float, buy_date: date, shares: int, sale_price: float,
                          prior: Prior = Prior()) -> float | None:
    """Smallest FINAL acceptance ratio (accepted / held) at which the net result is >= 0, given the sale price of
    the unaccepted shares. None if even full acceptance loses."""
    sale_date = offer.settlement_date + timedelta(days=1)
    for k in range(shares + 1):
        if trade(offer, buy_price=buy_price, buy_date=buy_date, shares=shares, accepted=k, sale_price=sale_price,
                 sale_date=sale_date, payout_date=offer.settlement_date, prior=prior)["net"] >= 0:
            return k / shares
    return None
