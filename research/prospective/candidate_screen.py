"""Economic screen: is a research candidate worth an evaluation slot at all? (before any data or outcome)

Every candidate, existing or proposed, is priced on the same terms before it may use scarce prospective
evaluation capacity:

| Quantity | How |
| --- | --- |
| Plausible gross edge | The published long-short spread per month (OSAP anchor, or a registered prior), times the share earned by the LONG side, times (1 − publication haircut), scaled to the holding period, times the top-k concentration multiplier E[z | top k] / E[z | the anchor's own long leg] (decile, quintile or 30%, from the anchor's documentation) |
| Round-trip cost | The repository's statutory delivery model (``research.auto_research.costs``: STT, exchange, SEBI, stamp, GST, the fixed DP charge per sell) at the slot size, plus the registered 4 bp per side slippage |
| Turnover | Expected fraction of the book replaced at each rebalance × rebalances per year |
| Break-even | The gross edge per formation that exactly pays the costs; and the long-quintile monthly spread it implies |
| Cost speed limit | Annual cost / tracking volatility ≤ 0.13 Sharpe units (pysystemtrade ``forecast_post_ceiling_cost_SR``) |
| Downside exposure | Ex-ante 5th percentile of the book's excess over the holding period, from tracking volatility |
| Concentration, utilisation | Names, weight per name, the share of the ₹1 lakh account deployed |

Verdicts: ``REJECT_NEGATIVE_NET`` (central net ≤ 0), ``REJECT_SPEED_LIMIT`` (costs > 0.13 SR a year),
``MARGINAL`` (net positive but under its own uncertainty: central net < half the gross), ``PASS``.

These are prior economics, not evidence. They decide only whether a candidate deserves an evaluation slot.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from research.auto_research import costs as C

SLIPPAGE_PER_SIDE = 0.0004
ACCOUNT = 100_000.0
E_Z_TOP5_OF_740 = 2.75            # measured 1 Dec: eligible universe of 739
E_Z_TOP_QUINTILE = 1.40           # mean standard-normal score of the top 20% (= e_z_top(0.2))


def e_z_top(q: float) -> float:
    """Mean standard-normal score of the top fraction ``q``: phi(Phi^-1(1 - q)) / q (decile 1.755, quintile 1.400,
    30% 1.159). Independent review L6 (2 Dec): the multiplier assumed every anchor was a quintile sort; most OSAP
    anchors used here are decile sorts (gross overstated ~25%) and the IIMA factors are 30% sorts (understated)."""
    from statistics import NormalDist
    nd = NormalDist()
    return nd.pdf(nd.inv_cdf(1 - q)) / q
SPEED_LIMIT_SR = 0.13
TRACKING_VOL_TOP5 = 0.20          # annual excess volatility of a 5-name book (review F8: ~11% per 60 sessions)


def round_trip_cost(slot: float) -> float:
    """Fraction of the slot: statutory buy + sell (DP charge included) + slippage on both sides."""
    return (C.buy_side_cost(slot) + C.sell_side_cost(slot)) / slot + 2 * SLIPPAGE_PER_SIDE


@dataclass
class Candidate:
    name: str
    theme: str
    mechanism: str
    ls_monthly: float                 # published long-short spread per month (fraction), the anchor
    anchor: str                       # where the anchor comes from
    anchor_sort: float = 0.2          # the anchor's long-leg fraction: OSAP SignalDoc "LS Quantile" (9f053398);
                                      # IIMA factors are 30/40/30 sorts (0.3)
    long_share: float = 0.5           # share of the spread earned by the long side
    haircut: float = 0.5              # publication decay + replication-to-India shrinkage
    horizon: int = 60                 # sessions held
    turnover_per_rebalance: float = 1.0
    data: str = "price"               # price / fundamentals (annual, quarterly) / ratios
    available_from: str = "now"
    notes: list = field(default_factory=list)


def screen(c: Candidate, *, slot: float = 10_000.0, k: int = 5, account: float = ACCOUNT) -> dict:
    months = c.horizon / 21.0
    mult = E_Z_TOP5_OF_740 / e_z_top(c.anchor_sort)
    gross = c.ls_monthly * c.long_share * (1 - c.haircut) * months * mult
    rt = round_trip_cost(slot)
    cost = rt * c.turnover_per_rebalance
    net = gross - cost
    per_year = 252.0 / c.horizon
    annual_cost = cost * per_year
    te = TRACKING_VOL_TOP5
    sr_cost = annual_cost / te
    breakeven_ls_monthly = cost / (c.long_share * (1 - c.haircut) * months * mult) if c.long_share * (1 - c.haircut) else math.inf
    if net <= 0:
        verdict = "REJECT_NEGATIVE_NET"
    elif sr_cost > SPEED_LIMIT_SR:
        verdict = "REJECT_SPEED_LIMIT"
    elif net < 0.5 * gross:
        verdict = "MARGINAL"
    else:
        verdict = "PASS"
    return {"candidate": c.name, "theme": c.theme, "horizon": c.horizon, "slot": slot, "data": c.data,
            "available_from": c.available_from,
            "gross_per_formation": round(gross, 5), "round_trip_cost": round(rt, 5),
            "turnover_per_rebalance": c.turnover_per_rebalance, "cost_per_formation": round(cost, 5),
            "net_per_formation": round(net, 5), "net_per_year": round(net * per_year, 4),
            "annual_cost": round(annual_cost, 4), "cost_sr_units": round(sr_cost, 3),
            "breakeven_ls_monthly": round(breakeven_ls_monthly, 5), "anchor_ls_monthly": c.ls_monthly,
            "anchor_sort": c.anchor_sort, "concentration_multiplier": round(mult, 3),
            "downside_p5_excess": round(-1.645 * te * math.sqrt(c.horizon / 252.0), 4),
            "names": k, "weight_per_name_of_account": slot / account, "utilisation": k * slot / account,
            "verdict": verdict}


# Anchors: OSAP SignalDoc (9f053398) monthly long-short returns of the original papers, US; IIMA India factors
# (release 2025-12) where they exist. long_share: the share of the spread earned long-only (low for anomalies
# whose spread sits on the short side: issuance, accruals, distress). haircut 0.5 = post-publication decay
# (McLean & Pontiff about a third out of sample, more post-publication) plus untested-in-India shrinkage.
CANDIDATES = [
    # registered (v3/v4), for comparison on the same terms
    Candidate("R2 momentum (registered)", "Momentum", "under-reaction; 12-1 winners", 0.0089, "IIMA WML 10.65%/yr",
              anchor_sort=0.3, long_share=0.5, horizon=60, turnover_per_rebalance=0.9),
    Candidate("R2c information diffusion (v4)", "Momentum", "continuous information diffuses slowly",
              0.0089, "IIMA WML; DGW: momentum concentrated in continuous winners", anchor_sort=0.3, long_share=0.5, horizon=60,
              turnover_per_rebalance=0.9),
    Candidate("R4 q/q revenue (registered)", "Fundamental momentum", "results drift", 0.010, "OSAP RevenueSurprise "
              "(no return given); prior", anchor_sort=0.2, long_share=0.5, horizon=20, turnover_per_rebalance=1.0, data="quarterly"),
    # price families measured distinct from momentum (redundancy study, 2 Dec), turnover from measured persistence
    Candidate("LR1 low risk (low volatility, low max return)", "Low risk", "lottery demand and leverage "
              "constraints overprice risky stocks", 0.0097, "OSAP RealizedVol 0.97%/mo t 2.86; MaxRet t 2.83; "
              "IdioVol3F t 3.10 (DownsideBeta is a PLACEBO)", anchor_sort=0.2, long_share=0.3, horizon=60,
              turnover_per_rebalance=0.8, notes=["top-5 replaced 58% per 20 sessions (measured)"]),
    Candidate("STR 20-session reversal", "Short-term reversal", "liquidity provision", 0.0199,
              "OSAP STreversal 1.99%/mo t 12.44", anchor_sort=0.1, long_share=0.5, horizon=20, turnover_per_rebalance=0.99,
              notes=["top-5 replaced 99% per 20 sessions (measured)"]),
    # fundamental candidates (the owner's list), low turnover first
    Candidate("QF1 earnings quality (low accruals)", "Earnings quality", "investors fixate on earnings and miss "
              "accruals (Sloan)", 0.0087, "OSAP Accruals 0.87%/mo t 4.71; AbnormalAccruals t 8.43",
              anchor_sort=0.1, long_share=0.35, horizon=120, turnover_per_rebalance=0.5, data="annual", available_from="first fundamentals snapshot (4 fiscal years per response)"),
    Candidate("QF2 conservative investment (low asset growth, low capex/revenue)", "Investment",
              "over-investment destroys value; q-theory", 0.0173, "OSAP AssetGrowth 1.73%/mo t 8.45; Investment t 2.86",
              anchor_sort=0.1, long_share=0.35, horizon=120, turnover_per_rebalance=0.5, data="annual"),
    Candidate("QF3 issuance avoidance (low dilution, low external financing)", "Issuance",
              "firms issue when overvalued", 0.0129, "OSAP XFIN 1.29%/mo t 5.70; ShareIss1Y t 7.08",
              anchor_sort=0.1, long_share=0.3, horizon=120, turnover_per_rebalance=0.5, data="annual+quarterly"),
    Candidate("QF4 profitability (ROA, ROE, ROIC, operating profit)", "Profitability",
              "profitable firms are under-priced relative to their risk", 0.0084, "OSAP roaq 0.84%/mo t 6.45; "
              "RoE t 4.50; OperProf t 2.55", anchor_sort=0.1, long_share=0.5, horizon=120, turnover_per_rebalance=0.4,
              data="quarterly+ratios"),
    Candidate("QF5 financial strength (Piotroski F-score)", "Quality / financial strength",
              "slow reaction to improving fundamentals in value stocks", 0.0196, "OSAP PS 1.96%/mo t 5.59 "
              "(Altman Z is an OSAP PLACEBO: not used)", anchor_sort=0.1, long_share=0.4, horizon=120, turnover_per_rebalance=0.6,
              data="annual"),
    Candidate("QF6 sector-relative value (E/P, B/P, EV/EBITDA, CF/P vs sector)", "Value",
              "extrapolation; value premium within sectors", 0.0055, "IIMA HML 6.61%/yr; OSAP cfp 1.28%/mo t 2.77",
              anchor_sort=0.3, long_share=0.5, horizon=120, turnover_per_rebalance=0.4, data="ratios"),
    Candidate("QF7 fundamental acceleration (change in tax, YoY revenue)", "Fundamental momentum",
              "earnings news drifts; tax expense reveals true earnings", 0.0130, "OSAP ChTax 1.30%/mo t 11.26",
              anchor_sort=0.1, long_share=0.5, horizon=60, turnover_per_rebalance=0.8, data="quarterly (YoY)",
              available_from="first results season after activation"),
]


def run(slots=(10_000.0, 25_000.0, 50_000.0)) -> list[dict]:
    return [screen(c, slot=s) for c in CANDIDATES for s in slots]


def main(argv=None) -> int:
    import json
    print(json.dumps(run(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
