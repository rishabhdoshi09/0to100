# Indian tender-offer buybacks: simulator, verified rules and the historical study (2 Dec 2026)

**Owner priority 2.** Research only: no order, no recommendation, no account change. Answers ChatGPT audit
QT-EVENT-01.

## Rules, verified on a primary document

From the FDC Limited Letter of Offer on SEBI's website (Nov 2026; private copy, sha256 prefix `f3e374165f690991`),
section 22 and the schedule:

| Item | Fact |
| --- | --- |
| Route | Tender offer; settlement through the exchange mechanism (securities transaction tax applies) |
| Small shareholder | Holding worth at most ₹2,00,000 at the record-date close on the exchange with the highest volume |
| Reservation | 15% of the offer for small shareholders, or their proportionate entitlement if higher |
| Entitlement (example) | Small 4 per 57 held (7.02%); general 10 per 773 (1.29%) |
| Above-entitlement tenders | Accepted in proportion to capacity left unused by holders who tender less than their entitlement |
| Schedule (example) | Announcement 29 Oct → record date 13 Nov → tender 19–26 Nov → acceptance notified 2 Dec → payment and return of unaccepted shares 3 Dec |
| Tax from 1 Apr 2026 | Capital gains on (buyback price − cost): STCG 20% (≤ 12 months), LTCG 12.5% above ₹1.25 lakh; plus surcharge and cess; no TDS for residents |
| Tax 1 Oct 2024 – 31 Mar 2026 | Proceeds taxed in full as deemed dividend at the slab rate; cost of the accepted shares becomes a capital loss |
| Tax before 1 Oct 2024 | Tax paid by the company; proceeds exempt for the shareholder |

## Simulator (`research/events/buyback_sim.py`, 9 tests)

Whole-share entitlement and acceptance; the small-shareholder test at the record-date price (falling into the
general category above ₹2 lakh); tender rejection; settlement delay; the repository's statutory cost model on
the purchase, the tender and the sale of unaccepted shares; the three tax eras by buyback date (losses valued by
how far they can offset other gains); capital lock-up and the risk-free opportunity cost. Information discipline:
offer terms are fixed at entry, the entitlement is known only after the record date, the final acceptance only
after the tender, so the latter two are drawn from priors unless given.

## What decides the result (synthetic illustration, era C)

Buyback price ₹500, purchase at ₹440 after the announcement, 413 shares (the most that stays under ₹2 lakh with
a 10% price buffer; about ₹1.82 lakh), small entitlement 4/57, 29 days of lock-up. Illustrative numbers, not
any real stock's prices.

| Unaccepted shares sold at | Break-even final acceptance | Net at entitlement only (6.8%) | Net at 30% | Net at 53% | Net at 100% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Purchase price | 2.2% | +₹909 | +₹5,465 | +₹10,021 | +₹19,192 (+10.6%) |
| −5% | 28.6% | −₹5,791 | +₹436 | +₹6,662 | +₹19,192 |
| −10% | 43.6% | −₹12,490 | −₹4,593 | +₹3,304 | +₹19,192 |

With the placeholder prior (above-entitlement acceptance Beta(1,3), a −3% drift after the record date, 2% daily
volatility): mean +₹2,709 (+1.5%, +0.97% over the risk-free rate in 29 days), 5th percentile −₹15,123,
**probability of a loss 38%**. That prior is a placeholder, so this is not an estimate of the opportunity.
**The trade is a bet on two quantities: the final acceptance in the small-shareholder category, and the fall of
the unaccepted shares after the record date.** Both are measurable from history.

## The historical study (B1), pre-registered before any data are read

- **Events**: every tender-offer buyback with a record date from 2018 to the present, all of them (no selection
  by outcome), separated into the three tax eras.
- **Entry rule (fixed now)**: buy at the close of the last trading day before the record date (T+1), the largest
  holding under ₹2 lakh with a 10% buffer; tender everything; sell the unaccepted shares at the close of the
  first trading day after their return.
- **Inputs per event**: offer terms (buyback price, record date, schedule, entitlement ratios) from the Letter of
  Offer on SEBI's website; the final acceptance in the small-shareholder category from the post-buyback public
  announcement; daily prices from Upstox candles (permitted, already in use).
- **Outputs**: per event, net result and excess over the risk-free rate under the era's tax; across events, the
  distributions of final acceptance and of the post-record-date fall, which replace the simulator's placeholder
  prior; mean and lower bound with inference clustered by month (events in the same month share market shocks).
- **Why it is fast**: every past offer is a separate observation, so the answer arrives in days once the
  documents are collected, not after years of prospective waiting. (The number of tender offers since 2018 is
  counted in the collection step; it is not assumed here.)
- **Decision rule (fixed now)**: era C is the only era that matters for future trades; the study reports it
  separately, and an "opportunity" requires the era-C-adjusted mean excess return to be above zero at the lower
  95% bound after costs and tax, with the distribution of losses shown. Even then: research only, owner decision.

**Data permission (owner decision D-BB-1).** SEBI hosts the offer letters as public documents; the
post-buyback announcements are filed with the exchanges. Fetching a few hundred PDFs one at a time from SEBI's
public pages is ordinary use of public documents, but it is bulk collection, so I have not started it. NSE
archives stay excluded (its terms prohibit automated collection). If D-PIT-1 goes ahead, BharatStock's
corporate-actions endpoint lists buybacks and may shorten the collection; that would need checking on its free
tier first.
