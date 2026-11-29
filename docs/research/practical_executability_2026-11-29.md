# Practical executability at ₹1 lakh and five positions (29 Nov 2026)

**Question:** what can this account actually execute, and what does that do to
how research must be designed? Everything below is measured from the
supplemented 2019-10 → 2025-10 panel (`861f060b…`), the local NSE index files,
the Kite instruments cache and the broker's published fee page. **No strategy
outcome was computed. No limit, capital or protocol was changed.**

Working files: `practical_constraints.json`, `etf_investability.json`,
`cost_model.json`, `basket_vs_index.json` (session scratchpad; numbers copied here).

## 1. What the approved limits allow

| Limit (source) | Value | Consequence at ₹1,00,000 |
| --- | --- | --- |
| `max_position_size_pct` (`config.py`, capped at 0.10 in `risk/portfolio_risk.py`) | 10% | at most **₹10,000 per name** |
| `max_open_positions` (`config.py`) | 5 | at most **5 names** |
| `risk_per_trade_pct` | 1% | ₹1,000 risk per trade; a ₹10k position takes the full size for any stop ≤ 10% away |
| `max_total_open_risk_pct` (`risk/governor.py`) | 5% | not binding at 5 × 1% |

**Maximum deployment is 50%.** At least half the capital is idle by
construction. ETFs get no exemption: `risk/position_sizer.py` and
`risk/portfolio_risk.py` treat an ETF as one more name, so an ETF "core" is also
capped at 10%. Any per-position alpha is therefore at most halved at the
account level. Changing this is an owner decision. **Nothing here requests it.**

## 2. Whole shares and capacity

At ₹10,000 slots, **1.9%** of the 1,098 currently eligible names (₹2 cr median
turnover floor) cost more than one slot. The mean rounding residue is **4.8%**
of each slot. Price quantiles: median ₹534, p90 ₹2,915, p99 ₹16,385. Capital
rounding is a small drag, not the binding constraint. Liquidity is not binding
either: ₹10k is far below 1% of any eligible name's daily turnover.

## 3. Costs: the fixed DP charge dominates small slots

Fees, as the broker page stated them on 29 Nov 2026 (no effective date shown):
- STT 0.1% on buy and sell
- NSE transaction charge 0.00307%
- SEBI fee ₹10/cr
- stamp duty 0.015% on the buy side
- IPFT ₹0.01/cr
- GST 18% on transaction + SEBI charges
- **DP ₹15.34 per scrip per sell day, regardless of quantity**
- brokerage ₹0

Round-trip cost by slot size, in bp:

| Slot | Statutory + DP | + 4 bp/side slippage | + 15 bp/side slippage |
| ---: | ---: | ---: | ---: |
| ₹5,000 | 52.9 | 60.9 | 82.9 |
| **₹10,000** | **37.6** | **45.6** | **67.6** |
| ₹20,000 | 29.9 | 37.9 | 59.9 |
| ₹50,000 | 25.3 | 33.3 | 55.3 |
| ₹1,00,000 | 23.8 | 31.8 | 53.8 |

Spreads and slippage are **unmeasured** because no Kite depth exists yet, so the
slippage columns are scenarios. The fee page has no ETF-specific row. Whether
ETF delivery carries a different STT is **unverified** and needs a primary
statutory source before any ETF cost claim.

**Consequence for earlier studies:** H-EAR-01 and H-INS-01 assumed 16 bp
one-way (32 bp round trip) for liquid names. That is *below* the ₹10k-slot
statutory + DP floor of 37.6 bp. Their notional-scale economics remain valid as
pre-registered and are unchanged. They are **not** ₹1-lakh executable economics.
Any future protocol meant to describe this account must use slot-size-aware
costs that include the fixed DP charge.

## 4. Holding period and break-even alpha (₹10k slots)

Gross alpha needed per year just to pay for turnover, in pp:

| Holding (sessions) | Statutory + DP | + 4 bp slip | + 15 bp slip |
| ---: | ---: | ---: | ---: |
| 5 | 18.8 | 22.8 | 33.8 |
| **10 (the product's evaluation horizon)** | **9.4** | **11.4** | **16.9** |
| 20 | 4.7 | 5.7 | 8.5 |
| 60 | 1.6 | 1.9 | 2.8 |
| 120 | 0.8 | 1.0 | 1.4 |
| 250 | 0.4 | 0.5 | 0.7 |

The product's 10-session rulebook (`core/evaluation_spec.py`) sits in the
costliest regime. At ₹10k slots a 10-session strategy needs about 10–17 pp a
year of gross edge *before* it earns anything, and no measured signal here comes
close. Holding ≥ 60 sessions brings the drag under ~3 pp/yr. This is arithmetic,
not evidence that longer holding *works*.

H-EAR-01 (re-equalised, 0.40 pp/month cost) and H-INS-01 (fixed slots, 0.07)
differ in event family, sample, horizon **and** rebalancing. They are not a
controlled experiment and do not prove that slots caused the cost difference.
H-EAR-02 (pre-registered slot accounting on the EAR family) is the controlled
comparison and stays preserved.

## 5. Concentration: why five stocks cannot validate themselves

Tracking error of a random K-stock equal-weight portfolio against the eligible
basket (monthly), and the months of track record needed to detect a true excess
at one-sided 95% with 80% power:

| K | TE (pp/month) | +0.25 pp/m | +0.5 pp/m | +1.0 pp/m |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 12.2 | 14,706 | 3,676 | 919 |
| 3 | 6.92 | 4,733 | 1,183 | 296 |
| **5** | **5.34** | **2,824** | **706** | **177** |
| 10 | 3.77 | 1,404 | 351 | 88 |
| 20 | 2.66 | 702 | 176 | 44 |

A five-stock book has about ±18.5 pp of 1-σ annual noise relative to its
universe. Even a +1 pp/month edge (very large) needs ~15 years of the account's
own record to show. Consequences:

1. **Information must be validated broadly.** Use many concurrent events,
   matched controls and counts-only looks (the H-INS-01 pattern). The account's
   P&L cannot be the validation instrument.
2. **A top-5 subset is a different strategy.** The mean excess of a 70-name
   event book says nothing about the five highest-ranked names. Before any
   concentrated design is claimed, the ranked top-K dose-response (does excess
   rise with rank?) must itself be pre-registered and measured. Even if it
   rises, the implementation inherits the TE above.
3. **State the implementation range, not a point.** Any concentrated proposal
   must ship with its expected TE, its cost at ₹10k slots, and the probability
   of a losing year under the validated mean. It is judged on stage-1 evidence
   plus feasibility, never on a short live record.

## 6. Benchmarks: theoretical index vs ETF vs executable

Measured on month-end ETF closes vs the index total return. TRI is approximated
by accruing the published daily dividend yield; the official TRI series is not
on disk. ETF closes include premium/discount noise.

| ETF | Index | In archive from | Months | TD vs TRI (pp/yr) | TE (pp/month) | Median daily turnover, last year (₹ lakh) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| NIFTYBEES | Nifty 50 | 2019-10 (split 19 Dec 2019; measured from 2020-01) | 69 | −0.21 | 0.31 | 13,666 |
| JUNIORBEES | Nifty Next 50 | 2019-10 | 72 | −0.86 | 0.35 | 2,193 |
| MID150BEES | Nifty Midcap 150 | 2022-05 | 41 | −0.79 | 0.29 | 1,239 |
| MIDCAPETF | Nifty Midcap 150 | 2023-09 | 25 | −0.35 | 0.31 | 351 |
| HDFCSML250 | Nifty Smallcap 250 | 2023-02 | 32 | −1.19 | 0.45 | 1,369 |
| MOSMALL250 | Nifty Smallcap 250 | 2024-03 | 19 | −0.69 | 0.35 | 152 |
| MONIFTY500 | Nifty 500 | 2023-10 | 24 | −0.72 | 0.56 | 63 |
| MIDSMALL | **Nifty MidSmallcap400 Momentum Quality 100** | 2024-05 | 17 | −1.04 | 0.17 | 146 |

Findings:
- **No ETF tracks plain Nifty MidSmallcap 400** in the current NSE instrument
  list. `MIDSMALL` is Mirae's *Momentum Quality 100* ETF, a different index.
  H-INS-01's economics leg ("Nifty MidSmallcap 400 with 0.30%/yr expense") was
  therefore a **theoretical index with an assumed expense, not an executable
  product**. The result stands as pre-registered. Its "investable" wording is
  corrected in the result file's post-result note.
- Realistic investable proxies: Midcap 150 ETFs (several, liquid, TD −0.35 to
  −0.79) and Smallcap 250 ETFs (TD −0.69 to −1.19). A 50/50 blend approximates
  MidSmallcap 400. Its tracking to MidSmallcap 400 is **not measured here**.
- ETF history in the archive is short (2–4 years for mid/small). A six-year
  economic comparison can only use the index, so it must say so.
- The equal-weight eligible basket is **not investable**. It beat Nifty 50 by
  0.92 pp/month, a mid/small tailwind. Its TE to MidSmallcap 400 is 1.26
  pp/month.

## 7. Design rules adopted for new protocols (from H-INS-02 onward)

1. Two separate claims. **Information:** broad, matched, counts-only. **Execution:**
   K = 5 at ₹10k slots with slot-size-aware costs and stated TE.
2. Costs per slot size include the fixed DP charge. Slippage is a scenario
   until depth is measured.
3. Economics against an index the account can buy, or the gap is stated.
4. Minimum holding consistent with the cost table: no new short-horizon (≤ 20
   session) family without a stated gross edge above its break-even row.
5. Results report utilisation (≤ 50% under current limits) and account-level
   impact, not only per-slot returns.

Status: design analysis only. No promotion, no authority, no score.
