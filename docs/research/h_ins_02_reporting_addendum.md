# H-INS-02 reporting addendum (registered BEFORE the look, 30 Nov 2026)

This addendum is **not part of the authorized runner** (hash `e8556354…`) and is
**not gated**. The verdict comes only from `research/events/ins02_study.run`.

The hashed protocol lists "reported, not gated" items the runner does not
compute. Rather than change the runner, which would void the authorized hash,
the secondary reports are fixed here, before any outcome is seen, and computed
by `research/events/ins02_report.report`. That function:
- refuses to run until the look's immutable `result.json` exists under the
  authorized hash;
- re-verifies the same bound inputs;
- reproduces the headline information means exactly, and refuses to report
  otherwise;
- writes one immutable `report.json`.

| Item | Exact specification |
| --- | --- |
| R1 dividend-omission sensitivity (2014–19 admission condition 1) | Information monthly mean with both books' dividend legs set to zero (price-only), per family, alongside the with-dividend mean |
| R2 executable ₹1-lakh book | `research.execution_sim.simulate_book` with **approved limits**: ₹1,00,000, 5 names, 10% per name, 1% risk at a 10% stop, whole shares, DP-inclusive costs, 4 bp/side slippage. Buy every family-A scheduled event at its entry open (decision at day −1 close), largest disclosed value first when several compete for slots. Hold ≥ 120 sessions, exiting at the first decision date after that. Report CAGR, vol, max drawdown, mean positions, cash share, fees, and the implementation gap vs (i) the broad event book and (ii) the Nifty 500 theoretical proxy |
| R3 stress split | Events whose day −1 Nifty 500 level (rebuilt from its daily legs) is ≥ 15% below its 252-session high, vs the rest; information mean of each sub-book |
| R4 MidSmallcap 400 funding | Economics (base costs) with Nifty MidSmallcap 400 (theoretical, −0.30%/yr) as the funding leg in place of Nifty 500 |
| Yearly | Already in `result.json` |

**Withdrawn before the look, never computed:** stake-change terciles,
multi-filer clusters, and the within-10-sessions-after-results split. Slicing
the sample further after seeing the outcome would be post-hoc search.

**Benchmark wording.** No Nifty 500 ETF existed in 2015–19. The funding leg and
the R2 proxy are a **theoretical index** minus the 0.72%/yr drag measured on the
cheapest current ETF. They are not an executable product of that era.
