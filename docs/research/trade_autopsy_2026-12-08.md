# Trade autopsy: why the desk's setups lose (8 Dec 2026)

**Run.** `research.trade_autopsy` from the immutable export `code-integration-cdeac226`, on the offline SSD copy.
- Production walk-forward, one rulebook (`sim:h10:be2:gap`, CNC costs), STRICT tier, verified membership.
- 699 sampled symbols; data 2019-08-23 → 2026-12-04.
- **Every outcome window ends before 2025-11-01**, so the holdout is untouched.
- Inference: `research.overlap_inference` at each label horizon; 77 independent sessions for the 10-session
  labels; 500 s on the host.
- Descriptive only: no alpha look spent, nothing reaches the BUY gate.
- D2: the desk's own store, private, offline, as the owner directed on 8 Dec.

## 1. Exact decomposition of 12,038 filled trades (R per trade)

**Identity:** `net R = market + selection + entry timing + exit effect + costs`. Maximum per-trade error is 0.0001R.

| Component | Mean | 95% CI | Meaning |
| --- | --- | --- | --- |
| Market | **+0.206** | [+0.080, +0.333] | equal-weight market move from the decision close, in the trade's R |
| Selection, from decision close | **+0.234** | [+0.186, +0.283] | stock minus market. **Conditioned on the fill** (see §2) |
| **Entry timing** (buy-stop fill vs decision close) | **−0.390** | [−0.412, −0.367] | price paid above the decision close to get filled |
| Exit effect (stops, targets, trail vs a 10-session hold) | −0.067 | [−0.144, +0.010] | not distinguishable from zero |
| Costs | −0.048 | [−0.053, −0.044] | statutory plus slippage |
| **Net** | **−0.064** | [−0.112, −0.016] | |

**Path anatomy:**
- MFE +0.89R; MAE −0.99R.
- 15% of trades reached +1R and still ended at or below 0.
- Time to peak is bimodal: session 1 has 1,503 trades and session 10 has 2,503 (the trend was still running at
  the forced exit).

**Exits:**

| Exit | n | Mean net R |
| --- | --- | --- |
| WIN | 928 | +1.83 |
| LOSS | 3,757 | −0.74 |
| SCRATCH | 4,094 | −0.04 |
| FLAT | 3,259 | +0.16 |

## 2. Selection on every detection (filled or not), entered at the decision close

Excess return of the detected stock over each same-day benchmark. Means with 95% CIs.

| Horizon | n | vs equal weight | vs sector | vs liquidity-matched | vs 12-1 momentum top quintile | beta-adjusted |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 20,216 | −0.02% [−0.05, +0.02] | −0.02% | −0.01% | −0.04% | −0.02% |
| 5 | 19,953 | −0.07% [−0.18, +0.03] | −0.07% | −0.04% | −0.16% | −0.05% |
| 10 | 19,699 | −0.08% [−0.31, +0.14] | −0.07% | −0.07% | **−0.30%** [−0.65, +0.05] | −0.04% |
| 20 | 19,315 | −0.11% [−0.57, +0.35] | −0.07% | −0.18% | −0.57% | −0.03% |
| 60 | 17,982 | +0.14% [−1.19, +1.48] | +0.24% | −0.30% | −1.67% | +0.38% |

**Fill conditioning at 10 sessions:** filled detections +1.97% [+1.59, +2.36] over equal weight; unfilled
detections −3.24% [−3.80, −2.69].

## 3. What this proves

1. **The setups carry no stock-selection information at any horizon from 1 to 60 sessions.**
   - Every unconditioned excess return is within about 0.1% of zero, with CIs spanning zero.
   - This holds against equal-weight, sector, liquidity-matched and beta-adjusted benchmarks.
   - The setups trail plain 12-1 momentum.
   - So the losses are not a question of holding too long or too short. The information is absent.
2. **The positive "selection" of filled trades is the buy-stop's own conditioning, not skill.**
   - A buy-stop fills only after the price rises through the trigger. Filled names have already outperformed
     and unfilled names have underperformed.
   - The entry pays −0.39R for that information, more than the +0.23R it reveals.
   - Their net (−0.16R) is the true value of the "confirmation" entry: negative.
3. **The only positive component is market exposure:** +0.21R, from a 2019–2025 bull market.
   - The book converts market beta into a loss through entry timing (−0.39R), exits (−0.07R) and costs
     (−0.05R).
   - A passive equal-weight holding over the same windows earns the market without these drags. This is
     consistent with D9's structural 4–9 pp/yr gap.
4. **Ranked economic losses** against a decision-close entry held 10 sessions:
   1. buy-stop entry −0.39R;
   2. exit rules −0.07R (not significant);
   3. costs −0.05R.

   Tuning stops, targets or trails cannot fix the absent selection. Removing the buy-stop would only turn
   −0.06R into roughly market-plus-zero-alpha minus costs.

## 4. Consequences for the research programme (no change made to production)

- **Retire** chart-pattern selection as an alpha source. Keep it only as a context feature. This confirms the
  21 Nov and 7 Dec findings with a decomposition.
- **Market exposure is the only demonstrated return source.** Capital efficiency (D9: passive core plus a
  tactical overlay) is the largest available lever. It is an allocation decision for the owner, not alpha.
- New alpha must come from **new information**: residual momentum, flows, earnings timing. It must be tested
  on untouched samples (XS8 stage C, forward), never on these windows again.
- **Entry mechanics are now measurable.** Any future signal must be evaluated with decision-close or next-open
  entries and its own conditioning reported, before any buy-stop is considered.

## Limitations

- **Sample.** 699 of about 3,480 symbols (hash-sampled).
- **Selection versus equal weight.** It uses the sampled universe, not a cap-weighted index.
- **Beta.** Each detection's beta comes from its trailing 252 sessions.
- **Corporate-action coverage binding.** It is UNBOUND on this copy, as for the 21 Nov run.
- **Survivorship.** The store includes delisted names, but EQ series only, so BE/BZ sessions are missing (see
  the 7 Dec data-integrity note).
