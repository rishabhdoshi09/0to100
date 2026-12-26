# Pre-registration: why each trade of the simulated month lost (PR-2026-12-26-SIM-LOSS-ATTRIBUTION)

- **ID:** PR-2026-12-26-SIM-LOSS-ATTRIBUTION
- **Registered:** 26 Dec 2026, 08:26 IST (`date` on the host), agent `lossattr`. Branch
  `claude/agent-lossattr-20261226` from dev `dd9aeeb1`. This file is committed before any attribution code is run.
- **Evidence class:** SYNTHETIC LABORATORY, NOT MARKET EVIDENCE. Nothing in this study tunes the product.
- **Baseline under study:** the registered simulated month: `research/synth_lab/sim_month.py` (set v1, 3 seeds,
  22 sessions, clean and faulty runs) driving `research/synth_lab/pipeline.py::run_one`. Results are in
  `20261224_research/sim_month/sim_month_13e96838.json`, with code pinned at `13e96838`.
- **Registered per-trade results in that file (closed trades, clean and faulty runs pooled):**
  - profitable: +0.39 R per trade (n=114)
  - sideways: -0.23 R (n=82)
  - random: -0.20 R (n=92, 9% wins)
  - adverse: -0.29 R (n=89)
  - regime reversal: -0.47 R (n=134, 0% wins)

## 1. Question

For every trade of the registered month, why did it lose? Each loss is assigned to these components:

1. stock selection
2. entry timing
3. execution/fill
4. stop placement
5. exit policy
6. transaction costs
7. position sizing
8. market exposure (beta)
9. regime deterioration

## 2. Ground rules

1. **The baseline stays reproducible.**
   - Default behaviour and outputs of `pipeline.py`, `market.py` and `sim_month.py` are not changed.
   - Per-trade instrumentation is opt-in: `run_one`'s optional sixth job element, `{"trade_log": True}`.
   - When it is on, `run_one` only reads state and adds one key, `trade_log`, to its result.
   - A test proves that the result of one tiny run is identical with the instrumentation on and off, after removing
     that key.
2. **Ground truth is for the researcher only.**
   - The latent score, beta, market series and planted strength come from re-deriving `market.make`'s draws. A test
     proves the re-derivation reproduces the closes exactly.
   - They are used for attribution only. No proposed mechanism may consume them.
   - The oracle arms are labelled ORACLE upper bounds, not strategies.
3. **Never invent outcomes.**
   - A trade with no bars is excluded and counted, never imputed.
   - Open positions at month end are reported separately, marked to the last close, and are not counted as closed
     trades.

## 3. Reconstruction (seeds 1, 2, 3; the registered seeds)

1. Re-run the 30 registered jobs (5 regimes × seeds 1..3 × clean/faulty) with the trade log on.
2. **Reproduction check:** each run's `paper_pnl_pct`, `unrealized_pnl_pct`, `closed_trades`, `entries` and
   `closed_r` must equal the registered JSON.
3. If any run differs, the study reports the mismatch and attributes only the reconstructed trades. It does not claim
   they are the registered ones.
4. For every trade, record:
   - symbol, signal session, fill session and exit session
   - plan (entry/stop/target), fill price, exit price, exit reason, holding sessions
   - realized R, costs (Rs and R)
   - MAE and MFE in R, via `product/trade_contract.py::settle` under `PAPER_NEXT_SESSION`
   - market move over the hold
   - latent-score rank of the name within the session's candidate set and within the 60-name universe
   - planted strength at entry and mean strength over the hold

### 3.1 Accounting decomposition of each closed trade (an exact identity)

**Definitions.**
- Fill session `f`, exit session `x`, previous close `C_{f-1}`.
- `r_t` is the name's synthetic log return on session `t`:
  `r_t = beta*m_t + k*s_t*z + idio_t + event_t`, with `k = signal_bp/2/1e4`, latent score `z` and planted strength
  `s_t`.

**The identity.**

```
log(exit_px/fill_px) = sum_{t=f..x} r_t  -  log(fill_px / C_{f-1})  -  log(C_x / exit_px)
```

The terms are named as follows:

| Term | Component |
|---|---|
| `sum beta*m_t` | MARKET (beta exposure) |
| `k*z*s_f*(x-f+1)` | SELECTION (the planted signal in force at entry, times the latent score of the name chosen) |
| `k*z*sum(s_t - s_f)` | REGIME CHANGE during the hold (deterioration when negative) |
| `sum (idio_t + event_t)` | IDIOSYNCRATIC (noise and events; luck) |
| `-log(fill/C_{f-1})` | ENTRY PREMIUM (entry timing: the buy-stop pays above the prior close) |
| `-log(C_x/exit_px)` | EXIT SHORTFALL (the intraday stop/target/time exit versus that session's close; stop placement and exit policy) |

**Conversion to R.**
- The log terms are scaled by `(exit_fill_gross - fill)/(r_unit * log(exit_fill_gross/fill))`, so they sum exactly
  to the gross price R. Here `exit_fill_gross` is the exit price before slippage. When the log is 0, the scale is
  `fill/r_unit`.
- Two further terms are added:
  - SLIPPAGE: the 3 bp at entry is already in `fill`, and is shown as its own entry term. The 3 bp at exit is shown
    as its own exit term.
  - COSTS: statutory charges, `-cost/(qty*r_unit)`.
- The components sum to the book's `realized_R`. The residual is reported, and must be below 1e-6 R.

**Loss label.** Each losing trade (`realized_R < 0`) gets the label of its most negative component, and the
distribution of labels is reported per regime. A breakeven-stop trade whose only negative components are costs and
slippage is labelled COSTS. The report also states how many "losses" are near-scratches (`|R| < 0.1`).

## 4. Counterfactual arms (one component at a time, on identical markets)

### 4.1 Unit and method

- Every arm takes the same logged lane orders: the session's ≤5 picks, with plans as in the scan.
- Each order is settled stand-alone over the identical synthetic bars, changing ONE rule.
- Capacity interactions are not modelled: daily cap 8, 20 positions, 5% open risk, cash, sector gate.
- The baseline arm's per-order results are compared with the book's actual trades, and the match rate is reported.

**Baseline contract (as the book executes it):**
- the order is valid for the next session only
- fill at `max(open, entry)`, plus 3 bp slippage on each side
- the order is skipped unless `stop < fill < target`
- the fill session is marked
- stop before target inside a bar; gap-aware exits
- breakeven trail at +2%
- exit at the close of the 10th session, counting the fill session
- costs from `india_cash_costs`, with the DP charge on every sell
- risk sizing at 0.5% of Rs 1 crore, capped at 10% of capital per name

### 4.2 Metrics (two)

1. **Net R per filled trade**, on the arm's own risk unit.
2. **% of capital per order after costs**, with no-fills counting as 0. This is comparable across arms that change
   the risk unit.

### 4.3 Arms (the baseline in bold)

| Component | Arms |
|---|---|
| selection | **lane picks**; ORACLE top-5 of the candidate set by latent score `z`; ORACLE-SIGNED top-5 by `z*sign(s_f)`; random 5 from the same candidate set (mean of 20 seeded draws); equal-weight = every candidate |
| entry | **buy-stop**; next-open market order (fill at the next open, skipped if open ≤ stop or ≥ target); limit at the plan entry (fill at `min(open, entry)` if low ≤ entry) |
| execution | **contract** (`max(open, entry)` + 3 bp each side); idealised (fill exactly at the entry, no slippage) |
| stops | **plan stop**; `entry - k*ATR14` with k = 1.0, 1.5, 2.0 (ATR from bars up to the signal session only) |
| exits | **target/stop/breakeven trail, 10-session time stop**; target/stop without trail; pure time exits at 3, 5 and 10 sessions with the plan stop kept and no target or trail |
| costs | zero; **actual**; 2× actual (slippage and statutory doubled) |
| sizing | **risk-based** (0.5% risk, 10% cap); equal-notional (each filled order gets the mean notional of the baseline arm in that regime, so gross exposure is matched) |
| exposure | **raw**; beta-hedged (subtract `notional × beta × sum m_t` over the hold; zero hedge cost; uses true beta, so attribution only) |
| regime | **always**; ORACLE participation: trade an order only when planted strength on the fill session is > 0 (upper bound on the value of perfect participation timing) |

### 4.4 Contribution

- A component's contribution is the baseline arm minus the best alternative arm, and baseline minus each alternative
  is also reported, both per regime.
- The sign convention is negative when the baseline choice costs money.

## 5. Uncertainty

- Results are clustered by seed: clean and faulty runs of one seed share a market, so they form one cluster.
- **Reconstruction:** 3 clusters per regime. Report the mean, the cluster standard error and n (trades, orders,
  seeds). With 3 clusters no interval is called significant; it is descriptive.
- **Counterfactual replication:** NEW seeds 7301–7320, 20 per regime, clean runs only.
  - Paired by seed, the arm minus baseline is computed per seed.
  - Report the mean over seeds, a t interval with 19 df, and a seed-cluster bootstrap 95% interval (2000 resamples,
    rng seed 20261226).
- **Seed check (done at registration, 08:26 IST):**
  - 7301–7320 do not appear as seeds in the repo or in `20261224_research`. Those already used include 1000–1009,
    2000–2004, 3001, 4100–4109, 100–129, 400–429, 501–504 and 601–602.
  - `agents/participation_acceptance_report.md` did not exist at registration, so no DEVELOPMENT, VALIDATION or
    RESERVED range was published. If one later overlaps 7301–7320, this study's numbers stay as registered, and the
    overlap is reported.

## 6. Decision rules (what the report will say)

1. **Dominant component per regime:** the component with the most negative mean contribution, in % per order (paired
   over new seeds).
   - It is called "dominant" only if its 95% interval excludes 0 and its magnitude is at least 1.5× the next one.
   - Otherwise the report names the top two as "jointly".
2. **Participation intelligence.** The oracle-participation arm minus baseline is the maximum value any participation
   timer could add on these markets. If this bound is ≤ 0 or its interval includes 0, participation intelligence
   cannot be what rescues that regime.
3. **Selection.** If ORACLE-SIGNED beats the lane by more than ORACLE-unsigned does, the loss is regime-sign
   (selection turning negative), not ranking skill.

## 7. Limitations (stated in advance)

- The arms settle orders stand-alone. Capacity and path interactions of the real book are ignored, and the size of
  that gap is reported from the baseline match.
- The beta hedge is costless and uses true beta.
- A month holds ≤ 22 sessions, so a 10-session hold that starts late is cut off at month end. Such orders are
  settled on the bars that exist through the month end (the market is generated only for the month), and are
  reported as `OPEN_AT_END` and excluded from R means. They still count in % per order at their month-end mark,
  flagged.
- Daily bars only: the order of events inside a bar is assumed (stop first).
- The synthetic signal is artificial, and nothing here is market evidence.
