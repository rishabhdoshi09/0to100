# QuantTerm Alpha Discovery release: results

> This is the original replay report. See [the guarded checkpoint](GUARDED_CHECKPOINT.md) for corrections, missing state, independent synthetic measurements and release status. Do not install from the instructions below until the release gates pass.

Built 19 Dec 2026 02:33 UTC from the result files in this folder. Live trading stays locked. Three kinds of evidence are kept apart: historical replay (a simulation, limited by survivorship), the synthetic laboratory (not market evidence) and forward sessions (none settled yet).

## 1. Verdict

- **No strategy is validated.** The VALIDATED lane is empty; nothing here supports a claim of profitability.
- The production exploration lane, replayed on 2018-01-01 to 2025-10-16 (1931 sessions, 2887 trades), lost -0.094R a trade after costs: about -Rs 17.4 lakh a year on Rs 1 crore of virtual capital.
- A learned ranking of the same candidates beats the fixed rule (+0.036R a slot, t 2.65) but its after-cost estimate remains uncertain (+0.012R a slot, t 0.97).
- One lead is registered for a forward test, with no capital: momentum-ranked scanner candidates with a wider stop (ALR-L1), +0.034R a slot in replay, t 2.87, negative in 2019 and 2025. It was found after looking at the data, so the replay figure is optimistic; only the forward test counts.
- Profit probability is not shown anywhere: no model predicted profit better than the base rate. The desk shows a fill chance, labelled as a replay estimate that is not yet calibrated forward.

## 2. Economic diagnosis of the replayed loss (historical simulation)

| Cause | R a slot | Rupees a year on Rs 1 crore |
|---|---|---|
| Market drift (holding the universe) | +0.092 (t 2.3) | +Rs 17.0 lakh |
| Scanner signal over the universe | +0.005 (t 0.6) | +Rs 1.0 lakh |
| Desk ranking over all candidates | +0.001 (t 0.0) | +Rs 0.1 lakh |
| Stop, target and time exits against holding | -0.067 (t -2.5) | -Rs 12.3 lakh |
| Buy-stop entry against the next open | -0.023 (t -1.4) | -Rs 4.3 lakh |
| Transaction costs | -0.042 (t -62.8) | -Rs 7.7 lakh |
| 10% position cap | +0.002 (t 1.1) | +Rs 0.3 lakh |
| **Total** | **-0.032** | |

R per slot x Rs 50,000 x 371 trades a year (portfolio replay). The per-slot waterfall and the portfolio replay differ because the portfolio applies the capital and risk caps and skips trades.

**Unexplained.** The waterfall sums to the daily slot return. The executed-trade gap remains unresolved in this snapshot. What it cannot say is how much of the weak signal and ranking steps is information the system does not hold (delivery, derivatives positioning, events): that share is unknown until those datasets pass their gates. See the prediction report for how much better a model ranks the same candidates with the data held.

## 3. Limitations of the replay

- **Survivorship.** 2316 names are in the panel. The source lists 1724 suspended or delisted names and served 12 of them. Names that later left the exchange are almost all missing, so candidates that ended in a collapse or delisting are under-represented. The direction of the bias is upward (results look better than they were).
  - If 1% of candidates came from missing names and each lost 1R more than average, the lane result moves by -0.010R a slot.
  - If 2% of candidates came from missing names and each lost 1R more than average, the lane result moves by -0.020R a slot.
  - If 5% of candidates came from missing names and each lost 1R more than average, the lane result moves by -0.050R a slot.
  - If 10% of candidates came from missing names and each lost 1R more than average, the lane result moves by -0.100R a slot.
- **Datasets absent, by period.**
  - delivery volume (all of 2017-2025): delivery-based scanner reasons never fire; the delivery family is untested
  - intraday bars (before 2022; after 2022 only 152 instruments at 30 minutes): entries and exits are settled on daily bars; a stop and a target inside one bar resolve to the stop
  - bid, ask and depth (all): fills are at the trigger or the open plus the fixed slippage in core.costs; no queue or impact model
  - derivatives history (open interest, option chains) (all): index F&O is not part of the replay
  - corporate-action events (all): returns use the source's adjusted series; a one-day move above 45% is masked as unknown
- The universe is filtered at Rs 1 crore median daily turnover as of each session.
- The replay years 2017-2025 were already used by earlier studies: nothing here is a confirmation.
- The account simulation uses a fixed Rs 50,000 risk a trade and does not compound.

## 4. Benchmarks on the same candidates (historical simulation, walk-forward)

| Ordering of the top five | R a slot after costs | t |
|---|---|---|
| Equal weight, all candidates | -0.027 | -3.37 |
| Production desk rule | -0.024 | -1.71 |
| Simple 12-1 momentum | +0.025 | 2.06 |
| Learned ranking (ridge) | +0.012 | 0.97 |
| Tree ensemble | +0.013 | 0.97 |
| Gradient boosting | +0.013 | 0.98 |
| Pairwise ranker | -0.014 | -2.19 |
| Random five | -0.027 | 0.00 |

Tested on 679,260 candidates over 1686 sessions, years 2019 to 2025, with an embargo of 12 sessions between training and test.

## 5. Exit and entry policy study

40 policy cells were tried on 2018-2021. The cell chosen there (stop|X5_stop_1.5x) improved 2022-2025 by +0.018R a slot (t 1.85), below the pre-set bar, and was not profitable after costs. No policy change is adopted.

## 6. Adaptive against non-adaptive, in date order (historical simulation)

- Adaptive ranking minus the fixed rule: +0.019R a slot, t 1.73, ahead in 6 of 8 years.
- With the strategy monitor (reduce, suspend, retire): +0.038R a slot over the fixed rule, t 3.07, ahead in 7 of 8 years.
- Time in each state: TRUST 66%, REDUCE 19%, SAFETY_STOP 15%. Setups at the end: 0 TRUST, 1 REDUCE, 0 SUSPEND, 16 RETIRED.
- The same replay with 5 injected failures (crash, data failure, storage loss) cost {"benchmark": 0.0, "adaptive": -0.0026826248342845856, "governed": -0.002346663044642979} R a slot; learning continued in date order after each one.
- Being better than a losing rule is not an edge: the adaptive lane still loses after costs in this replay.

## 7. Synthetic laboratory (not market evidence)

- Ranking skill of the adaptive lane minus the fixed rule: +0.045 on changing markets, -0.001 on unchanged and random ones.
- Top five, average of 16 scenarios: adaptive +0.109R a slot, fixed rule +0.063R, a learner told the regime +0.108R.
- A planted change was detected in 184 of 570 cases; the median delay across scenarios is 36 sessions. Gradual changes are mostly not detected as breaks.
- On unchanged and random markets: at most 0.20 false break alarms and 0.62 false rollbacks per 100 sessions.
- Cumulative regret against the best fixed choice is lower for the adaptive lane than for the fixed rule in 12 of 16 scenarios.
- The drawdown safety stop was in force for 23% of sessions on average.

## 8. Alpha discovery

- Daily: 1039 counted trials on window A over 64 features; 6 candidates were taken to window B; **0 survived**. Chance that the best window-A trial is real after deflation for the number of trials: 2.6e-06.
- Intraday: 60 trials on 150 names over 369 days; 0 passed window A after costs.
- Mechanisms that could not be tested for lack of data: delivery and institutional participation (needs daily delivery share); derivatives positioning (needs futures and options open interest history); opening-range and VWAP behaviour (needs intraday bars); announcement event reactions (needs timestamped announcements and results dates); institutional flows, bulk and block deals (needs FII/DII flows, deal disclosures).

## 9. Risk controls added in this release

- Equity: at most 25% of capital and 2% open risk in one sector; a new position correlated 0.60 or more with an open one is refused when their combined risk would exceed 1.5%. Checked on the sized entry before an exploration slot is spent.
- Option entries count at full underlying value: 25% of capital per index and 50% across options and futures.
- Option Greeks for each position and the book are shown on the desk with warnings only; they trigger no action.
- All earlier limits stay: 1% planned risk a trade (0.5% in exploration), 10% a name, 5% open risk, eight exploration trades a day.

## 10. Data coverage and research queue

| Dataset | State | Coverage | Worth acquiring |
|---|---|---|---|
| Daily adjusted OHLCV, NSE equities | HELD | 2316 instruments, 2016-01-01 to 2025-10-31 | HELD |
| Daily history of NSE broad, sector and strategy indices | HELD | 120 instruments, 2012-01-01 to 2025-10-31 | HELD |
| India VIX daily | HELD | inside the index store, 2012-01-01 to 2025-10-31 | HELD |
| 30-minute bars, Nifty, Bank Nifty and 150 liquid F&O names | PARTIAL | 152 instruments, 2022-01-03 to 2025-10-31 | EXTEND ONLY ON EVIDENCE |
| Price history of names no longer listed | PARTIAL | 12 of 1,724 suspended or delisted names served by Upstox | YES (needs the DalalOS key and the Mac's request ledgers (no purchase before both); budget 5,000 credits) |
| Daily delivery quantity and share | MISSING | not held | YES (needs the DalalOS key and the Mac's request ledgers (no purchase before both); budget 5,000 credits) |
| Splits, bonuses, dividends with ex-dates | PARTIAL | adjusted prices held; event file quarantined | NO (current source) |
| Futures and options open interest by contract, participant-wise positioning | MISSING | not held | YES (needs the DalalOS key and the Mac's request ledgers (no purchase before both); budget 5,000 credits) |
| FII and DII daily net flows | MISSING | not held | YES, AFTER DELIVERY AND DELISTED (needs the DalalOS key and the Mac's request ledgers (no purchase before both); budget 5,000 credits) |
| Bulk and block deals | MISSING | not held | YES, AFTER DELIVERY AND DELISTED (needs the DalalOS key and the Mac's request ledgers (no purchase before both); budget 5,000 credits) |
| Result dates and corporate announcements with timestamps | QUARANTINED | source failed its validation gate | NOT YET |
| Crude oil and USDINR daily | MISSING | not held | NO |
| Historical bid, ask and depth | UNAVAILABLE | no permitted historical source | FORWARD ONLY |
| Historical option chains with IV and Greeks | UNAVAILABLE | no permitted historical source | FORWARD ONLY |
| Point-in-time fundamentals | QUARANTINED | source failed its validation gate | NO (current source) |
| Global index and rates series | UNAVAILABLE | no permitted historical source | NOT YET |

Research queue, ranked by expected value per unit cost: ALR-L1-FORWARD (READY); CAPACITY-SELECTION (READY); INTRADAY-FINER (READY); DAILY-PV-MORE (READY); EARNINGS-DRIFT (WAITING FOR DATA); PRE-CLOSE-ENTRY (WAITING FOR DATA); OPTIONS-VRP (WAITING FOR DATA); FLOW-BREADTH-SHOCK (WAITING FOR DATA).

Source register: 103 sources (22 ADOPTED (idea, own code), 33 PARTLY ADOPTED, 37 REJECTED, 11 DEFERRED (needs data)); see source_register.md.

## 11. The twelve proofs

| # | Proof | How it is shown | Where |
|---|---|---|---|
| 1 | Data repair | validation gate per dataset; a failed gate holds research back, a passed gate releases it | tests/test_adaptive_service_and_desk.py::test_matrix_states_and_a_passed_gate_releases_waiting_research; tests/test_credit_ledger_and_transfer.py |
| 2 | Hidden-signal discovery | the lab finds a planted signal | tests/test_alpha_discovery_release.py::test_lab_finds_a_planted_signal_and_not_a_random_one |
| 3 | Rejection of random signals | the same test; on real data 1,039 trials produced no lead | tests/test_alpha_discovery_release.py; alpha_lab_summary.json |
| 4 | Reversal detection and adaptation | synthetic reversal scenarios; break alarms and recovery | synthetic_adaptation.json; scorecard_synthetic.json |
| 5 | Full paper lifecycle | scan, freeze, order, fill, mark, exit, settle on the production code | research/synth_lab/pipeline.py; synthetic_pipeline_faults.json |
| 6 | Learning from outcomes | settled cohorts teach the learners once, in date order | tests/test_adaptive_service_and_desk.py::test_freeze_is_once_per_session_and_settle_teaches_once |
| 7 | Retirement of decaying strategies | reduce before suspend, retire what stays broken | tests/test_alpha_discovery_release.py::test_monitor_reduces_before_it_suspends_and_retires_what_stays_broken |
| 8 | Recovery from application and storage failures | torn state file, dead price store, corrupt bar, restart | tests/test_adaptive_service_and_desk.py::test_a_torn_state_file_falls_back_to_the_previous_save; synthetic_pipeline_faults.json |
| 9 | Honest benchmark comparison | equal weight, random, momentum and production on the same candidates | prediction_summary.json (section 4) |
| 10 | Working dashboard and reporting | desk panels with separate evidence columns | frontend/src/dailyDeskView.test.ts; screenshots |
| 11 | Overnight research | allocator queue with experiment memory and duplicate blocking | tests/test_adaptive_service_and_desk.py::test_allocator_blocks_a_repeated_failure_and_demotes_a_failing_family |
| 12 | Learning that persists across restarts | state and scorecard history on disk, inside the release backup | tests/test_adaptive_service_and_desk.py::test_scorecard_history_is_one_row_a_day_and_survives |

## 12. Tests

Full local run: `files=661 failed=6 seconds=1173 sha=d08aaf1cd031+worktree`.
Unresolved failures: tests/test_atomic_writers.py exit=1; tests/test_broker_audit_20261121.py exit=1; tests/test_fno_full_lifecycle.py exit=1; tests/test_fo_premium_daily_supervision_failclosed.py exit=1; tests/test_fo_paper_runtime.py exit=1; tests/test_money_paths.py exit=1
Remote CI was not run from this environment.

## 13. Not done or not verified

- No forward session has settled: every forward column on the desk is empty until real sessions accumulate.
- The current-market daily scan is NOT READY in this environment (no admissible current data, no broker session); the daily workflow was exercised on synthetic and fixture data only.
- Delivery volume, option-chain history, fundamentals and dated announcements are missing; the families that need them are untested.
- DalalOS data was not purchased (secure key and Mac ledger not available here).
- Telegram once-only reporting was not exercised against the real service in this environment.

## 14. Install, backup and rollback on the Mac

```
bash scripts/quantterm_release.sh install      # backs up state, installs, starts, verifies
bash scripts/quantterm_release.sh verify
bash scripts/quantterm_release.sh backup       # includes logs/adaptive (learning state) and logs/research (gates, experiment memory)
bash scripts/quantterm_release.sh rollback <backup_dir>
bash scripts/quantterm_release.sh lifecycle    # fixture proof per strategy, including ALR-L1
```

New Python dependencies in this release: none beyond requirements.txt (numpy, pandas, scikit-learn, pyarrow already present). New frontend dependencies: none.
