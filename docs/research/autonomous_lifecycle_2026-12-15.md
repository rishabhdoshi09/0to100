# The autonomous research lifecycle (15 Dec 2026)

**Owner directive (15 Dec):** QuantTerm itself must generate, prioritise, schedule, persist, learn from,
forward-test, monitor and replace research without a developer or an LLM, with resource-aware scheduling,
safe recovery, and no change to frozen experiments, protected holdouts or approval boundaries.

## What already existed, and the gap

| Capability | Existed before 15 Dec | Ran without a developer? |
| --- | --- | --- |
| Hypothesis generation | `native_discovery.engine` (primitive screening), `search.py` (bounded expression search) | No |
| Multiple testing | LORD++ over the discovery stream (`fdr.py`); settled-hypothesis gate | Only when invoked |
| Confirmation | `confirm.py` (frozen, hand-written preregistration; MAX-specific sign and level) | No |
| Learning | Beta posterior per mechanism over *screen* outcomes only | Confirmations never fed back |
| Forward testing | v5 lanes (hand-registered, frozen) | Yes, once registered by hand |
| Decay / replacement | `decay.py` (CUSUM, cross-family nomination) | Never called |
| Scheduling | research supervisor ran ledgers only | Discovery and confirmation never scheduled |

## What was built (code on `claude/p0-canonical-20261213`)

**`research/native_discovery/lifecycle.py`**: one bounded, restart-safe step per call. Every action is
appended to `actions.jsonl` in the lifecycle root.
1. **LEARN**: every finished frozen confirmation is fed into the mechanism's *confirmation* posterior,
   once each.
2. **FORWARD**: every CONFIRMED finding gets a write-once forward lane. There is no duplicate when a frozen
   ledger already forward-tests the primitive (v5).
3. **DECAY**: forward rank ICs are replayed through the CUSUM monitor. On decay, the belief is marked
   DECAYING (never deleted) and a replacement from *another* mechanism family is nominated.
4. **HEAVY**: at most one of these, and only when the governor allows:
   - resume an interrupted look with a disclosed note (at most 2 times, then ABANDONED: spent, with no
     statistic);
   - auto-preregister and run the best eligible confirmation;
   - one discovery cycle (an expression search at most weekly once every primitive is screened);
   - IDLE.

**Prioritisation and distinctness.** Nominations come first. After them, leads are ordered by
P(screen pass) × P(confirm | pass) of their mechanism, then by discovery p-value. Only one look per
mechanism is allowed per validation window; a second is deferred and recorded once.

**Guarding against repeated tests, leakage and false discoveries:**
- The settled-hypothesis gate decides every confirmation. It refuses consumed periods, confirmatory looks
  at variants on consumed data, and the reserved holdout (2025-11-01..2026-11-30) unless the owner opens it.
- A refusal is recorded once and never retried.
- Each confirmation's level comes from a **separate LORD++ stream**. That level is written into a write-once
  preregistration, with its SHA-256 in the action ledger, *before any data is read*.
- The confirmation stream uses γₜ = 1/(t(t+1)). LORD++ controls the mFDR for any non-increasing γ summing to
  1; this schedule was fixed before the stream's first test, front-loaded for a stream of tens of tests.
  The first level is 0.0125.
- Discovery keeps its own stream. The holdout is never read.

**Learning.** Two conjugate Beta-Binomial models per mechanism:
- P(screen pass), from catalogue priors;
- P(confirm | pass), Beta(1, 1).

A discovery pass is FDR-controlled, not error-free, so the two are not pooled. The value of information is
P(pass) × P(confirm | pass) × untested share. Until a confirmation exists the second factor is 0.5
everywhere, so earlier orderings are unchanged.

**Forward testing.** `research/prospective/shadow_research_auto.py` predicts each lane only on freezes
committed *after* its registration, with no backfill.
- A lane-less session gets an explicit `NO_ACTIVE_LANE` record. The ledger can therefore run before its
  first lane exists, and no developer is needed when one appears.
- Its daily report measures each lane's rank IC on admissible, non-overlapping formations, using v5's
  admissibility rules. That is the series the decay monitor reads.
- It has no authority and creates no BUY.

**Resource-aware scheduling (`research/prospective/ops_supervisor.py`).**
- `research_governor` refuses heavy research when any of these holds:
  - not on AC;
  - market hours;
  - the latest session is not yet frozen and its deadline has not passed;
  - an on-time prediction is still due;
  - free swap is below 1,100 MB or free disk below 4 GB;
  - another heavy job (benchmark, backtest, pytest, store rebuild, confirmation runner, collector tick) is
    running.
- `research_dispatch` starts the lifecycle as a detached worker in its own session. When heavy work is
  refused, the worker runs only the light learn/forward/decay part. A heavy worker is **stopped** as soon as
  time-critical work appears; its records make the step resumable.
- The checkout identity is checked before every start. `QT_RUNTIME_ROOT` comes only from the reviewed
  CONFIG.
- `ops_supervisor governor` gives shell runners (the nightly benchmark) the same answer.

## Controlled demonstration (synthetic FIXTURE panel, not market evidence)

`python -m research.native_discovery.lifecycle demo --out <dir>` plants a reversal that is present in both
the development and validation periods, and an overnight-gap effect present in development only. It then
calls `step()` in a loop, choosing nothing itself. Result on 15 Dec, test `test_native_lifecycle.py`:

| Step | What QuantTerm decided |
| --- | --- |
| 1 | Discovery: `intraday_mean_21` PROMISING (IC +0.21) |
| 2 | Auto-preregistered confirmation at α = 0.0125 (LORD++ test 1): **NOT CONFIRMED** (validation IC −0.04). P(confirm) for the overnight family fell from 0.50 to 0.33 |
| 3–6 | Discovery of the remaining primitives; `overnight_mean_21` PROMISING but deferred (same mechanism, same window) |
| 7 | Discovery: `reversal_5` PROMISING (IC +0.14) |
| 8 | Auto-preregistered confirmation at α = 0.0042 (test 2): **CONFIRMED** (validation IC +0.245, p 7e-8). P(confirm) for reversal rose from 0.50 to 0.67; forward lane registered |
| 9–10 | Expression search, then IDLE |

Expected yield of `reversal_5` moved from last place (0.056) to third (0.182). The unconfirmed overnight family
lost confirmation probability.

## What still needs a person (honest gaps)

- **Owner decisions.** Opening the holdout, new data sources (D2/D8, the PIT vendor), live trading (locked),
  deploying the desk, the store repair, and any capital or limit change.
- **Expression-search winners** are discovered and tested under LORD++, but automatic confirmation covers
  named primitives only. An expression lead is recorded but not yet auto-confirmed.
- **Forward power.** The v5 MAX lane needs 21 consecutive collected sessions. Every session the host misses
  switches a 21-session lane off for 21 sessions. Forward verdicts take 6–24 months.
- **Host availability.** Everything above runs only while the Mac is awake, on AC and on the network.
  Lid-close sleep, battery drain and network loss stop collection, which no software on the host can fix.

## Host activation and a leakage hole found before it could matter (15 Dec, 23:27-23:48 IST)

- **Activated** at 23:27:33:
  - research supervisor on frozen `caa528dd`;
  - lifecycle worker on frozen `9f97cf99` from 23:43;
  - the `auto` forward ledger, with `first_session` 2026-12-16;
  - v3, v4 and v5 unchanged.

  Each switch was CI-green on its exact SHA, dry-run on a copy of the state, done between ticks, and has a
  rollback recorded in `supervisor/activation/`.
- **First autonomous actions:** at 23:27:51 and 23:48:03, `HEAVY_DEFERRED`. The reasons were free swap
  524/620 MB (below 1,100) and a waiting frozen-confirmation launcher. Nothing heavy started while the machine
  lacked headroom.
- **Leakage hole, closed.** Before any heavy step ran, a read-only gate check showed that the research
  registry predated six Gauntlet looks. Automatic confirmations of `reversal_5`, `delivery_z_60` and
  `overnight_mean_21` on 2024-11..2025-10 were therefore judged FRESH, although variants of all three had
  consumed 2024-08..2025-10.
  - The registry was re-ingested at once (backup kept). The gate now answers `CONSUMED_PERIOD` for all three.
  - Since `9f97cf99`, every lifecycle step ingests the ledger first. Regression test:
    `test_every_step_ingests_the_results_ledger_so_consumed_windows_refuse`.
- **What this means for the real leads.** The three are confirmable only prospectively (v5 lanes) or on new
  data. The lifecycle records each refusal once. After the frozen MAX look, it learns the verdict and then
  moves to discovery: every primitive is screened, so it runs a weekly bounded expression search under LORD++.
