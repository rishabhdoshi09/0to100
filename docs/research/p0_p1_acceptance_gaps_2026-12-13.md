# P0 and P1 acceptance gaps (13 Dec 2026)

**Trigger:** the independent review of `fa80d4e3` (P0) and `e918d005` (P1 memory) named five gaps that had to close
before P0 and P1 could count as complete.

**Branch:** `claude/p0-canonical-20261213`. Not deployed; production keeps the old code until the owner decides
on a deploy.

## Summary

| # | Gap | Status | Where |
| --- | --- | --- | --- |
| 1 | Disabled `backtest_evaluator` / `signals_for` were containment, not functionality | **Closed.** Real per-spec evaluator on registered splits, independent verifier, canonical `signals_for` | `research/auto_research/canonical_evaluator.py`, `evidence_verifier.py`, `providers.py`, `loop.py` |
| 2 | Settled-idea gate unaware of data, periods, freshness, materiality; not enforced at the boundaries | **Closed.** Gate with dataset lineage, consumed periods, fresh-data replication, material variants and the reserved holdout. Enforced at generation, registration and the production evaluator | `research/knowledge_ledger/gate.py`, `registry.py`, `autonomy/hypotheses.py`, `autonomy/research_loop.py`, ledger schema 2 |
| 3 | Historical ingest could overwrite independent verdicts | **Closed.** Registry verdicts are write-once and HISTORICAL_INGEST-only. Ingest never touches a belief it does not own | `registry.py`, `knowledge_ledger/ingest.py`, `scientific_memory.py` |
| 4 | Quarantined legacy evidence and remaining consumers | **Closed.** Semantics-epoch guard on persisted state. Forward evidence scoped to the same semantics and rules. Unverified paper signals refused. Consumer audit below | `runtime/runtime_state.py`, `runtime/autonomous_loop.py`, `paper_book.py`, `paper_autonomy.py`, `scheduler.py`, `research_loop.py` |
| 5 | Combined CI and Product Acceptance workflows | See "CI" at the end (filled after the push) | GitHub Actions |

## Gap 1: research → verification → paper on one semantics

### The evaluator (`canonical_evaluator.evaluate(spec, split, provider)`)

It runs the spec's own rules through `semantics.py`, the module the paper runtime executes. Fills and costs come from
the same `PaperBook` the paper runtime uses (`india_cash_costs`, 3 bp slippage). It runs on registered splits only:

| Split | Window | Use |
| --- | --- | --- |
| `development` | data start to 2024-10-31 | Discovery screening |
| `validation` | 2024-11-01 to 2025-10-31 | One pre-registered look for development survivors |
| `untouched_test` | from 2025-11-01 | **Refused** (`HOLDOUT_PROTECTED`). Opening it is an owner decision |

- The 2025-11-01 boundary is the reservation the outcome and frontier discovery programmes already enforce.
- An unknown split is refused (`UNKNOWN_SPLIT`).
- `splits_hash()` identifies the definitions.

**Split discipline**
- An entry is allowed only when the spec's whole holding period fits inside the split.
- Bars after a split's end provably cannot change its evidence (tested by corrupting every later bar).

**The ledger**
- Every signal fired is logged as TAKEN, or as REFUSED with the book's reason.
- Every trade is logged with its spec hash and semantics version.
- `provenance()` records:
  - evaluator version;
  - split and splits hash;
  - spec hash and semantics version;
  - snapshot id;
  - the ledger's SHA-256.

### The independent verifier (`evidence_verifier.verify`)

The verifier recomputes the run from raw bars without the evaluator's state. It uses its own date-based truncation
(bisect), its own universe membership (a bar on the date) and its own trade arithmetic. It rejects:

- a foreign spec, rule set or semantics version;
- an unregistered split definition;
- anything outside the split or inside the holdout;
- a signal that was altered, invented or dropped (a dropped losing trade is caught);
- a TAKEN signal without a trade;
- an entry not at the signal fill;
- an exit outside the exit bar's range;
- net R above gross R;
- report aggregates that differ from the ledger.

### The production path (`providers.backtest_evaluator`)

Every call goes through these steps in order:

1. **Split:** only registered splits.
2. **Executability.**
3. **Pinned research snapshot**, or the report is invalid. Nothing is fabricated.
4. **Settled-hypothesis gate.**
5. **Pre-registration (validation only):** a CONFIRMATORY row is registered in the Experiment Registry before
   anything is computed. A second look at the same definition is refused.
6. **Evaluate, then verify.**
7. **Record:** the look records `verified` and the full provenance.

An unverified evaluation is invalid evidence, and its registered look becomes REJECTED. Every evaluation's ledger
is archived to `logs/research/evaluations/`.

### Paper entries (`providers.signals_for`)

- The spec's own rules on the pinned snapshot, for the exact session.
- A snapshot whose latest session is not the requested date is stale and gives no entries.
- A refused spec gives no entries, with the reason logged.
- Every signal is verified against the spec's hash and semantics version.
- It never reads scanner results.

### The discovery loop (`auto_research/loop.py`)

Before, every candidate was evaluated directly on `untouched_test`, so the holdout was spent by screening. Now
candidates are screened on development, and survivors get one validation look. Proposals cite validation evidence.

## Gap 2: settled-hypothesis gate

**One question at three boundaries:** may this idea be looked at, on this data, at this stage?

- **Dataset identity and lineage.**
  - `dataset_id` names the dataset.
  - `lineage` names the history the evidence is about. Every NSE price or event panel (desk store, its copies, the
    Upstox panel, the learning ledger) is `IN_EQ_MARKET`.
  - Another vendor's prices for the same sessions are not fresh evidence.
  - Vendor evaluations have `vendor:<name>`.
- **Consumed periods.**
  - Evaluated, spent, development, reserved and holdout-used windows all consume their period for their idea.
  - Unknown bounds mean the whole lineage (conservative).
  - Exploratory leads consume the data they were found in, so a lead is never its own confirmation.
- **Fresh evidence.**
  - A settled idea may be replicated on a period it never used (`REPLICATION_ON_FRESH_DATA`).
  - It may never be re-tested on its own period (`SETTLED_ON_THIS_DATA` / `CONSUMED_PERIOD`).
- **Material differences.**
  - Same signature with different definition hashes, or an idea named in `related`, is a variant.
  - A variant may be explored on consumed data (`MATERIAL_VARIANT`, disclosed).
  - A confirmatory look at a variant needs fresh data.
  - Grammar specs get their signature from their entry mechanisms (and rank key).
  - A small, reviewed table links mechanisms to ledger ideas they are variants of: breakout pivot to post-breakout
    continuation; 12-1 and other return ranks to the momentum records.
- **Holdout.**
  - Windows touching 2025-11-01 to 2026-11-30 are refused without an owner decision reference.
  - Overlap with disclosed exposure (`EXPOSURE-HOLDOUT-2025-11`) is reported on every decision.

**Ledger schema 2.** Every record carries `dataset_id`, `lineage`, `start`, `end` and `use`. Prose periods are
widened to whole months or years. Unknown periods stay `null` (whole lineage). `ingest.load` validates them.

**Enforcement**

| Boundary | Behaviour |
| --- | --- |
| Generation: `hypotheses.propose_hypothesis(..., gate_split=)` | Refused proposals return `settled: <code>`. `research_loop.execute_pipeline` stops with decision `SETTLED` and runs nothing |
| Registration: `registry.register_hypothesis` | A new row with gate identity, or any CONFIRMATORY row, is checked. A refusal raises `SettledHypothesis` (a `ValueError`) and writes nothing. A confirmatory row without identity is refused. Re-registering an existing id stays idempotent. Unstructured discovery registrations (existing programmes) are unchanged |
| Production evaluator | Gated before computation, as above |

**Consequence (stated, not hidden):** the validation window (2024-11 to 2025-10) lies inside the autopsy's consumed
period, so a confirmatory look at any breakout-pivot variant is refused. The same holds for 12-1 momentum: its
prereg window is unknown, so the whole lineage is consumed. Those ideas now need forward data after the reserved
holdout.

## Gap 3: protecting independent verdicts

**Registry**
- `record_historical_verdict` writes only rows registered with stage `HISTORICAL_INGEST` (`not_historical`
  otherwise).
- It writes only while the row has no verdict. A different verdict is `verdict_exists`, with an atomic
  `result IS NULL` update.
- `record_result` refuses HISTORICAL_INGEST rows (`historical_verdict_immutable`).

**Ingest**
- A changed verdict under the same `ledger_id` stops the ingest. A corrected ledger needs a new `ledger_id`, which
  registers new rows and keeps the old verdicts.

**Memory**
- A belief that exists under another hypothesis id is left exactly as it is and reported under `conflicts`.
- A belief this ingest already wrote is not rewritten, so there is no timestamp or event churn.
- Ingested beliefs now link their registry row (`hypothesis_id`).

## Gap 4: legacy evidence cannot reach allocation, readiness or promotion

**Production facts (read-only, 13 Dec):**
- `experiments.db`: 0 rows.
- `scientific_memory.db`: 0 beliefs.
- `intel_book.json`: one closed trade (`QT_RECO_ENSEMBLE`), none from STR strategies.
- `auto_research/paper_book.json`: absent.
- `runtime_state.json`: 34 STR states, all allocation 0.

**Consumer audit:**

| Consumer | Reads | Protection |
| --- | --- | --- |
| Allocation (`AB.decide`, `current_risk`) | `RuntimeState.allocation_pct` | Epoch guard: a state persisted before semantics v1 has allocation, risk budget, card and allocation links reset on load and on `get()`. Pause, retire, cooldown and failures are kept. The reset is recorded in `legacy_reset`, and is idempotent |
| Promotion / lifecycle | `RuntimeState.lifecycle` (written, not read by any gate) | Forward stages reset to PAPER_EVALUATION. RETIRED and DECAYED are kept |
| Evidence cards → allocation, graduation | In-sample cache, plus forward paper trades | Cache key carries `sem1` (P0). Forward trades count only with the same semantics version and the same rules hash (`PaperBook` trades now carry both) |
| Readiness (`context_builder`) | The spec's rules and data history | Reads no persisted evidence |
| Hypothesis generation (`research_loop` diagnostics) | `PaperBook` stats, `unsupported_runtime` | Spec-scoped stats. The flag is reset by the epoch guard and re-derived each cycle |
| Calibration and family priors (`scheduler`, `PaperAutonomy.forward_R`) | `PaperBook` stats | Spec-scoped (current epoch) |
| Retirement (`PaperAutonomy.review_and_adapt`) | `PaperBook` stats | Retires on a proven loss in either view. Retirement only restricts; nothing that keeps or allocates reads the legacy view |
| Paper entries (`PaperAutonomy.trade_day`) | Signal dicts | Refuses any signal failing `verify_signal` (hash, semantics) |
| Display (`EventStore.latest_cards` / `reconstruct`) | Stored cards | Display only; no decision path reads them |

**Tests:** `tests/test_p0_epoch_guard.py`.

## P1 continued: five information states (addendum 3)

`research/learning/features.py` and `research/learning/models.py`.

| State | Meaning | Treatment |
| --- | --- | --- |
| `OBSERVED` | Measured as of the decision time | The only state that becomes a number |
| `UNKNOWN` | Not available from any permitted source | Not a number |
| `STALE` | Older than the feature's `max_age_days` | Not a number; age recorded in `attrs["notes"]` |
| `UNRELIABLE` | Contradicted, or fails validation | Not a number; conflict recorded |
| `NOT_YET_AVAILABLE` | Not published by the decision time | Not a number; a present value is never back-filled |

**`cs_rank` and `matrix()`**
- Ranks are taken among observed values only. An unknown is NaN, never the centre and never 0.0.
- A **required** feature in any other state refuses the row (`attrs["refused"]`, `MissingRequired` when none
  remain).
- An **optional** feature keeps the row, with an explicit `<feature>__known` indicator.
- `missingness()` reports state counts and missing rate per feature, overall and per cohort.

**Models: no silent fill and no fixed penalty**
- `ridge` uses the missing-indicator method only when the spec includes the indicator. The indicator's fitted
  coefficient carries the absence's effect, learned in either direction (tested). A NaN without its indicator
  refuses.
- `hgb` takes NaN natively.
- `rank_average` averages the observed features only.

**Fundamentals:** `results_seen_5d` is no longer reported as a fabricated 0.0 when the series was never observed.
It is `NOT_YET_AVAILABLE` (seen later) or `UNKNOWN`. A zero revenue base is `UNRELIABLE`. States are in
`attrs["states"]`.

**Tests:** `tests/test_p1_information_states.py`. Two older assertions that encoded the neutral fill were updated:
- `test_learning_infra`: an unknown rank was 0.0;
- `test_upstox_fundamentals`: an unobserved series reported "no new results".

## Measured outcome on production data (read-only)

The active research snapshot (`cdbd3320834404d8`, Kite daily refresh) holds 2,489 instruments, but only
**2025-06-25 to 2026-12-11**.

| Split | Coverage in this snapshot | What the evaluator returns |
| --- | --- | --- |
| Development (to 2024-10-31) | 0 sessions | `NO_DATA` |
| Validation | About 4 months (from 2025-06-25), before warm-up | Very thin |
| Everything from 2025-11-01 | The protected holdout | Refused |

So after a deploy, the canonical path will truthfully produce almost no discovery evidence. The binding constraint is
research-grade history in a pinned snapshot: store repair, or a point-in-time vendor (owner decisions). The code is no
longer the constraint.

**Disclosed:** the paper runtime's in-sample evidence cards (`scheduler._insample_evidence`) still use all snapshot
history before the session. In this snapshot that includes holdout-period sessions. This is paper allocation context,
not a confirmatory look at any idea, and it is unchanged here. It is listed for the P2 evidence review.

## Tests (Mac guard, sequential, nothing alongside the benchmark)

New:

| File | Count | Covers |
| --- | --- | --- |
| `test_p0_canonical_path.py` | 20 | Gap 1 |
| `test_p1_settled_gate.py` | 20 | Gap 2 |
| `test_p0_epoch_guard.py` | 9 | Gap 4 |
| `test_p1_memory_ingest.py` | 12 (5 new) | Gap 3 |

Updated:
- Tests that hand-build paper signals now stamp them with the spec's hash and semantics version, as the canonical
  runtime does. Unstamped signals are refused by design.
- The scanner-hook test is isolated from host snapshots.

New in this round also: `test_p1_information_states.py` (13).

**Affected suites** (97 files, Mac guard, sequential, run before the benchmark slot): 1,676 passed, 11 failed
and 1 collection error in 8 files.
- 7 of the 8 files fail identically on the untouched base `e918d005`: FastAPI app import, host-migration
  and worker-timeout tests under the guard environment. Pre-existing and environmental.
- The 8th (`test_historical_paper_loop[False]`) failed once, then passed 4 of 4 re-runs (21/21 each). It passes
  on base. Treated as transient; CI runs it again.

All 8 learning suites pass.

## CI (gap 5)

**On this branch (`80c3864f`, `17e0ada1`):** CI (12 hermetic shards and the partition audit), Terminal UI, Host
Migration Gate and the Dependency Advisory all pass.

**Product Acceptance (real-data lane) cannot pass on this line by design:**
- `operations/market_ops.py` installs the E3 egress guard, and `nse_web` is UNRESOLVED;
- every official bhavcopy download in the runner is refused, so official history never becomes current ("Official NSE
  history is stale and the data refresh did not become current");
- the owner's D2 (12 Dec) covers private research on held archives, not new automated NSE collection.

A longer readiness wait was tried (`17e0ada1`, 46 minutes), failed the same way, and was reverted (`6692ffb6`).

**The sanctioned route is the labelled fixture lane** built by the cloud routine on `claude/cloud-20261208` (lease
to 16 Dec). It runs the full product on deterministic synthetic history labelled FIXTURE: mechanics only, never
evidence.

**Combined check:** a separate check branch merges this branch with `claude/cloud-20261208` cleanly, with no
conflicts. On that merged tree, under the Mac guard, the P0/P1 suites and the fixture-lane tests pass:
- `test_acceptance_fixture` 15;
- `test_paper_autonomy` 24;
- `test_autonomy_closure` 13;
- `test_intelligence_runtime` 18.

The only local failures are `fastapi` missing from the guard's virtualenv. CI installs it. On the merged tree, CI first failed: `test_fintel_source_gate`. This line registered `dalalos_api` (`fe960688`),
and the cloud branch's FinTel copy of the registry predates that. One integration commit adds the row (`29a9145f`).

**Result on `claude/p0p1-cloud-merge-check-1797169958` @ `29a9145f`:** every workflow passes:
- CI;
- **Product Acceptance (fixture lane)**;
- Terminal UI;
- Host Migration Gate;
- Dependency Vulnerability Advisory;
- FinTel Source Gate.

Only "Product Acceptance (real data)" is red, by its design: "D2 covers held-archive research only, not CI
acquisition".

**When the cloud lease ends (or on the owner's word), merge the two lines with that integration commit.**
