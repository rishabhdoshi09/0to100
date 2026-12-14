# Can QuantTerm discover alpha by itself? Architecture audit (12 Dec 2026)

**Owner directive (12 Dec):** QuantTerm must be the researcher; Claude is the developer. The system should
discover, formalise, test, remember and evolve hypotheses without recurring Claude sessions or owner prompts.
It must reuse the existing architecture: no parallel system, no indicator stacking. Every generated strategy
must pass data-integrity, statistical, out-of-sample and paper validation before it can execute. Protocols,
the protected holdout and the live lock stay as they are.

**Method:** code reading on `claude/integration-20261208` (02778a2e), plus read-only queries of the
production stores on the host (12 Dec, 21:30–22:30 IST). Nothing was run or changed.

## 0. Verdict

**No. QuantTerm cannot discover alpha on its own today.** Its validation and safety machinery is
institutional-grade. Its discovery machinery is a narrow tuner, and in production it is idle.

- **It runs every day and has discovered nothing.**
  - `research_cycle` has run 448 times: 224 ended EVIDENCE_ACQUISITION and 224 RETEST_WITH_MORE_DATA. It
    produced 0 hypotheses.
  - `learning_cycle` has run 442 times; the latest runs report 34 diagnostics and 0 paper trades.
  - `tournament_cycle` has run 15 times and graded 0 decisions.
- **Its research memory is empty.**
  - `experiments.db`: 0 experiments (last written 26 Jul).
  - `scientific_memory.db`: 0 beliefs (26 Jul).
  - `auto_research/knowledge.json`: `{"families": {}}`.
  - The December research (H-EAR-01, H-INS-01/02, E2, B1, 12-1 momentum, LOWVOL, 17 setups, the autopsy)
    exists only in markdown. The system cannot see it, so it cannot avoid repeating it.
- **Its vocabulary is closed.** Hypotheses can only be combinations of 35 hand-named blocks in 11 families, or
  four risk parameters of existing strategies.
- **One discovery path cannot discriminate (defect).** `auto_research.providers.backtest_evaluator(spec, split)`
  ignores both arguments and returns the frozen EXP-006 momentum-breakout backtest for every candidate.
  Every grammar-generated strategy receives identical evidence. The path is dormant in production, so no
  wrong result has shipped.

The binding gap is not validation. It is **generating hypotheses that carry new information**, and
**running the generate → test → remember loop as a supervised job**, not as Claude-written scripts.

## 1. Capability audit

| Required capability | What exists | Production state | Gap |
| --- | --- | --- | --- |
| Discover unknown methodologies or anomalies | `strategy_studio/discovery.py` (budgeted grammar search; logs every attempt; multiple-testing burden, complexity penalty, simpler-baseline check); `autonomy/discovery_programme.py`, `frontier_discovery.py`, `outcome_discovery.py` (bounded preregistered information tests on an isolated Gauntlet snapshot) | Grammar search dormant, and its evaluator is defective (§0). Programme is hard-coded to 4 hypotheses with `BUDGET = 3`. Discovery is off on the desk (`QT_OUTCOME_DISCOVERY_CHECKPOINT` unset) | No open-ended search; no evaluator that scores what a candidate actually says |
| Expand the vocabulary without supplied names | `strategy_studio/grammar.py`: 15 price, 8 participation, 6 context and 6 fundamentals blocks, 11 families. `generate()` takes the **first k** blocks of a family, not combinations | Static | No typed composition (operators over primitive fields); no way to admit new data fields |
| Generate economically justified, testable hypotheses | `autonomy/hypotheses.py`: gap planner, hash de-duplication against scientific memory, version bump, "no LLM writes code". `research_loop._changes_for` | Mutates only `max_holding_days`, `turnover_cap`, `max_positions` and `regime_conditions` of existing paper strategies. Starved: under 10 forward trades means "acquire evidence" | Hypotheses come from paper P&L of strategies with no edge, never from economic mechanisms or new data. This is tuning, not discovery |
| Identify missing data and information | `autonomy/evidence_acquisition.py`, `acquisition_planner.py`, `data/source_permissions.py` (source registry), `learning/features.py` (each feature declares source, permission and when it is knowable) | Evidence acquisition asks only for more paper samples. Data-gap reasoning (B1 needs acceptance data, PEAD needs first-release fundamentals, market-cap history is missing) lives in docs | No machine-readable data-needs ledger linking a blocked hypothesis to the dataset that would unblock it |
| Translate methods into reproducible rules | `strategy_studio/spec.py` (`StrategySpec`, versioned, complexity), `core/evaluation_spec.py` (one rulebook), `research/preregistered/*.json` with frozen hashes, `feature_schema.py`, `feature_store.py` (immutable snapshots) | Works for hand-registered studies (XS8, H-INS) | Specs can only express grammar blocks. Cross-sectional scores (XS8, H-INS) are written by hand in Python |
| Backtest and independently validate | `research/harness.py` (DSR, PSR, White's Reality Check, BH-FDR, Holm, PBO, purged/embargoed CV, block bootstrap, power, alpha/beta); `factor_eval.py` (overlap-robust primary test, quantile spreads, net portfolio, delisting stress); `overlap_inference.py`; `gauntlet/` (validator, ledger, freeze, registry); `alpha_ledger.py` (52 family-wise looks a year); `experiment_selection.py` (value of information); `research/prospective/shadow.py` (forward prediction ledger); `fullpanel.RESERVE_BOUNDARY` (holdout) | Strong and tested; used for every December study | **Keep as is.** Missing: one global trial counter that every generated candidate increments, so deflation (DSR, PBO) reflects the true search size |
| Persistent memory, including negative results | `research/registry.py` (preregistration, champion/challenger), `scientific_memory.py` (beliefs, failed hypotheses, retirements), `evidence_graph.py` (provenance), `auto_research/knowledge.py` (family trust), `market_memory.py` | All empty in production | Nothing writes to them: the runners write JSON reports and markdown. No ingest of past results |
| Evolve strategies on verified evidence | `product/evolution/*` (champion vs challenger PAPER tournament, immutable policy versions, promotion ladder); `product/challenger_learning.py` (L2 logistic, ordering-only, OBSERVING → SHADOW → PAPER_ACTIVE); `research/learning/models.py` and `evaluation.py` (registered models, bootstrap ensembles, conformal intervals, PBO) | 5 seeded equity challengers, unchanged since 9 Nov. All are re-weightings of the scanner score, whose inputs the autopsy shows carry no selection information. The learner influences 0 decisions | It evolves weights over a zero-information feature set. Evolution must operate over **validated** signals |
| Run without Claude or the owner | `autonomy/supervisor.py` + `job_store.py` (durable, idempotent, restart-safe), `resource_governor.py`, schedules, Telegram | Desk operations are autonomous. **Research is not:** every heavy study runs from Claude-written launchd scripts | No supervised, resource-guarded, budgeted research job that runs search → validate → remember |

## 2. Why nothing has been discovered (root causes)

1. **Wrong hypothesis source.** The loop mines the forward paper P&L of strategies that have no edge, and changes
   their holding period or turnover. That is "repeated optimisation of failed hypotheses" by construction.
2. **Closed, technical vocabulary.** 35 named blocks, mostly chart-derived: the same information the autopsy
   found empty (selection excess within ±0.1% of zero at 1–60 sessions against four benchmarks).
3. **No discriminating evaluator.** The grammar path scores every candidate with the same backtest. The
   discriminating engine (`factor_eval` and the harness) is used only by hand-written studies.
4. **No memory.** The system cannot know that dividend-announcement drift FAILED (E2-D), that 12-1 momentum
   was not significant, or that the 17 setups lose. A naive discovery engine would rediscover and re-spend
   looks on all of them.
5. **Research is outside the scheduler.** The supervisor owns desk jobs. Studies need a human-supervised
   script, so research stops whenever Claude or the owner stops.

## 3. Three engines and how they fit together

The three are complementary. None should run alone.

| Engine | What it is good at | What it must never do | Where it lives in QuantTerm |
| --- | --- | --- | --- |
| **Conventional ML** (regularised regression, gradient boosting, conformal) | Combining several features that are each validated; estimating expected excess return with honest uncertainty | Discover information from features that have none (E3: Ridge and LightGBM hurt); see untouched data during fitting | `research/learning/models.py` and `evaluation.py`; `product/challenger_learning.py` as the paper-ordering consumer |
| **Evolutionary search** (mutation and recombination of typed rule expressions under a complexity cap) | Exploring a large, structured hypothesis space cheaply on a discovery partition | Run unbounded (every trial must be counted and deflated); validate its own output on the data it searched | `strategy_studio/discovery.py` (budget, attempt registry, complexity), extended to a typed expression grammar; fitness from `factor_eval` |
| **LLM-assisted knowledge discovery** | Turning literature and economic reasoning into *mechanisms*: what information, why it should predict, with what sign and horizon, which dataset is needed; explaining and filing negative results | Write executable code, choose thresholds after seeing results, read outcome data or the holdout, approve anything | New thin adapter feeding `autonomy/hypotheses.py`: schema-validated hypothesis cards only. Optional: the loop works without it |

**Composition.** The LLM proposes *where to look* and *why*. Evolutionary search explores *what exact rule*
inside that neighbourhood. `factor_eval` and the harness decide *whether it is real*. ML only *combines*
survivors. The Evolution Engine decides *which validated combination runs in paper*. The human decides
*live*.

## 4. The data reality

| Sample | Status |
| --- | --- |
| 2010–2013 raw bhavcopy (`history-legacy-2010-2019`) | Held, **not admitted** as a panel (corporate-action quality must pass the validator) |
| 2014–2017 outcomes | Being used tonight by XS8 stage A |
| 2018 – Oct 2025 | **Consumed** by E3's stock studies, the walk-forward and the autopsy |
| Nov 2025 – Nov 2026 | **Protected holdout**, reserved for XS8 stage C (one look) |
| Dec 2026 onward | Fresh, forward only: prospective collector plus shadow ledger (Q5 failed on host outages; must restart) |

**What this means:**
- Almost all history is already consumed. Searching it can only **nominate** candidates.
- Confirmation must come from:
  - (a) 2010–2013, if it passes the validator;
  - (b) forward shadow predictions, which accumulate at the market's pace;
  - (c) the holdout, by frozen protocol only.
- For a monthly-rebalanced signal with IC ≈ 0.03, two years of forward data give only about 27% power. The
  search must therefore favour **large, economically motivated effects** and information the market prices
  slowly. It cannot rely on mining marginal price patterns.
- **Information available now (D2 confirmed):**
  - delivery %;
  - corporate actions;
  - results dissemination timestamps;
  - insider (PIT) disclosures, 2015–2019 plus the successor feed;
  - bulk and block deals;
  - price-band hits and index events;
  - FII/DII context.
- **Most valuable missing data:** point-in-time fundamentals and market-cap history. This needs a vendor; only
  the owner can buy one.

## 5. Target loop: every step reuses an existing module

```
hypothesis cards (LLM adapter, optional) ──┐
scientific memory: what failed, what holds ─┼─> autonomy/hypotheses.py (gap planner, dedupe, versioning)
data-needs ledger (source_permissions)  ────┘                 │
                                                              v
             typed expression grammar (strategy_studio/grammar.py + learning/features.py registry)
                                                              │  evolutionary search, budgeted,
                                                              v  every trial counted
   discovery partition ── factor_eval information test, neutralised to simple baselines
                          (market, size/liquidity, 12-1 momentum, sector, short-term reversal)
                                                              │ survivors (deflated by total trials)
                                                              v
   economic gate ── factor_eval portfolio net of core.costs, turnover, capacity, delisting
                    stress, drawdown, vs investable benchmarks (Nifty 50/500 ETF proxies, EW)
                                                              │ experiment_selection: is a look worth it?
                                                              v alpha_ledger: spend one look
   confirmation ── 2010–2013 (if admitted) or prospective shadow ledger (forward, frozen spec hash)
                                                              │
                                                              v
   registry + scientific_memory + evidence_graph (PASS and FAIL both written)
                                                              │ validated signals only
                                                              v
   learning/models.py combines them → Evolution Engine paper tournament → graduation (human-only live)
```

Scheduled by the supervisor as one new job type (off-hours, guarded by `resource_governor` for AC power,
swap, one heavy job at a time and a stop deadline before the session). This replaces Claude-written launchd
queues.

## 6. Simplify: what to stop doing

- `research_loop._changes_for` parameter mutation of edgeless strategies: replace with the loop above.
- The `backtest_evaluator` that returns EXP-006 for any spec: make it refuse (INVALID) until a real per-spec
  evaluator exists.
- Seeded evolution challengers that re-weight the scanner score: retire after tonight's learning result; re-seed
  only from validated signals.
- Chart setups stay as context features, not alpha sources (autopsy, 8 Dec).

## 7. Phased plan (each phase ends with a test; no phase changes a gate)

| Phase | Work | Acceptance |
| --- | --- | --- |
| P1 | Make memory real: ingest the December results register, the walk-forward, the autopsy, tonight's results and XS8 into `registry` + `scientific_memory` with hypothesis hashes; every runner writes there. Fix the evaluator defect (refuse) | Re-proposing E2-D or 12-1 momentum is refused as a duplicate; the evaluator returns INVALID for an arbitrary spec |
| P2 | Typed expression grammar over panel primitives (fixed operator set, depth ≤ 3, PIT availability from the feature registry); global trial ledger; baseline neutralisation in `factor_eval` | Synthetic panels: planted signal PASS, noise FAIL at the deflated threshold, a baseline clone (12-1 momentum) rejected as non-incremental |
| P3 | `DISCOVERY_SEARCH` supervisor job: budgeted nightly search on the discovery partition; survivors written to memory | Runs a full night on the host with no Claude session; resumes after restart; never runs in market hours |
| P4 | Survivors auto-registered to the prospective shadow ledger (frozen spec hash); 2010–2013 admission through the validator | Shadow predictions are frozen before 09:15 on 5 consecutive sessions (Q5 restart) |
| P5 | LLM hypothesis-card adapter (provider and cost: owner decision); schema-only output; no access to outcomes | A card with a mechanism, fields, sign and horizon maps onto the grammar or is filed as DATA_NEEDED |
| P6 | ML combiner over validated features only; Evolution Engine policies re-seeded from validated signals | A policy can become CHAMPION only from forward paper evidence; graduation stays human-only |

**Not built:** no new data source without permission, no live path, no change to any frozen protocol, holdout,
look budget, the store-repair approval, or the BUY gate.

## 8. Honest expectations

- In its first months, the system's realistic output is a **machine-readable map of what does not work**, plus a
  small number of forward-registered candidates.
- With price, volume and event data only, the base rate of genuine net-of-cost edges in Indian cash equities is
  low. Point-in-time fundamentals would raise it the most.
- Confirmation of any candidate needs months of forward evidence.
- The design's value: QuantTerm keeps searching, testing and remembering on its own, closes hypotheses
  cheaply and honestly, and can only promote an idea through the same gates that rejected the setups.

## Addendum 1 (13 Dec 2026): native research intelligence only. Supersedes the LLM parts of §3, §5 and P5

**Owner directive (13 Dec):** no GPT, Astra, Claude, external LLM APIs or embedded LLMs inside QuantTerm.
QuantTerm must have its own research intelligence. The owner cited an X article as an architectural reference
(not a blueprint), with these principles:
- find inefficiencies, not tuned indicators;
- forced flows, delayed reactions, microstructure, volatility, behavioural and fundamental effects;
- statistical discovery, symbolic regression, genetic programming and composable primitives;
- a global registry of every attempt;
- deterministic verification kept separate from generation;
- cumulative and adaptive multiple testing;
- information before execution;
- alpha-decay detection and replacement;
- strict separation of research, validation, promotion, execution and risk.

The article itself could not be read: x.com returned HTTP 402, and no mirror was used. Its thresholds,
trade counts, paper durations, crypto assumptions and Rust architecture are **not** adopted, as directed.
QuantTerm's own gates stay unchanged.

**Honest trade-off.** Without a language model, QuantTerm cannot read new papers by itself. Its knowledge grows
two ways:
- the developer encodes documented mechanisms as **data** (a versioned catalogue, not code);
- the system adds relationships it discovers and verifies, each with provenance.

"Discover external research" therefore becomes "explore, by statistics, the mechanism families the catalogue
names, and any relationship the primitives can express".

### Native architecture (reuses existing modules; every arrow is one-way)

| Layer | Role | Existing module(s) reused | Added |
| --- | --- | --- | --- |
| **Knowledge** | What QuantTerm believes about the market | `scientific_memory`, `evidence_graph`, `registry`, `learning/features.py` registry, `data/source_permissions.py` | **Mechanism catalogue** (data). Each family lists its primitive fields, an economic rationale, a prior sign and horizon range, the Indian constraints and the data status (AVAILABLE / PERMISSION_PENDING / NEEDS_VENDOR). Families: forced flows (index changes, F&O ban entry and exit, surveillance-list moves, pledge invocations), delayed reaction (results timing, insider disclosures, bulk and block deals), microstructure (delivery %, overnight vs intraday returns, circuit-limit hits, turnover shocks), volatility (low-vol, vol-managed exposure, idiosyncratic vol), behavioural (52-week-high anchoring, lottery/MAX effect, attention shocks), fundamental (only with point-in-time data) |
| **Intelligence** (generation) | Which new, testable relationships to try | `strategy_studio` (grammar, budget, attempt registry, complexity), `autonomy/hypotheses.py` (gap planner, hash de-duplication) | (1) A **typed primitive grammar**: fields × operators (cross-sectional rank, time-series mean/std/delta over a fixed window set, ratio, decay, event-window, sector-neutral, regime-conditional), depth ≤ 3. (2) **Statistical screening** of single primitives by family. (3) **Genetic programming / symbolic regression** over the grammar, fitness = deflated information on the discovery partition only, with a complexity penalty. (4) **Novelty check**: hash plus behavioural similarity (rank correlation of a candidate's values with every registered candidate) |
| **Verification** | Deterministic, separate, frozen | `factor_eval`, `harness`, `overlap_inference`, `gauntlet` (validator, freeze, ledger), `alpha_ledger`, `experiment_selection`, `fullpanel.RESERVE_BOUNDARY` | A **verifier** that receives only the candidate's grammar definition, recomputes it from raw data with its own frozen code hash, and owns the data partitions. The generator never sees validation, holdout or forward data |
| **Multiple testing** | Account for adaptive search | `harness` (DSR, PBO, BH-FDR, Holm), `alpha_ledger` (52 confirmatory looks a year), `discovery.evidence_burden` | **Global trial ledger** across all cycles (every generated, screened or discarded candidate counts). Deflation uses the cumulative count. **Online FDR (alpha-investing / LORD-type)** for the sequential stream of verifier tests. Confirmatory looks still spend `alpha_ledger` budget |
| **Promotion** | Evidence ladder | `registry` champion/challenger, `autonomy/promotion.py`, `core/evidence_levels.py`, `intelligence/graduation.py` | Promotion reads only verifier records. Order: information (IC or spread) → economics (net of `core.costs`, turnover, capacity, delisting stress, drawdown, vs Nifty 50/500 ETF proxies and EW) → forward shadow (`research/prospective/shadow.py`) → paper (Evolution Engine) → human-only live |
| **Execution / risk** | Unchanged and separate | `paper_autopilot`, `trade_executor`, `position_sizer`, `portfolio_risk`, the live interlock | Execution design (entry and exit) is studied only for signals that already passed information and economics |
| **Decay and replacement** | Edges die | `drift.py`, `drift_attribution.py`, `edge_timeline.py`, `live_edge.py`, regime engine | Rolling forward IC per validated signal with a sequential change detector. Below its bound the signal goes to PROBATION, then RETIRED, and a replacement search starts in the same mechanism family |

**Indian-equity constraints built into the grammar and verifier:**
- costs: STT, stamp, exchange, GST, DP and liquidity-dependent slippage;
- T+1 settlement;
- no overnight cash shorts (long-only or benchmark-relative; shorts only through F&O names, paper-only);
- circuit limits (no fill at an upper circuit);
- surveillance lists and the F&O ban list;
- a turnover floor;
- capacity from the current ₹10k slot upward.

**Hardware.** GP screens on a fixed sub-sample of dates and names first; full verification only for survivors.
It runs nightly under `resource_governor` (AC power, the approved swap rules, one heavy job). Private NSE data
never leaves the host: the repo is public and uploads need owner approval. Cloud compute is used for synthetic
and CI work only.

**Revised P5 (replaces the LLM adapter):** the mechanism catalogue plus mechanism-guided GP. Acceptance:
- with no human-named setup and no external AI, a nightly run generates candidates from catalogue families and
  free composition;
- the verifier rejects or registers them;
- memory records both;
- the next night's priorities change in response;
- this resumes correctly after a restart.

The **independence demonstration** in the owner's 12 Dec list stays the final acceptance test for P1–P6.

## Addendum 2 (13 Dec 2026): independent verification of PR #336, and reconciliation

**PR #336** (`docs/research/native_quantitative_intelligence_blueprint_2026-12-13.md`, draft, documentation only)
is adopted as the **governing engineering acceptance contract**, as the owner directed. Its phases P0–P6
replace this audit's P1–P6 numbering; the mapping is below. Every claim was re-checked against the source
(02778a2e) and, where it matters, against production stores on the host (read-only).

### Verification

| Blueprint claim | Verdict | Evidence |
| --- | --- | --- |
| `providers.backtest_evaluator(spec, split)` uses neither argument | **CONFIRMED** | It calls `momentum_breakout.runner.run_evidence(provider)` for every candidate |
| `providers.signals_for(paper_strategy, date)` ignores the strategy's rules and the date | **CONFIRMED** | It returns every `auto_scan.get_results()` row with entry/stop/target and only copies `max_holding_days`. **Reachability:** only from `AutoResearchBrain._run_paper_day` (`run_once` / daemon). Production activation passes `start_worker=False` and `run_cycle=False` (`research/autonomy/jobs.py:104–112`), and `auto_scan` is not started by the canonical stack. So no canonical PAPER trade came from this path |
| `discovery.generate()` uses `blocks[:k]` | **CONFIRMED** | It always takes the first k blocks of a family's fixed list |
| `research_loop` mutates a parent or asks for evidence | **CONFIRMED**, and it is the root cause of 448 cycles with 0 hypotheses | Under 10 forward trades the gap is `insufficient_sample` and `_changes_for` returns `{}`, so the result is EVIDENCE_ACQUISITION. Otherwise only holding, turnover, positions or regime change. There is no path from data to a new mechanism |
| `learning/features.py` maps missing values to neutral ranks | **CONFIRMED, plus a worse case** | `cs_rank` puts missing values at 0 (the centre), with no missingness indicator. `matrix()` fills `raw`-transform features with `0.0`, which is a real value, not "no information" |

### Additional defects found during verification

1. **The live paper runtime collapses strategies to their family.** `research/intelligence/strategy_runtime.py`
   is the path the canonical PAPER_CYCLE reaches through `run_intelligence_cycle_day`. Its adapters ignore a
   spec's entry rules and features:
   - single-name adapters read only `max_holding_days`;
   - cross-sectional adapters read only `thresholds.lookback`, with a fixed `top_n = 5` (a forced top-N);
   - `volatility_contraction` is an alias of the 20-bar breakout adapter.

   Two materially different specs in one family trade identically. This is the deeper form of the
   research-to-paper mismatch, and it is on the live paper path.
2. **Paper evidence comes from the scanner ensemble, not from researched strategies.** The production
   `intel_book.json` holds 1 closed trade, under `QT_RECO_ENSEMBLE`, and 0 open. Paper outcomes used by
   learning and evolution therefore measure the canonical scanner, not the hypotheses research produces. P0 and
   P5 must carry one typed strategy definition end to end.
3. **LLM code exists but is not on the canonical desk path.**
   - Where it lives: `llm/` (DeepSeek client, `signal_validator`, `devil_advocate`, `dual_engine`), `ai/`
     (JARVIS), `reports/daily_pulse.py` and `trade_coach.py` (DeepSeek), `news/semantic_index.py` (OpenAI
     embeddings), and `main.py`'s legacy `backtest --use-llm`.
   - What was checked: `terminal_product_api*`, `product/`, `operations/` and `research/autonomy` do not
     import it.
   - What remains: P6 must prove this with a dependency and call-path audit, plus a network-unavailable test.

### Reconciled phases (one roadmap; the blueprint governs)

| Blueprint phase | Absorbs from this audit | First deliverable |
| --- | --- | --- |
| **P0** correctness before intelligence | §6 (the evaluator refuses) | Typed strategy definition with a hash, carried discovery → verifier → shadow → paper. Fail-closed `backtest_evaluator`, `signals_for` and family-collapsed runtime adapters (refuse a spec whose rules an adapter does not implement). Missingness made explicit. Golden fixtures: A ≠ B, a no-trade rule gives 0, unsupported refuses, a wrong split/date/hash refuses |
| **P1** memory and data truth | old P1 | Idempotent ingest of all past studies and tonight's results into `registry` + `scientific_memory`, with status mapping and negative-evidence scope. Feature clocks and missingness |
| **P2** knowledge universe | Addendum 1 knowledge layer | The two owner frameworks and the mechanism catalogue as versioned data, each marked AVAILABLE / PARTIAL / UNAVAILABLE / PERMISSION REQUIRED / NEEDS VALIDATION. Nothing becomes a checklist or a BUY |
| **P3** native discovery | old P2 + P3, Addendum 1 intelligence | Single-field screens, then bounded typed GP, a global trial ledger, a preregistered adaptive error-control procedure calibrated on autocorrelated nulls, and the `DISCOVERY_SEARCH` job |
| **P4** verification and decisions | old P4, Addendum 1 verifier | Partition-owning verifier; calibrated conservative ranking; an empty result is valid |
| **P5** portfolio and feedback | old P6 | Existing caps unchanged; the decision ledger including rejections; attribution; decay → replacement across families |
| **P6** operations and simplicity | old P3 scheduling, Addendum 1 hardware | Supervisor and resource governor; LLM-path isolation proven; one research progress view; no new services |

## Addendum 3 (13 Dec 2026): owner's P0/P1 acceptance additions

**One strategy, the same semantics everywhere.** Native discovery produces a canonical strategy definition: identity,
version, mathematical rules and data requirements. The historical backtest, independent verifier, forward
prediction, paper execution, scientific memory and learning all operate on that exact definition and version.
Every module records which strategy, which version and which information it acted on.

**Information state is a first-class value, never imputed as neutral.** Each feature value carries one of:

| State | Meaning | Treatment |
| --- | --- | --- |
| OBSERVED | Measured, as of the decision time (for example, earnings growth = 0%) | Used |
| UNKNOWN | Not available from any permitted source | Not a number. **Required** feature: the decision refuses. **Optional** feature: no fixed penalty. Its effect on confidence is estimated from historical evidence and model calibration (missingness is an explicit input and conditional performance is measured) |
| STALE | Available but older than the feature's freshness limit | As UNKNOWN, with the age recorded |
| UNRELIABLE | Sources contradict, or the value fails validation | As UNKNOWN, with the conflict recorded |
| NOT_YET_AVAILABLE | Not published by the decision time (for example, results not yet out) | As UNKNOWN. Never back-filled later (look-ahead) |

Acceptance (P0/P1):
- fixtures in which each state changes the decision path as above (owner 13 Dec: a required feature that is unavailable blocks; an optional one carries no fixed confidence rule);
- `cs_rank` / `matrix()` no longer place UNKNOWN at the centre or at 0.0;
- missingness rates are reported per feature and per cohort.

**Prior research handling (P1 ingest):**
- Preserve experiments run by independent study scripts with their actual limitations: XS8, H-EAR-01, H-INS-01/02,
  E2, B1, walk-forward, autopsy, learning test.
- Quarantine, with provenance, any evidence produced by the defective fixed-backtest path.
- Attribute scanner-generated paper trades to the scanner (`QT_RECO_ENSEMBLE`), not to any researched strategy.
- Feed strategy-specific learning only from correctly attributed outcomes.
- Nothing is deleted.
