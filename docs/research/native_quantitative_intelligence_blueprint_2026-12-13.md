# QuantTerm native quantitative intelligence — implementation blueprint

Date: 2026-12-13. Status: proposed engineering acceptance contract, documentation only. Based on the owner's native-intelligence directive, two AI trading frameworks supplied by the owner, and the autonomous discovery audit. Source inspection pinned to integration commit 02778a2e1b57cd11b4a35399e0d45bb60d05b410. Runtime claims in the companion audit are reported host observations, not independently re-measured here.

## Non-negotiable objective and boundaries

QuantTerm itself must observe, discover, reason quantitatively, remember, validate, make portfolio decisions and adapt without an LLM, AI API, embedded language model, recurring developer session or owner-supplied named setup. Developer tools may be used outside the product. Native statistical/ML models are permitted; no generated arbitrary executable code. Use existing modules; do not build a second trading system. India cash equities first; F&O is a separately validated paper-only extension, not a substitute for equity research.

Do not start implementation until the current five jobs finish and their consolidated decision report is delivered. Preserve frozen protocols, XS8 exclusive holdout, data permissions, store-repair approval, existing safety gates, resource guards and live lock. No paid data, private data transfer or live authorization implied. This branch changes documentation only. No profitability claim.

## P0: correctness before intelligence

Directly confirmed on the pinned source:
- research/auto_research/providers.py:76–107: backtest_evaluator(spec, split) calls momentum_breakout.runner.run_evidence(provider), using neither spec nor split. Fail closed until a true spec evaluator is available.
- Same file:186–210: signals_for(paper_strategy, date) reads auto_scan.get_results() and uses the candidate's holding period but neither its actual entry rules nor the requested date to filter results. This is a second research-to-paper semantic defect. Assess reachability and previous evidence impact; do not assume any wrong trade actually occurred. Refuse new candidate deployment on this path until fixed. Verify exact session, source freshness and strategy identity.
- research/strategy_studio/discovery.py:136–175: generate() uses blocks[:k]; candidate diversity is not meaningful expression search.
- research/autonomy/research_loop.py:240–370: selects a parent and mutates it after a diagnostic gap; missing samples return acquisition rather than independent discovery.
- research/learning/features.py:1–95 already has source permission and availability classes. Extend it rather than introducing a parallel feature registry. Missing values mapped to neutral ranks must not silently count as observed data.

Acceptance: a single versioned, typed strategy definition (identity/hash, features, availability, universe, horizon, direction, selection, sizing, exit and execution policy) is carried from discovery to verifier, shadow and paper. Separate implementations may recompute it independently, but share semantics and golden fixtures. Two materially different strategies on the same synthetic panel produce different expected signals/trades; a nontrading rule produces zero; an unsupported rule refuses. A deliberately wrong split/date/hash, stale scan, unavailable feature, and unsupported order must refuse. Reconcile prior evidence produced by defective paths; quarantine invalid results with provenance, never silently delete. Verify call paths before claiming deployment impact. Existing OMS/protection/risk interlocks remain mandatory.

## P1: scientific memory and data truth

Reuse research/registry.py, scientific_memory.py, evidence_graph, research/autonomy and existing immutable snapshots. Ingest earlier studies and current jobs once available. Store original frozen spec, data manifest/hash, period, benchmark, candidate search count, costs, estimates/intervals, effective samples, limitations, verdict, scope of negative evidence and references. Separate PREDICTION, EXPLORATORY, BLOCKED, INCONCLUSIVE, REJECTED, NOMINATED and VERIFIED; map to existing statuses rather than inventing parallel lifecycle. A null result is not evidence every related strategy fails. Revisit only with materially new data/mechanism, preregistered scope and independent validation. Exact duplicates rejected; semantic similarity is an exploration-budget signal, not automatic proof of equivalence. Persist trial IDs before outcomes, atomic/idempotent restart and no lost trials.

Every feature has a source, license, units, security ID, publication and observation clocks, usable timestamp, adjustment semantics, coverage, missingness and validation status. No future revisions, current constituents, survivorship leakage or current fundamentals applied retroactively. Cross-sectional missingness and cohort coverage reported. Differentiate observed from imputed; optional missing feature reduces evidence; required missing/stale features refuse. Use point-in-time eligibility and delisting scenarios, corporate action reconciliation, actual trading calendars. Record each missing-data request, why it matters, cost/permission status and candidate impact; no acquisition without authorization where required.

## P2: knowledge universe, not mandatory checklist

Map the two trading frameworks into existing data/feature and mechanism catalogues as structured, versioned data. Audit existing coverage before adding anything; mark AVAILABLE / PARTIAL / UNAVAILABLE / PERMISSION REQUIRED / NEEDS VALIDATION. No invented facts or automatic BUY based on a checklist.

| Domain | Candidate information and considerations |
|---|---|
| Market | Index trends/returns, breadth, dispersion, new highs/lows, volatility, liquidity, correlations, risk regimes, market valuation |
| Global/macro | Overseas index returns, INR, rates/yields, oil/metals, inflation, RBI/Fed and economic event calendar, timestamped flows |
| Industry | Sector-relative strength, breadth/rotation, cyclicality, demand/input-cost exposures, peer comparison |
| Company | PIT earnings/revenue growth and surprises, profitability/ROCE/ROE, leverage, cash conversion, working capital, valuation, dilution, free float, governance, credit ratings |
| Events/ownership | First dissemination time, earnings revisions/guidance where available, announcements, index changes, insider/promoter disclosures, holdings, bulk/block deals, corporate actions |
| Price/participation | Multi-horizon returns, residual strength, volume/turnover, gaps, range/volatility, delivery, trend and reversion; avoid duplicate correlated indicators |
| Microstructure | Timestamped spread, depth, order imbalance, impact, execution seasonality; no inference of trader identity from delivery or OI |
| Derivatives | Basis, OI changes, rollover, IV/skew/term structure, Greeks and expiry risk only when licensed and reliable; separate instrument evaluation |
| Tradability | Liquidity, price bands, surveillance/ban/settlement, order constraints, broker freshness, realistic fill/costs and market impact |
| Mandate/portfolio | Capital, cash needs, horizon, approved risk/drawdown and exposure budgets, correlation, factor/sector concentration, stress and overnight gaps |

Named methods (SEPA, PEAD, CAN SLIM, VCP, trend, reversal, relative value, seasonality, factor/event strategies) are optional mechanism descriptions, not hardcoded mandatory setups. Discover from mathematical primitives, not names. Without a language model the system cannot independently comprehend arbitrary new research prose; developer-curated mechanism data and machine-readable sources extend scope. It can discover unnamed relationships in permitted structured observations. No claim of general human-like reasoning.

PIT fundamentals, market-cap history and dated expectations are particularly important gaps to evaluate; earnings timestamp alone is not earnings surprise. Prioritize by actual data coverage, incremental information, acquisition cost and statistical power, not number of features.

## P3: native discovery and scientific reasoning

Extend strategy_studio typed grammar and learning/features registry. Support bounded operators (lag, change, rank, ratio, rolling mean/dispersion, residualization, interactions, event windows and conditional regimes), units/availability checks, safe division, complexity cap, canonical expression hash and deterministic seed. Start with cheap single-field screens and interpretable simple hypotheses. Then bounded symbolic/genetic search, comparing against simple alternatives and allowing genuine interactions (a weak standalone feature may add conditional value; do not automatically discard it). No unrestricted code or outcome access by generator.

Research planner chooses mechanism, target/horizon, plausible mechanism, sign or two-sided test, data needs, baseline and disconfirming evidence before outcome. Explore both catalogue-guided and free composition. Allocate a bounded exploration budget using information value, novelty, past evidence, coverage, compute and capacity. Avoid starvation of new mechanisms. Synthetic planted signal/noise/interaction/duplicate tests must distinguish them. No assumption every causal narrative is true.

Record all generated candidates and all outcome-informed search/selection events, including rejected/aborted candidates. Distinguish generated untested expressions from statistically evaluated trials; correction is tied to the actual selection process. Use existing harness and alpha ledger; select a preregistered cumulative/adaptive error-control procedure appropriate to dependence, repeated looks and overlapping horizons, not a fixed p-value or naive independent-test count. Test calibration under autocorrelated null simulations. No protected outcomes used in training, feature selection, search or explanations. Consumed historical data is discovery only; 2010–2013 requires integrity and prior-use review; Nov 2025–Nov 2026 is XS8-only.

## P4: independent verification and calibrated decisions

Verifier owns partitions and recomputes candidate signal from raw permitted inputs using independently tested frozen code. Generator sees only allowed development evidence; no fresh holdout or forward labels. Matured prospective evidence may be released as a versioned development snapshot only after frozen evaluation, explicitly consumed and never reused as fresh confirmation. Track every release, candidate, date, version and validation budget.

Separate predictive value, portfolio economics and execution attribution. Compare against cash, eligible equal-weight, appropriate investable broad/sector benchmarks and relevant simple factor baselines. Benchmark-relative alpha is distinct from absolute profitability. Require incremental information, confidence/power, stability across regimes and realistic after-cost economics; use overlap-aware inference, dependence, tail stress and delisting tests. No guaranteed positive result. Separate missing data, low power and evidence of no economically meaningful effect. Independently validate any learned conditional combinations. ML is a challenger, not mandatory and not a source of proof.

Decision layer consumes only appropriately validated signals and portfolio state. Rank by conservative expected net return/risk over the specified horizon and uncertainty, with opportunity cost and realistic availability; calibrated probability/distribution, not arbitrary confidence score. Monitor calibration (e.g., Brier/reliability and interval coverage where applicable), adverse scenarios and competing theses. No equal-weight vote among correlated indicators. No forced daily top-N; empty result is valid. A signal is not an order.

## P5: portfolio, trade lifecycle and feedback

Use existing risk/portfolio_risk, OMS/protection/TCA, paper pipeline, product/evolution and prospective shadow. Preserve existing authorized caps; do not silently substitute generic 1%/10%/5% figures or universal stops. Account for gap losses, correlation/factor exposure, liquidity/capacity, cash, turnover, portfolio drawdown, mandate/horizon, costs, regulatory restrictions and broker state. Apply only relevant checks, not every item in P2. Use paper-only execution under existing protections; reject stale/invalid data, unsupported orders and mismatched hashes. Never assume a GTT or stop guarantees a fill. Model partial fills, nonfills, gaps, circuit locks, realistic execution timing, cash and settlement. F&O separately validated with contract-specific risk and no accidental conversion from equity signal. Live stays locked.

For each decision (including rejection), retain as-of information, signal and strategy version, reason codes, evidence tier, forecast/horizon/uncertainty, alternatives, entry/exit policy, planned risk and actual fill/costs. Resolve outcomes only once they mature. Separate decision quality, market beta, signal, implementation and cost contributions. Record missed opportunities with frozen counterfactual rules, not hindsight-selected winners. Track portfolio returns, turnover, drawdown, exposure, realized vs expected calibration, cost/impact and benchmark attribution. A candidate can be tracked in shadow without qualifying for paper risk. Champion/challenger promotion only on frozen independent evidence under existing gates. Drift detection with predeclared uncertainty and false-alarm controls; probation, retirement or reduced exposure according to authorized policy. Search replacements across multiple mechanism families, not just the failing family.

## P6: autonomous operations and simplicity

Use existing supervisor/job_store/resource_governor and market schedules. One bounded heavy research job at a time, AC and swap guards, no market-hour contention, deadline, restartable checkpoints and idempotent commits. Checkpoint work per candidate/fold without changing existing frozen studies; new studies only. Cache feature panels and avoid repeated I/O, profile before optimizing. Private/licensed data stays in permitted location; synthetic/CI work only on authorized cloud. No external LLM network calls in native research/decision paths. Audit existing optional LLM modules/configuration and reachable imports/calls; isolate or disable runtime paths rather than blanket deleting unrelated code. Demonstrate independence with external AI credentials absent and AI endpoints unavailable. Approved market-data and notification connections are not forbidden.

Home stays simple, equity and F&O displayed separately; qualified candidates vs shadow/watch vs no-trade, thesis, evidence tier, uncertainty, risk, and exact blockers. Do not display unqualified hypotheses as BUYs or assign fabricated percentages. One research progress view: unique hypotheses, attempted/evaluated counts, scope-limited rejects, data blockers, candidates pending forward, active validated signals, net portfolio performance vs benchmark and last completed/restart status. Avoid new dashboards or services unless existing ones cannot serve this.

## Acceptance and sequencing

After the five jobs/report: P0 fail-closed correction and call-path audit, P1 memory ingestion, then P2/P3 minimal vertical slice using one approved structured data family and baseline. P4 independent verification and forward evidence; P5 deployment only for qualified evidence; P6 integrate and harden continuously. Existing roadmap P1–P6 should be reconciled with this contract, not duplicated. Each change small, reviewed, regression-tested and rollbackable; no runtime deployment from this documentation branch.

Required evidence:
1. Candidate A/B/no-trade and date/split/hash mismatch fixtures prove research and paper semantics; independent verifier detects intentionally corrupted signal.
2. Historical registry ingest twice gives identical counts; negative evidence scope retained; partial writes and restart cannot lose attempts or double-spend looks.
3. Planted main/interaction signals distinguishable from correlated null; duplicate/baseline clones detected; leakage canary and source-permission tests refuse.
4. Native generator proposes an original formal hypothesis with no manual setup or external AI; scheduler executes it, verifier rejects or nominates; memory writes both results; next-cycle priorities demonstrably change. No requirement that market data produce a winner.
5. Prospective predictions frozen before target interval; outcomes mature once; data release audit and independent validation hold.
6. Paper trade lifecycle fixtures preserve protection, risk, sizing, cost, cash and reconciliation; invalid/stale data cannot create risk; no route to live broker mutation.
7. Restart/power interruption and bounded-resource tests; no heavy concurrent jobs; production evidence on actual host with owner-approved schedule.
8. No external AI runtime dependency, confirmed by dependency/call-path audit and network-unavailable test.
9. Report actual net results, uncertainty, benchmark, risk, data and operational blockers. Research autonomy and profitable edge are separate milestones.

Engineering success is a working, honest autonomous loop. Economic success is a robust, independently verified, forward net edge at an appropriate risk/capacity. Neither a large codebase, successful synthetic test nor a historical winner proves the latter.
