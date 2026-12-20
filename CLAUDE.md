# QuantTerm — Developer Reference

NSE India trading terminal: whole-market scanning, evidence-calibrated
signals, risk-managed execution via Zerodha, proactive Telegram delivery.
Canonical product UI: Vite/React desk
(`bash scripts/run_quantterm_complete.sh` → http://127.0.0.1:5173).
Streamlit is not started and is not a fallback. Historical research
branches such as `overhaul/evidence-lab` are not the current product path.

## Architecture (data → signal → risk → execution → feedback)

```
app.py                    # unused stub — prints the desk start command
frontend/                 # Vite/React desk (the product UI)
terminal_product_api.py   # FastAPI :8765 (the host supervisor's market_api child runs
                          #   terminal_product_api_parallel:app, i.e. api/app.py)

├── data/                 # Market data layer
│   ├── bhavcopy_store.py # PRIMARY history: NSE official bhavcopy, ~500
│   │                     #   sessions, pickle-cached (logs/bhav/), incremental
│   ├── nse_live.py       # Intraday: NSE index-API snapshot (~750 stocks/call),
│   │                     #   overlays today's bar on the store in market hours
│   ├── live_quotes.py    # Unified quotes: Kite → NSE → Google (in that order)
│   ├── google_finance.py # Scrape fallback only (fragile — never primary)
│   ├── kite_client.py    # KiteConnect wrapper (orders, quotes, ticker)
│   ├── institutional_flows.py # 🏦 FII/DII net + bulk deals (NSE free API,
│   │                     #   3h cache) → Brain evidence stream + 🏦 card tag.
│   │                     #   Context-only (gate nahi) jab tak edge measure na ho
│   ├── instruments.py    # symbol → instrument_token map
│   ├── nse_universe.py   # ~2000 clean EQ symbols; _is_valid_symbol junk filter.
│   │                     #   point_in_time_universe(as_of): survivorship-aware
│   │                     #   membership (incl. then-delisted) from a history file;
│   │                     #   flags survivorship_complete=False when none on disk
│   ├── corporate_actions.py # 🔧 CA back-adjustment: adjust_frame() removes phantom
│   │                     #   split/bonus gaps (pre-ex prices ÷ factor, vol ×).
│   │                     #   load_events() reads logs/ca_events.json → {} if absent
│   │                     #   (no-file ⇒ unchanged, never fabricated). Applied
│   │                     #   ON READ in bhavcopy_store.get_ohlcv (store stays raw)
│   └── index_store.py    # NSE index OHLC (Nifty 50 / India VIX / sectors) —
│                         #   regime series + gauntlet benchmark
│
├── scan/                 # Signal layer
│   ├── auto_scan.py      # LEGACY, not started by the canonical stack — only
│   │                     #   reachable from legacy_app.py / archived ui/
│   │                     #   Streamlit pages. The real scan entry point is
│   │                     #   market_scan_service.py (see below).
│   ├── market_scan_service.py # run_whole_market_scan(): the ONE scan entry
│   │                     #   point in production, called by both
│   │                     #   operations/market_ops.py's MARKET_SCAN op and
│   │                     #   research/autonomy/jobs.py's autonomy job —
│   │                     #   builds a UnifiedScanner and feeds its report to
│   │                     #   recommendations_workspace / Market Radar
│   ├── unified_scanner.py# 16 signals: breakouts, patterns (VCP/cup/triangle/
│   │                     #   double-bottom/HTF), pre-breakout (accumulation,
│   │                     #   delivery spike, NR7, pocket pivot), momentum.
│   │                     #   Scores calibrated by backtest (_load_calibration);
│   │                     #   evidence gate: BUY needs combo edge >= +0.05R
│   │                     #   (_evidence_verdict, frozen in the calibration snapshot).
│   │                     #   Close Location Value (Wyckoff): weak close (<0.5,
│   │                     #   din ki low ke paas) demotes grade A→B / rejects
│   │                     #   marginal breaks — ATR+volume alone miss bull-traps
│   │                     #   where sellers take the day back by the close.
│   │                     #   Stock-quality gates (demote-only, evidence over
│   │                     #   vibes): RSI ceiling (72 soft demote, 82 hard
│   │                     #   reject — blow-off-top, no room to run) + distance
│   │                     #   from 52-week high (>30% below = laggard zone,
│   │                     #   gentle linear conviction cut, floors at 30% —
│   │                     #   deliberately soft so a strong setup (~70+ raw
│   │                     #   conviction) still clears the BUY gate even
│   │                     #   deep in laggard territory; thins mediocre
│   │                     #   laggards, never blanket-vetoes the category)
│   ├── bulk_fetcher.py   # prefetch(): bhav store first, yfinance last resort
│   ├── signal_backtest.py# Walk-forward per-signal AND per-combination
│   │                     #   expectancy + date-clustered 95% lower bound →
│   │                     #   JSON report (schema 2) → calibration + evidence gate
│   ├── live_edge.py      # LIVE feedback loop: mines signal_log's real tracked
│   │                     #   outcomes → per-signal / per-regime / per-combo
│   │                     #   expectancy (R). Blended CONSERVATIVELY into scorer
│   │                     #   calibration (≥30 = demote proven losers, never
│   │                     #   inflate); regime_calibration() demotes a signal in
│   │                     #   the CURRENT tape where it leaks. Raises expectancy.
│   ├── ev_engine.py      # 💰 NORTH STAR: Expected Value per setup from live
│   │                     #   outcomes — EV% = [P(win)×avgWin − P(loss)×avgLoss]
│   │                     #   × setup risk. ≥30 outcomes gate; ranking uses the
│   │                     #   CONSERVATIVE EV (Wilson lower-bound p_win → big
│   │                     #   samples trusted, small shrunk) + HIGH/MED/LOW
│   │                     #   confidence tier; conviction fallback for thin data
│   ├── conviction.py     # Top-40 enrichment: news buzz + earnings + verdicts
│   ├── breadth.py        # 📊 Market breadth from the FULL bulk cache (zero
│   │                     #   fetch): adv/decl, % above 50/200-DMA → HEALTHY/
│   │                     #   MIXED/NARROW. NARROW = Brain ka lean-in veto
│   ├── sector_heat.py    # Sector map (parsed from nse_universe groups),
│   │                     #   pack-boost + sector_performance()
│   └── breakout_sniper.py# Kite WebSocket ticks → instant pivot-break alerts.
│                         #   SEPARATE path from unified_scanner, so it must
│                         #   re-apply the scanner's quality demotes itself:
│                         #   build_watch_map skips chase-risk (extended) +
│                         #   blow-off-RSI names so the sniper never fires a
│                         #   green "BREAKOUT CONFIRMED" (or auto-trades) a
│                         #   stock the scanner would've demoted to WATCH
│   └── short_scanner.py  # 🔻 BEARISH detection — the SAME edge pointed DOWN
│                         #   (weak tape mein paisa short side pe). Mirror of
│                         #   unified_scanner: grade_breakdown (support break),
│                         #   death-cross, distribution, downside-momentum,
│                         #   lower-highs → verdict SHORT/AVOID. Every long gate
│                         #   mirrored (RSI FLOOR not ceiling, STRONG-close =
│                         #   bear-trap, rising-rocket not falling-knife). PAPER-
│                         #   FIRST: detection only, no live orders — India mein
│                         #   equity overnight short nahi (cash=intraday, F&O=
│                         #   positional); execution vehicle baad ka opt-in
│
├── risk/                 # Risk layer (the gatekeepers)
│   ├── position_sizer.py # 1% rule + 10% concentration cap → exact qty
│   ├── position_manager.py# After-entry brain: R-progress, book-half/trail
│   │                     #   advice, paper auto-close on stop/target
│   ├── portfolio_risk.py # Account-level: total open risk %, sector packs,
│   │                     #   OK/CAUTION/DANGER verdict; check_new_trade()
│   ├── correlation.py    # 🧩 Positions vs asli BETS: 60-day return correlation
│   │                     #   → union-find clusters (ρ≥0.70 = same macro bet).
│   │                     #   Catches cross-sector co-movement the sector cap
│   │                     #   misses. READ-ONLY lens → Brain warn directive
│   └── watchlist_watcher.py# Buy-zone entered / setup broken / ran-away alerts
│
├── execution/
│   ├── trade_executor.py # place_trade(): validation rails → Kite entry order
│   │                     #   → GTT OCO (stop+target AT the exchange) → journal
│   │                     #   (logs/trades.db). paper=True forces paper mode.
│   └── zerodha_broker.py # (legacy engine path)
│
├── alerts/
│   ├── telegram_alerts.py# AlertEngine.send(msg, reply_markup)
│   └── telegram_actions.py# Two-way: inline buttons (paper-trade/watchlist),
│                         #   long-poll listener; taps can NEVER place live
│
├── reports/
│   ├── street_pulse.py   # Daily Pulse data (movers, buzzing, breakouts)
│   ├── verdict_dashboard.py# Equity curve from tracked signal outcomes
│   └── trade_coach.py    # Weekly behavioral review (overtrading, revenge,
│                         #   risk inconsistency) — rule-based + DeepSeek polish
│
├── ui/                   # Archived Streamlit pages — not started by the
│   │                     #   product launcher. Do not treat as the desk.
│   ├── scanner.py        # Legacy scanner page (not the React Market Scanner)
│   ├── command_center.py # Legacy Today page
│   └── street_pulse_page.py# Legacy Daily Pulse page
│
├── ai/jarvis_orchestrator.py # JARVIS: DeepSeek chat with FULL live context
│                         #   (setups, sectors, backtest, positions, portfolio)
├── core/
│   ├── brain.py          # 🧠 THE CONDUCTOR: composes regime × live-edge ×
│   │                     #   setups × portfolio-risk × autopilot × health into
│   │                     #   ONE read → posture (AGGRESSIVE/NORMAL/DEFENSIVE/
│   │                     #   STAND_ASIDE) + prioritised directives. READ-ONLY
│   │                     #   (survival-first, evidence-gated); surfaced as the
│   │                     #   Brain hero atop Daily Pulse. assess()/decide_posture()
│   ├── macro_pulse.py    # 🌍 News radar the technical stack was blind to:
│   │                     #   reads the news stream (news.fetcher) for market-
│   │                     #   MOVING themes (tariffs, crude, rates, geopolitics)
│   │                     #   with direction. Corroboration-gated keyword radar
│   │                     #   (≥2 fresh articles = a driver, not noise), NOT a
│   │                     #   predictive signal. Feeds Brain posture as DEMOTE-
│   │                     #   ONLY caution: RISK_OFF tape holds back AGGRESSIVE→
│   │                     #   NORMAL (like breadth NARROW), never forces a trade
│   ├── portfolio_intel.py# 💼 Portfolio Intelligence: capital as a PORTFOLIO —
│   │                     #   per-holding EV, weakest holding, opportunity-cost
│   │                     #   rotation advice (EV-gap ≥2.5pp after costs).
│   │                     #   ADVICE-ONLY (never rotates); feeds Brain directives
│   ├── decision_journal.py# 🗳️ EVERY decision logged (TAKEN + REJECTED) with
│   │                     #   its prediction (EV/p_win/conf) → outcomes 5d later.
│   │                     #   decision_report(): kaunse gates EARN vs COST;
│   │                     #   calibration_report(): "70% bola toh 70% nikla?"
│   ├── sim_lab.py        # 🧪 Monte Carlo bootstrap of OWN closed-trade Rs —
│   │                     #   compare risk settings over 500 futures BEFORE the
│   │                     #   live slider moves; scaling_advice(): capital is
│   │                     #   EARNED (PF/DD/n thresholds). Advice-only, seeded
│   ├── signal_outcome_tracker.py # every BUY logged → outcome after 5 days
│   ├── market_clock.py   # ⏰ IST-explicit clock — SAB NSE gates (market hours,
│   │                     #   entry windows, daily-limit dates) yahin se. UTC
│   │                     #   server pe bhi gates kabhi shift nahi hote
│   ├── error_guard.py    # page error boundaries + logs/errors.log + config check
│   │                     #   (+ IST-clock check + build version)
│   ├── data_integrity.py # 🧪 phantom_gaps() detects un-adjusted CA gaps;
│   │                     #   verify_ca_adjustment() = the acceptance test (PASS
│   │                     #   only when a CA table is loaded AND gap-rate ≈ 0)
│   └── evidence_levels.py# 🎚️ E0–E6 maturity; promote() rises ONE step only through
│                         #   an OBJECTIVE gate (E3 needs DSR/RealityCheck/FDR +
│                         #   beats-benchmark + correlation-adjusted CI), never belief
│
├── research/             # 🔬 Anti-overfitting harness (pure stats over R-streams)
│   ├── strategy_studio/semantics.py # P0: the ONE meaning of a spec's rules (backtest =
│   │                     #   verifier = paper). Reason-coded refusals; SEMANTICS_VERSION
│   ├── auto_research/canonical_evaluator.py # per-spec evidence on REGISTERED splits
│   │                     #   (development ≤2024-10-31, validation 2024-11..2025-10);
│   │                     #   untouched_test (≥2025-11-01 holdout) always refused
│   ├── auto_research/evidence_verifier.py # independent recomputation; unverified ⇒
│   │                     #   not evidence (providers.backtest_evaluator enforces)
│   ├── knowledge_ledger/ # results ledger → registry + scientific memory (write-once);
│   │                     #   gate.py = settled-hypothesis gate (dataset lineage, consumed
│   │                     #   periods, fresh data, material variants, holdout) enforced in
│   │                     #   registry.register_hypothesis + hypotheses.propose_hypothesis
│   ├── learning/features.py # five information states: only OBSERVED is a number;
│   │                     #   required ⇒ refuse, optional ⇒ NaN + <f>__known (no neutral fill)
│   └── harness.py        # DSR · PSR · White's Reality Check · Benjamini-Hochberg
│                         #   FDR · purged/embargoed CV · power analysis · effective
│                         #   sample size + block-bootstrap CI (trades aren't i.i.d.)
│                         #   · alpha_beta / factor_attribution (alpha vs beta) ·
│                         #   evaluate() → PROMOTE/REJECT/UNDERPOWERED/INCONCLUSIVE
│
├── gauntlet/             # 🏛️ The Historical Gauntlet — one command, one verdict.
│   │                     #   `python -m gauntlet`: validate→freeze→ledger→battery→
│   │                     #   verdict. NO features; only what the stats require.
│   ├── validator.py      # E4 abort-on-fail dataset gate (CA/survivorship/index/
│   │                     #   VIX/dup/future/order/mismatch) — aborts without data
│   ├── ledger.py         # E1 immutable TradeRecord + per-trade benchmark/factor
│   │                     #   window-returns (nothing recomputed downstream)
│   ├── runner.py         # E2 per-strategy battery + FDR → PASS/FAIL/INCONCLUSIVE
│   ├── report.py         # E3 committee report (all stats + assumptions + limits)
│   ├── registry.py       # E5 experiment id + git/dataset/config hash + seed
│   └── freeze.py         # E6 lock result-determining config; verify_unchanged()
│
└── tests/                # pytest; test_money_paths.py = 180+ money-critical tests.
                          #   test_gauntlet.py = the gauntlet pipeline (synthetic,
                          #   network-free); docs/RESEARCH_LOG.md = the lab notebook
```

## Key Invariants (violate these and lose money)

1. **No fake data, ever** — a symbol with no real data is skipped, never
   simulated. Demo-data fallbacks were removed deliberately.
2. **Stale must look stale** — cards carry live/EOD tags; freshness banner
   on the scanner; never show yesterday's close as today's price.
3. **Every trade ships with an exchange-side exit** — GTT OCO placed with
   the entry; loud warning if GTT fails.
4. **Telegram taps are paper-only** — live orders require the app's ticket.
5. **1% risk per trade, 10% per name, 5% total open risk** — sizer + ticket +
   portfolio meter enforce; DANGER warns but the user keeps the final click.
6. **Evidence over vibes** — signal weights come from the walk-forward
   backtest; <30 trades = no claim. On the live scanner a BUY needs a
   PROVEN measured edge: mean >= +0.05R/trade net of costs
   (`QT_MIN_BUY_EDGE_R`) AND a one-sided 95% lower bound (date-clustered
   standard error) above zero, judged on the exact signal combination's own
   record when it has >= 30 trades, else the average of its signals. Else
   WATCH with the reason on the card; the 52W/HTF shortcut needs the same
   proof. Historical replay and the backtest run with `evidence_gate=False`,
   because gating them by today's backtest would be hindsight. Withheld
   setups are forward-tracked as `EDGE_GATED_SHADOW` rows, never on the
   Report Card.
8. **One rulebook for "did it work"** — `core/evaluation_spec.py`:
   10-session horizon, breakeven trail at +2%, gap-aware fills/exits,
   `simulate_trade()`. The backtest, the forward outcome tracker, the
   decision journal and the paper book all use it; never give one source
   its own horizon or exit rules again. Paper never fills at an entry the
   market has not traded.
7. **Every BUY is outcome-tracked** — Report Card equity curve decides
   whether the system deserves real money.

## Background daemons (started by the complete stack, not by `app.py`)

`product/host_supervisor.py::HostSupervisor` (run by
`scripts/run_quantterm_complete.sh`) owns five child processes: `frontend`,
`market_api` (`terminal_product_api.py`), `report_api`, `market_ops`
(`operations/market_ops.py`), and `autonomy` (`main.py autonomy`, which runs
`research/autonomy/supervisor.py::Supervisor` — "the single durable
scheduler and mutation owner for QuantTerm PAPER_AUTO"). These are the real
schedulers in the canonical product path:

- `research/autonomy/supervisor.py` + `jobs.py`: durable, SQLite-ledgered
  job scheduler (`research/autonomy/job_store.py`) — PAPER_CYCLE / outcome
  resolution / research jobs, idempotent and restart-safe.
- `operations/market_ops.py`: isolated-lane worker for scans (via
  `scan/market_scan_service.py::run_whole_market_scan`, which still builds
  and runs the real `scan/unified_scanner.py::UnifiedScanner`) and
  market-data acquisition, independent of PAPER autonomy so a news refresh
  can't delay a scan. The autonomy job pipeline runs the same
  `run_whole_market_scan` entry point for its own `MARKET_SCAN` job
  (`research/autonomy/jobs.py`) — one scan engine, two schedulers that can
  both trigger it.
- `telegram_actions._listener`: button-tap long-poll.

`scan/auto_scan.py::_worker` (the old scan → sector heat → conviction →
edge → Telegram-push loop this section used to describe) is **not started
by the canonical stack** — `terminal_product_api.py` never imports it.
It is only reachable from `legacy_app.py` and the archived `ui/` Streamlit
pages (see the architecture diagram above: not started, not a fallback).
Equity paper trading itself still has two independent engines sharing one
account: the legacy `execution/autopilot.py` → `execution/trade_executor.py`
(`logs/trades.db`) path or `product/paper_autopilot.py` →
`research/auto_research/paper_book.py::PaperBook`
(`logs/intelligence/intel_book.json`), the modern engine and the one
`research/autonomy/jobs.py`'s PAPER_CYCLE actually drives. They cross-check
each other for duplicate symbols and open risk (`product/paper_status.py`'s
`modern_engine_open_positions()`), but do not share one position store —
don't assume "the equity learning loop" means a single pipeline.

## Data source policy

Quotes: **Kite (primary when logged in) → NSE snapshot → Google Finance**.
History: **NSE bhavcopy** (official EOD + intraday overlay). yfinance is a
last-resort fallback and for intraday Terminal charts only.
Permitted-source EOD continuity (owner directive 20 Dec 2026; host setting
`QT_EOD_VENDOR_FAILOVER=1`): while `nse_web` stays refused, `data/eod_failover.py`
supplies each session from **Upstox** (Kite = in-memory cross-check only, terms 4(b)).
Dual stage: evening `VENDOR_PROVISIONAL` (last-trade close) = research and
PRELIMINARY rankings only; after 09:20 IST next session `VENDOR_FINAL` (official
close via `prev_close_price`, or daily candles for gap repair). New paper entries and
outcome settlement/learning require OFFICIAL or VENDOR_FINAL; exits are never gated.
Vendor files live in `logs/bhav_vendor` (never `logs/bhav`), keep `PROVISIONAL_CLOSE`
+ `FINALIZED_AT` for point-in-time replays (`eod_failover.close_as_of`). Zero-volume
carried-forward bars are not sessions. No external LLM calls anywhere (core/llm_policy.py). Yahoo/Google
must never be a primary dependency again.

**Enforced (E3, 7 Dec 2026):** `data/egress_guard.py` makes `data/source_permissions.py`
binding for every launcher process. A registered source that is not PERMITTED (NSE web,
NSE indices, BSE, Yahoo, Google, Screener, news sites) fails closed as a transport error;
the owner re-enables one only with `QT_SOURCE_ALLOW=<source_id>` after the D2 decision.
See `docs/e3/E3_TAKEOVER_REPORT.md`. Since 12 Dec the guard is also installed by `api/app.py`
and `terminal_api.py` (the shell-launched APIs) and follows the process tree: `install()` puts
`data/_egress_site` (a chaining sitecustomize) on `PYTHONPATH`, so child interpreters are guarded
too. Hosts outside the registry are still not refused (news sites); that is an open owner decision.
Since 13 Dec a refused source's registrable domain is refused too (`domain_suffixes`: bare
`nseindia.com`, any unlisted `*.nseindia.com`/`*.bseindia.com`/`*.screener.in`/... host), never for an
allowed source. The FinTel sub-app (`fintel/`, own containers) enforces a pinned copy of the registry
allowlist-only (`fintel/backend/app/core/source_gate.py`; unknown hosts refused on every hop). D2 scope
and the source decision table: `docs/research/source_permission_reconciliation_2026-12-13.md`.
No LLM in the native path (P6): `tests/test_no_llm_native_path.py` proves the canonical stack imports
no LLM client; DeepSeek stays an optional owner-facing feature (JARVIS, coach polish).

**Product Acceptance lanes:** the `Product Acceptance` workflow runs on labelled synthetic
history (`scripts/acceptance_fixture_history.py`, provenance FIXTURE, usable only on a CI runner
with `QT_ACCEPTANCE_FIXTURE=1`; the desk shows a FIXTURE DATA pill). It proves mechanics, not data
or edge. `Product Acceptance (real data)` stays BLOCKED_NO_PERMITTED_EOD_SOURCE until the owner
permits automated acquisition in CI (`QT_REALDATA_SOURCE_DECISION=APPROVED_FOR_AUTOMATED_CI_ACQUISITION`,
`QT_REALDATA_SOURCE_ALLOW`, plus `QT_NSE_AUTOMATED_COLLECTION=OWNER_APPROVED` if it names an NSE web
source). D2 (held-archive research on the host) does not unblock it. The `FinTel Source Gate (browser)`
workflow runs the FinTel gate tests with real Chromium and fails on any skip.

## Daily Ops

1. Morning: `python main.py login` (Telegram reminds at 8:30 if forgotten)
2. `bash scripts/run_quantterm_complete.sh` then open http://127.0.0.1:5173 — one command owns the stack
3. 24/7 hosting: see `docs/ALWAYS_ON.md`

## Testing / CI

- `python -m pytest tests/` — money-critical suite is network-free
- GitHub Actions runs suite + compileall on every push (credentials blanked)
- New money-path code MUST land with tests in `tests/test_money_paths.py`

## Config (.env highlights)

```
KITE_API_KEY / KITE_API_SECRET / KITE_ACCESS_TOKEN   # token daily
DEEPSEEK_API_KEY                                     # JARVIS + coach polish
TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID                # alerts + buttons
TRADING_CAPITAL=100000  RISK_PER_TRADE_PCT=0.01      # position sizing
MAX_POSITION_SIZE_PCT=0.10  MAX_OPEN_POSITIONS=5
```
