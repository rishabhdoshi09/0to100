# QuantTerm — E3 takeover PRD / handoff (7 Dec 2026)

## Original problem
Autonomous master directive: take ownership of QuantTerm (repo rishabhdoshi09/0to100, base branch
`claude/takeover-20261129` @ 741c40c8): audit, repair, validate research/data, paper trading on ₹1 crore,
learning, performance, UI, autonomy; live broker execution HARD-LOCKED; no fabricated data/results.

## User choices
Kite API key/secret: user adds later (synthetic fixtures only until then). Other questions skipped →
defaults: no Telegram token yet; focus = audit + core pipeline fixes + working terminal; user pushes via
Save to GitHub (suggested branch `e3/takeover-20261207`).

## Architecture (unchanged canonical)
Vite/React desk (`frontend/`) · FastAPI `api.app` · durable SQLite runtime under QT_RUNTIME_ROOT ·
autonomy supervisor + market_ops worker. Emergent preview adapter: `backend/server.py` (:8001, runtime
`/app/runtime_data`, egress guard) and `frontend` `yarn start` (Vite :3000, /api → :8001).

## Implemented (7 Dec 2026) — see docs/e3/E3_TAKEOVER_REPORT.md
- Source-permission egress guard (requests + curl_cffi), `/api/source-permissions`, System panel
- BE/BZ history continuity with EQ-only eligibility; racy-clean archive-verdict fix
- PR #334 rank-IC and PR #335 label-cache fixes + methodology amendment A-E3-1
- Equity forward paper book opens at account capital (₹1 cr); restored books keep their capital
- Kite credential read cached by file identity (scan hot path)
- Synthetic replay harness repaired; scan/API benchmarks (`scripts/bench_scan.py`, `bench_api.py`)
- Static live-lock boundary tests; local CI emulator `scripts/run_ci_local.sh`
- Preview controls enabled via QT_DESK_ORIGINS

## Backlog
P0: owner adds Kite keys (secure card); D2 decision or Upstox token for permitted research history;
    push branch and run GitHub workflows at the exact SHA
P1: retire legacy equity engine (execution/autopilot + trade_executor) → single PaperBook account;
    host profiling of paper cycle (15 min) and settlement (73 min); SQLite connection consolidation;
    backoff for regime/index fetch when sources are paused; Today copy "sources paused" instead of "preparing"
P2: remove legacy_app.py, ui/, fintel/, ems/, simulator/ with their tests; Education contrast;
    capability_table honour owner overrides; aggregate blocked counts across processes

## Cycle E3-1 (7 Dec 2026, owner directive "profitable trading intelligence")
- Upstox Analytics Token added (secret UPSTOX_ANALYTICS_TOKEN); exploration lane 8/day (QT_PAPER_EXPLORATION_MAX_PER_DAY)
- Pre-registered + ran once: H-TS-01 FAIL, H-SR-01 FAIL, H-TOM-01 PASS (weak holdout) → forward shadow ledger
  (research/tom_shadow.py, QT_TOM_SHADOW=1, idempotent, file-locked), /api/research-lab, Research Lab panel
- Next: H-EXP-01 expiry week, H-RB-01 index rebalances, H-TOM-02 overlay on passive core (forward data only);
  Kite keys for paper entries; owner decision on paper allocation to H-TOM-01

## Kite web login (7 Dec 2026)
- Secrets KITE_API_KEY / KITE_API_SECRET set; /api/kite/login → Kite; /api/kite/callback persists KITE_ACCESS_TOKEN atomically (0600) to /app/.env and requests REFRESH_DATA_NOW
- Owner must set the Kite app redirect URL to <preview>/api/kite/callback; login is daily (token expires ~6 AM IST)
- Today page Zerodha tile: "Connect Zerodha" link (data-testid=kite-connect-button)

## Cycle E3-2 (7 Dec 2026, full-commitment alpha directive)
- Upstox equity panel acquired: 2,804 live NSE EQ keys → 2,315 served, 2016–2025-10, /root/qt_upstox (QT_UPSTOX_BULK_ROOT; declared bulk root)
- H-XS-E3-01 (dev 2018–21: momentum/composite/ridge/LightGBM) FAIL; H-XS-E3-02 (confirm 2022–25 momentum) FAIL
- Kite login hardened: single-use 10-min state via redirect_params + httponly cookie, constant-time compare, bounded store
- Docs: e3_research_cycle_2, e3_root_cause_ranking, H-XS preregs; Research Lab shows H-XS studies
- Next: D2 decision or licensed survivorship-free data → momentum on 20y; crash-protected momentum prereg; owner Zerodha login for forward paper

## Release candidate: integrated daily desk (18 Dec 2026) — see docs/e3/RELEASE_CANDIDATE_2026-12-18.md
Approved plan: one daily workflow; honest probabilities; exploration top five; 3 lanes; index F&O paper; Telegram once; Mac scripts.
- Integrated: fast-forward to claude/overnight-20261217 (391c05f2, +162) + cherry-picks 78fec9c5, 06bb5af1, e4f653a4, 95465ae7. Tag pre-integration-fd4588bf. Branch name locally still claude/takeover-20261129 (owner saves as an integration branch).
- New: product/daily_desk.py, product/selection_scorecard.py, product/fo_futures_paper.py, GET /api/daily-desk,
  frontend dailyDesk.tsx/.css (Today page, above the decision funnel), Telegram notify_daily_desk / notify_daily_pnl,
  hooks in research/autonomy/jobs.py (notify_scan -> on_scan; outcome resolution -> on_close),
  F&O: QT_FNO_PAPER_UNDERLYINGS (default NIFTY,BANKNIFTY), shared exploration cap (QT_FNO_SHARED_EXPLORATION_CAP=0 only in tests),
  scripts: quantterm_release.sh, release_state.py, verify_daily_cycle_fixture.py, verify_strategy_lifecycle.py, factor_usefulness.py
- Env on the Mac: QT_PAPER_EXPLORATION_MAX_PER_DAY=8 (install script adds it), QT_NATIVE_LIFECYCLE_ROOT (research journal on the desk), QT_FUT_MARGIN_RATE
- Tests: CI emulation 656 files (all green after fixes; test_host_supervisor_stop is load-sensitive), vitest 39/192, iteration_5.json 100%
- Gotchas: product/ must not import research.native_discovery (v5 code-identity closure test); no bare URL followed by ']' in
  scripts (egress-guard URL scan); a stray /app/node_modules breaks nothing but should not be committed

### Backlog
P0 (owner): Save to GitHub as integration branch; run `bash scripts/quantterm_release.sh install` on the Mac; Zerodha login in market
    hours -> first observed paper entries; confirm futures margin basis (declared 13% rate, 10% cap on margin)
P1: observed forward evidence (scorecard needs 20 sessions); remote CI at the saved SHA; Champion/Challenger graded on host;
    register a forward test for the 1-month reversal lead (factor report); stock F&O paper (Phase 2)
P2: SPAN margin from broker; equity intraday engine; exclude frontend/e2e from vitest glob; restore accepts parent backup dir
- 18 Dec follow-up: full CI re-run after fixes = 655/656 (only load-sensitive test_host_supervisor_stop); restore accepts the parent backup folder; desk shows stock F&O as paper only when QT_FNO_PAPER_UNDERLYINGS="*".

## Final release additions (18 Dec 2026, owner futures decision)
- product/fo_futures_paper.py v2: margin 10%/index from broker calculator (NfoMarketDataClient.order_margins), notional 25%/index,
  gross F&O notional 50% (futures + options strike*qty; gates futures entries only), gap allowance QT_FUT_GAP_PCT 0.5%, available cash,
  MTM each cycle, margin-rise square-off; unverified margin => SHADOW simulation (13% assumption, shadow_open/shadow_closed, no slot).
- tests/test_host_supervisor_stop.py: readiness handshake (race fix, assertions unchanged).
- 1-month reversal NOT registered (docs/research/reversal_1m_eligibility_2026-12-18.md): -0.54%/mo after costs, REJECT_SPEED_LIMIT.
- tests/test_daily_workflow_wiring.py: scheduler/backend wiring. Mac API port is 8765 (release scripts fixed).
- docs/e3/INSTALL_AND_DAILY_OPERATIONS.md: install command + daily routine.
- Final CI emulation: 657 files, 0 failed. vitest 39/192. Testing agent not re-run after these additions.
- Global CSS note: class "desk-note" collides with an existing app style (block children); use desk-line for inline bold text.
