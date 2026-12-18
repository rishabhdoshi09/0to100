# QuantTerm release candidate: integrated daily desk (18 Dec 2026)

Status: **software release candidate, verified in the cloud only.** No trading edge is validated. Live broker
execution stays hard-locked. Nothing here was verified on the production Mac, with a Zerodha session, or with
real Telegram delivery.

## 1. Code base integrated

| Source | Result |
| --- | --- |
| `claude/overnight-20261217` (391c05f2; contains 43616c81, 428a2aac, 9a17262b and all E3 work) | Fast-forwarded: +162 commits |
| `claude/product-daily-20261218` (95465ae7, 06bb5af1, e4f653a4) and `claude/evolution-hotfix-20261218` (78fec9c5) | Four commits cherry-picked cleanly |
| 5cae56b3, 3cb5b052 (evolution hotfix), 1986af34 (`claude/collector-hotfix-20261216`) | Already contained in overnight; no change needed |
| `p0-canonical`, `discovery-audit`, `integration`, `cloud` (Dec 8-13) | Fully contained in overnight |

Rollback point: tag `pre-integration-fd4588bf`.

## 2. Built in this release

- **Daily desk** (`product/daily_desk.py`, `GET /api/daily-desk`, Today page): top five with lane labels, five
  decision states, three lanes, per-lane performance, learning ON vs OFF, strategy register (software functioning
  vs statistically proven), context-factor report, overnight research journal.
- **Exploration ranking**: fixed 0-100 rule, every component shown; no probability or expectancy on exploration cards.
- **Selection scorecard** (`product/selection_scorecard.py`): top five vs market, all setups, 5-day momentum and
  random five; frozen once per data session; settled from official closes at 1, 5 and 20 sessions; no verdict
  below 20 settled sessions.
- **Index F&O paper**: paper entries limited to Nifty and Bank Nifty (`QT_FNO_PAPER_UNDERLYINGS`); stock F&O is
  analysis only; F&O entries draw on the same daily exploration cap as equities.
- **Index-futures paper book** (`product/fo_futures_paper.py`): executable bid/ask, spread and volume checks, lot
  size, expiry, charges, 1% risk, shared 5% open-risk ceiling, wired into the F&O cycle and account risk.
- **Telegram**: daily desk alert once per data session, daily paper P&L once per day (remembered across days and restarts).
- **Release tooling**: `scripts/quantterm_release.sh` (install, verify, backup, rollback, lifecycle),
  `scripts/release_state.py`, `scripts/verify_daily_cycle_fixture.py`, `scripts/verify_strategy_lifecycle.py`.
- **Factor report** (`scripts/factor_usefulness.py`): 2018-2021 development window, 47 monthly decisions.
  1-month reversal: incremental rank IC +0.034, t +3.25 (clears the 10-test bar; a lead, not confirmed).
  The other nine factors add nothing after the rest. Delivery and derivatives positioning: no permitted data.
- Fixed: SQLite index-repair test on older SQLite builds (message wording only).

## 3. Final-release additions (18 Dec, after the owner's futures decision)

- **Index futures limits.** Margin at most 10% of capital per index, read from the broker margin calculator for
  the actual contract and quantity; notional at most 25% per index; gross F&O notional (futures plus strike x
  quantity of open paper options) at most 50%; planned risk at most 1% including a gap allowance (0.5% of entry,
  `QT_FUT_GAP_PCT`); shared 5% open-risk ceiling; new margin must fit in available cash. Positions are marked
  every cycle; exits fill at the executable price, so a gap through the stop is booked at the gap price; a margin
  rise past the 10% cap squares the position off. If the broker margin cannot be read, the trade is a **shadow
  simulation** on an assumed 13% (no capital, no exploration slot, kept in a separate list).
  The 50% gross cap gates futures entries only; the existing options lane keeps its own premium-risk sizing.
  There was no separate correlation limit in the account-risk code to preserve; Nifty and Bank Nifty futures are
  bounded together by the 50% gross cap and the 5% open-risk ceiling.
- **Supervisor timing test.** The failure was a race in the test, not the product: under load SIGTERM reached the
  child before it had installed its handler. The child now announces readiness first. Assertions unchanged.
- **1-month reversal.** Not registered. Distinct from v5 N4 but not eligible: negative after costs on its own
  window and rejected by the registered economic screen. See `docs/research/reversal_1m_eligibility_2026-12-18.md`.
- **Scheduler wiring.** `tests/test_daily_workflow_wiring.py` checks the real path: host supervisor -> autonomy
  scheduler (scan -> scorecard freeze and desk alert; paper cycle -> exploration entries; outcome resolution ->
  learning ingest, scorecard settle, daily P&L alert; learning, research and tournament cycles) and -> market-ops
  (options then index futures); research supervisor -> prospective lanes and the native research loop.
  The prospective lanes (v4 to v6) and the native loop are switched on by the Mac's research-supervisor config,
  which cannot be seen from the cloud.
- **Mac port fix.** The release scripts now talk to the desk API on port 8765 (the Mac's port), not 8000.

## 4. Test results (cloud, 18 Dec 2026, final)

| Check | Result |
| --- | --- |
| Local CI emulation (12 shards, one pytest per file) | **657 files, 0 failed** (1,129 s) |
| Frontend | tsc clean; vitest 39 files / 192 tests |
| Daily cycle on synthetic fixture (2,000 symbols) | 13 of 13 checks; scan 3.8 s; desk build 18 ms |
| Strategy lifecycle on fixtures | 8 of 8 families function |
| `release_state.py verify` in the cloud | 10 of 11 (Telegram has no credentials here) |
| Independent test agent (`test_reports/iteration_5.json`) | 100% backend and frontend, before the final additions; not re-run after them |

Performance (cloud container, measured while the CI run was using all cores):

| Measure | Result |
| --- | --- |
| Full-market scan, 2,000 symbols x 260 sessions (synthetic) | 3.8 s |
| Daily desk build | 7 to 18 ms warm, 194 ms cold |
| `GET /api/daily-desk` | median 2.1 ms, max 94 ms (30 s cache) |
| `GET /api/health`, `/api/research-lab`, `/api/forward-evidence` | median 2 to 3 ms |
| `GET /api/learning-scorecard` | median 4 ms, one cold call 3.7 s |

None of these were measured on the Mac.

## 5. Changed files in this release (on top of the integrated upstream)

New: `product/daily_desk.py`, `product/selection_scorecard.py`, `product/fo_futures_paper.py`,
`frontend/src/dailyDesk.tsx`, `dailyDesk.css`, `dailyDesk.test.ts`, `dailyDeskView.test.ts`,
`scripts/quantterm_release.sh`, `release_state.py`, `verify_daily_cycle_fixture.py`, `verify_strategy_lifecycle.py`,
`factor_usefulness.py`, `tests/test_daily_desk.py`, `test_fno_index_paper_policy.py`, `test_daily_workflow_wiring.py`,
`docs/e3/RELEASE_CANDIDATE_2026-12-18.md`, `docs/e3/INSTALL_AND_DAILY_OPERATIONS.md`,
`docs/research/reversal_1m_eligibility_2026-12-18.md`, `docs/research/factor_usefulness_2026-12.json`.

Changed: `terminal_product_api.py` (+34), `research/autonomy/jobs.py` (+10), `research/autonomy/telegram_notifications.py` (+64),
`product/fo_paper_runtime.py` (+37), `operations/market_ops.py` (+8), `risk/portfolio_risk.py` (+7), `data/nfo_market.py` (+4),
`frontend/src/marketRadarViews.tsx` (+2), `frontend/src/productApi.ts` (+43), `tests/conftest.py` (+5),
`tests/test_host_supervisor_stop.py`, `tests/test_sqlite_index_repair.py`.

30 files, about 3,000 lines added, 6 removed. No frozen protocol, preregistration or live-lock file was changed.

## 6. Earlier test results (superseded by section 4)

| Check | Result |
| --- | --- |
| Local CI emulation, 656 test files (full re-run after all fixes) | 655 passed; 1 (`test_host_supervisor_stop`, a timing test) fails only under 12-way parallel load and passes alone |
| Frontend | tsc clean; vitest 39 files / 192 tests |
| Daily cycle on synthetic fixture (2,000 symbols) | 13 of 13 checks |
| Strategy lifecycle on fixtures (V4, V5, V6, turn of month, scanner, index F&O, Champion/Challenger, native loop) | 8 of 8 families function |
| Independent test agent (`test_reports/iteration_5.json`) | Backend 100%, frontend 100%, no issue found |

## 7. Not verified, or not done

- No Zerodha session exists: no observed paper entry, no live F&O quote, no observed futures trade.
- Telegram delivery: tested with a stand-in sender only.
- Mac: install, launchd, memory and disk behaviour are unverified. Run `bash scripts/quantterm_release.sh install`.
- Remote GitHub workflows: not run (needs Save to GitHub).
- The broker margin calculator call has never run against a real Zerodha session; until it does, every futures
  trade will be a shadow simulation.
- V4/V5/V6 learn into research priorities only. They have no authority over trades until a registered checkpoint passes.
- Settlement ledger rewrites were left as designed (see `docs/research/settlement_json_rewrites_design_2026-12-08.md`).
- Champion/Challenger grading on the host has not yet produced a graded Challenger since the 18 Dec fix.
