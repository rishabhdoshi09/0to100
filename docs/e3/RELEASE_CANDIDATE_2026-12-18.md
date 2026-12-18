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

## 3. Test results (cloud, 18 Dec 2026)

| Check | Result |
| --- | --- |
| Local CI emulation, 656 test files (full re-run after all fixes) | 655 passed; 1 (`test_host_supervisor_stop`, a timing test) fails only under 12-way parallel load and passes alone |
| Frontend | tsc clean; vitest 39 files / 192 tests |
| Daily cycle on synthetic fixture (2,000 symbols) | 13 of 13 checks |
| Strategy lifecycle on fixtures (V4, V5, V6, turn of month, scanner, index F&O, Champion/Challenger, native loop) | 8 of 8 families function |
| Independent test agent (`test_reports/iteration_5.json`) | Backend 100%, frontend 100%, no issue found |

## 4. Not verified, or not done

- No Zerodha session exists: no observed paper entry, no live F&O quote, no observed futures trade.
- Telegram delivery: tested with a stand-in sender only.
- Mac: install, launchd, memory and disk behaviour are unverified. Run `bash scripts/quantterm_release.sh install`.
- Remote GitHub workflows: not run (needs Save to GitHub).
- Futures margin is a declared rate of notional (13% default), not the exchange SPAN figure; the 10% name cap
  is applied to margin, not notional. Owner should confirm both.
- V4/V5/V6 learn into research priorities only. They have no authority over trades until a registered checkpoint passes.
- Settlement ledger rewrites were left as designed (see `docs/research/settlement_json_rewrites_design_2026-12-08.md`).
- Champion/Challenger grading on the host has not yet produced a graded Challenger since the 18 Dec fix.
