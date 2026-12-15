# Equity entries vs F&O paper: audit, 15 Dec 2026

The owner's request, 15 Dec: QuantTerm takes no equity paper trades while F&O paper keeps losing
(DELHIVERY26DEC460CE, Rs -28,560.26). Cash equity is the primary mandate. Requests: find why, list the best
equity candidates with exact rejection reasons, audit the DELHIVERY trade, suspend new F&O entries while
existing positions stay managed, activate v5, prioritise native equity discovery, keep separate scorecards.
Do not force trades or weaken evidence. Live trading stays locked.

## What this session could and could not see

The running desk is on the owner's Mac, on production build `472d331c` (3 Dec). This cloud session has no
access to it: no shared folder, and the Mac session refuses messages from it. Everything below therefore
splits into **confirmed in the deployed code** (read at `472d331c`) and **needs the host**. No desk state
is claimed here. The audit script below reports the real state when it runs on the host.

## Confirmed in the deployed code (472d331c)

**C1. F&O and equity compete for the same account capacity, with no reservation for equity.**
`risk.portfolio_risk.account_exposure_gate` is the final check before every equity paper entry:

- Every open position of every book, F&O included, uses one of the account's 5 slots.
- F&O open risk counts at its **full premium** against the shared 5% ceiling.

The F&O book (`product.fo_paper_runtime`, `FoPaperBook`) allows up to 1% of equity of premium per position,
5 positions, and the same 5% ceiling. It runs on every 15-minute slot from 09:30 IST. So five F&O positions
can hold every slot and the whole ceiling. While they are open, every equity candidate that clears its own
gates is refused `MAX_POSITIONS` or `MAX_PORTFOLIO_RISK`. That contradicts "equity primary". The fix is an
allocation choice (for example an F&O slot cap, or a share of the ceiling reserved for equity). That is a
limit change, so it is the owner's decision, and this session did not make it.

**C2. There was no way to stop new F&O entries while keeping open positions managed.**

- The owner pause (`new_entries_paused`) reaches only the equity PAPER_CYCLE (`jobs._entry_reason`).
- `market_ops._run_fno` gates new option risk on the clock alone.
- `QT_FO_DIRECTIONAL_ENABLED=0` stops scheduling FNO_REFRESH altogether, which would also stop marking open
  positions. `DATA_PREPARE` still calls `_run_fno`, clock-gated entries included. It is not a safe pause.

Fixed in staging; see below.

**C3. A scheduler gate can silently turn every equity slot into management-only.**
`Supervisor._paper_for_snapshot` enqueues an entry pass (`snapshot_paper:` / `snapshot_slot_paper:`) only
when `_ensure_decision_simulation_authority()` holds. That requires `decision_simulation_gate.status()` to
report `discovery_ready`, which needs a fresh scan (`scan_is_fresh`) and a discovery board for that scan.
Otherwise it enqueues `snapshot_manage:` jobs, which run with entries forced off and every card reasoned
`SIMULATION_APPROVAL_REQUIRED`, or it enqueues nothing when no position is open. On 7 Dec the host showed
this pattern after an outage (runbook `docs/runbooks/2026-12-07-host-outages-and-recovery.md`).

**C4. The deployed equity paper cycle is slow.**
Profiled offline on 7 Dec: `run_reco_paper_cycle` took 519 s, 474 s of it re-reading the evidence corpus
once per decision. The host recorded a 1,072 s management cycle on 7 Dec. Slots are 15 minutes. The fix
(`c0384bc`, one evidence read per batch, 93 decisions ~97 s → 1.7 s) is on the development line and
**not deployed**.

**C5. The full chain of gates that can yield zero equity entries**, first blocker wins, and where each one is
recorded:

| Layer | Gate (reason code) | Recorded in |
|---|---|---|
| scheduler | entry clock; decision-simulation authority (`snapshot_manage:` = `SIMULATION_APPROVAL_REQUIRED`) | `autonomy/jobs.db`, `product/decision_simulation_gate.json` |
| job | `SPECIAL_SESSION_SETTLEMENT_ONLY`, `ENTRY_WINDOW_CLOSED`, `CAPABILITY_BLOCKED` (owner pause, health failures), `STALE_SCAN_SNAPSHOT` (recommendations built from another scan), `SCAN_SOURCE_UNVERIFIED`, `NO_DATA_SNAPSHOT`, `PAPER_CYCLE_UPSTREAM_UNSAFE`, `PAPER_AUTO_AUTHORITY_UNAVAILABLE`, `PAPER_AUTOPILOT_ERROR` | `autonomy/jobs.db` (status, error_code, result_summary) |
| candidate | `PAPER_TRADING_DISABLED`, `REGIME_STANDDOWN`, `STALE_RECOMMENDATION`, `LOW_QUALITY_SETUP` (tier not auto-enter: where the scanner's evidence gate lands), `ENTRY_TOO_EXTENDED`, `WAIT_FOR_ENTRY` (buy-stop not traded), `NO_VALID_ENTRY`, `DD_GATE_FAILED`, `EMPIRICAL_GATE_FAILED`, `HISTORICAL_EVIDENCE_PENDING`, `EVIDENCE_POLICY_BLOCK`, `INVALID_STOP`, `LIQUIDITY_FAILED` | `product/counterfactuals.jsonl` (one frozen row per decision) |
| account | `DUPLICATE_POSITION` (F&O underlyings included), `MAX_POSITIONS`, `SECTOR_CAP`, `CORRELATION_CAP`, `MAX_PORTFOLIO_RISK`, `INSUFFICIENT_CAPITAL`, `PER_NAME_CAP` | same, plus the three books |

The exploration lane can still take one evidence-pending name a day (`QT_PAPER_EXPLORATION`,
`product/paper_exploration.json`). It runs through every account gate above.

## Built in staging (branch `claude/blissful-carson-nhkssk`)

**F&O new-entry suspension** (`product/fo_entry_suspension.py`, commit `6a23b79`):

- Enforced in `run_fo_paper_cycle`, the only opener of F&O paper positions. Each candidate is skipped with
  `FNO_NEW_ENTRIES_SUSPENDED`.
- Settlement, stops, targets and EOD exits never read it.
- An unreadable state file counts as suspended. `QT_FNO_NEW_ENTRIES=suspended` also suspends. The
  environment cannot lift a recorded suspension.
- The F&O desk lists it first among its blockers.
- Tests: 12 in `tests/test_fo_entry_suspension.py` and 2 in `test_money_paths.py`. They include a stop that
  still settles while suspended. Removing the enforcement line fails both cycle tests.
- The commit applies cleanly to `472d331c` by itself, without the rest of the development line. On
  `472d331c` plus the patch, its tests, the F&O runtime, desk, market-ops and lifecycle suites and the full
  money-paths suite pass. Shipping the whole development line instead would also bring the E3 egress guard,
  which changes which data sources the desk may reach. That is a separate decision.

**Read-only desk audit** (`scripts/desk_audit.py`):

- Answers the four questions from the desk's own records.
- Today's paper_cycle jobs: entry vs management-only passes, error codes, recorded reasons, durations and
  slot overruns.
- Simulation approval, scan/recommendation match, frozen candidate decisions, exploration quota.
- Account capacity under the gate's own rule.
- Top validated and top experimental equity candidates, **listed apart**, each with the decision recorded
  for it this session.
- The F&O trade: every recorded field, plus derived numbers that name their formula.
- Separate equity and F&O daily scorecards.
- SQLite is opened read-only and never created. Nothing is written under the logs directory. A missing
  source is `UNAVAILABLE`, never filled in.
- Tests: 9 in `tests/test_desk_audit.py`.

## Owner steps on the host, in order

1. **Run the audit (read-only, changes nothing).** From a checkout of this branch, against the desk's logs:
   ```bash
   python scripts/desk_audit.py --logs-dir <runtime>/logs --session 2026-12-15 --fo-symbol DELHIVERY26DEC460CE --md /tmp/desk_audit.md --json /tmp/desk_audit.json
   ```
2. **Suspend new F&O paper entries** (production change, needs the owner's go-ahead):
   - apply commit `6a23b79` to the deployed build;
   - restart the stack;
   - then run:
   ```bash
   python -m product.fo_entry_suspension suspend --reason "F&O audit pending (owner, 15 Dec)"
   ```
   Open positions keep being managed. `python -m product.fo_entry_suspension resume` lifts it.
3. **Activate v5 before 09:15 IST on 16 Dec**, so the 15 Dec session is predicted. Steps:
   `docs/research/prospective_native_leads_v5_2026-12-14.md` § Activation. Sessions before activation are lost
   forward data, never backfilled.
4. **Decide the allocation (C1):** whether F&O may hold equity's slots and risk ceiling.
5. **Deploy the paper-cycle performance fix (C4)** if the audit shows overruns.

## Not done here, and why

- **Today's desk state, the actual top 10 and the DELHIVERY facts.** These need the host; step 1 produces
  them. No number in this note describes the live desk.
- **F&O suspension on the running desk.** It needs a deploy on the host (step 2).
- **v5 activation and native discovery runs.** These are host operations. Native discovery's equity
  programmes (`native-screen-v1`, `native-search-v1`) exist and run on verified data only.
- **Equity entries.** None were forced, and no evidence gate was changed.
