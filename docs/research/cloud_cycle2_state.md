# Cloud cycle 2 state (resume file)

Read by every session of the scheduled task "QuantTerm cloud cycle 2". Window: 2026-12-12 20:55 IST to
2026-12-16 21:00 IST. Branch: `claude/cloud-20261208`. Live trading HARD-LOCKED. No deploy, no purchase,
no restricted data (D2 stays undecided: `nse_web` is never allowed, not even in CI). No fabricated results.

## Lease (one session works at a time)

lease_owner: interactive-20261212
lease_expires_utc: 2026-12-12T22:00:00Z

A session that finds an unexpired lease held by someone else does nothing except check CI and exit.
A session that takes the lease sets it to now + 3 h, commits only this block, and pushes before working.
Refresh the lease on every push.

## Task queue (top unblocked first; mark DONE / BLOCKED with evidence)

- T1 Product Acceptance: fixture lane. IN PROGRESS.
  Deterministic, labelled synthetic history, generated in CI only and refused outside CI. It proves
  the product's mechanics (bootstrap -> READY -> scan -> paper cycle -> restart).
  Real-data acceptance moves to its own workflow and stays failed as BLOCKED_D2 until the owner decides.
- T2 Legal research data: terms of the IIMA India four-factor library and the Ken French library.
  Status is UNRESOLVED until the terms are read. If permitted: add source profiles, then a
  preregistered factor-level study (momentum crash protection, volatility-managed factors) run in
  GitHub Actions. Raw data is never committed; only aggregate statistics are.
- T3 Engineering, shadow only, with tests: entry-timing variant (decision close vs buy-stop) through
  `core/evaluation_spec.py`, residual-momentum selection score, volatility-targeted portfolio sizing.
  Each is runnable on the host against the existing store. None changes live rules.
- T4 Relay: one report comment on issue #333 per fully green exact SHA (no private data).

## Log

- 2026-12-12 20:55 IST: cycle 2 started. Cycle 1's planned 96 h did not run: the session was
  suspended from 8 Dec 20:30 to 12 Dec 20:50 IST. No work happened in that window.
