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

- T1 Product Acceptance fixture lane: DONE. Green at c81219f (run 48993029714) and d78e104 (48996340725, with
  fixture indices: Market Report PASS; FIXTURE DATA pill e2e PASS). Real data: separate workflow, BLOCKED_D2.
- T2 Legal research data: BLOCKED. IIMA library: citation request only; French library: copyright only;
  datasets/s-and-p-500 (Shiller): the packager states no licence for the original. None grants automated
  use for private trading research; registered UNRESOLVED (iima_factor_library, french_data_library).
  Unblock: the owner's permission decision, or written permission from the providers.
- T3 Shadow engineering: DONE (merged cb76db5): research/entry_timing.py, residual_momentum.py,
  vol_sizing.py. Real-data runs need the host (SSD store copy); not run here.
- T4 Egress guard gaps found by tracing the fixture stack (all fixed with failing-first tests):
  api.app/terminal_api unguarded (c81219f); Python children unguarded (e7a717a); requests redirects,
  urllib and the news fetcher's feedparser fallback (969b5cd); opt-in QT_EGRESS_STRICT for unregistered
  hosts (next commit). OPEN for the owner: 4 unregistered news RSS hosts in config.py and the US universe
  sources (en.wikipedia.org, www.nasdaqtrader.com) are reachable unless strict mode is on.
- T5 Next unblocked work for scheduled sessions:
  a) curl_cffi redirects cannot be hooked per hop (yfinance only; all yahoo hosts UNRESOLVED): consider
     forcing allow_redirects=False for guarded curl sessions, with tests, if yfinance still works on permitted paths.
  b) Fixture lane evidence: record /api/source-permissions guard counters in the acceptance artifact and assert
     installed/children_inherit/urllib_guarded/redirects_guarded are true.
  c) Smoke-run the three shadow research CLIs with --fixture in CI so they stay runnable.
  d) Review new owner-authored quantterm-relay-v1 comments on issue #333 and act on them.

## Log

- 2026-12-12 20:55 IST: cycle 2 started. Cycle 1's planned 96 h did not run: the session was
  suspended from 8 Dec 20:30 to 12 Dec 20:50 IST. No work happened in that window.
- 2026-12-12 21:00-22:30 IST (interactive session): fixture lane built and green; four egress-guard gaps found
  by tracing and fixed; research fork merged. All five required workflows green at d78e104 (CI 48996340084,
  Product Acceptance 48996340725, Terminal UI 48996340057, Host Migration Gate 48996340002, Dependency
  Advisory 48996339970); Product Acceptance (real data) 48996340050 BLOCKED_D2 as designed.
