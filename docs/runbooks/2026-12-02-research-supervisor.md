# Research operations supervisor (prepared 1–2 Dec 2026; NOT loaded)

**Why it exists.** On 1 Dec the 19:50 research check fired into a Claude session
that had lost its computer at 15:26, so the session-1 checks and the research
ledger's first run waited until a new session started at 22:20. QuantTerm's
routine research operations must not depend on a live Claude conversation.

**What it is.** `research/prospective/ops_supervisor.py`, run by launchd
(`com.quantterm.research.supervisor`, every 10 minutes and on wake) from its
own frozen checkout. Its state lives in `/Users/apple/QuantTermResearch/supervisor`,
outside every evidence root.

| Duty | How | Never |
| --- | --- | --- |
| Research-ledger execution, on time | Runs the **frozen** ledger (`code-research-67413c82`, identity checked first: HEAD, clean tree, registered code/spec hashes) for each freeze without a prediction while it is still before 09:15 IST of the next session, less 10 minutes | Runs it after the cutoff. The frozen `run` would write a late prediction, so the ledger sees a *view* of the collector root holding only the freezes still on time (links to the real files: same bytes, same hashes) |
| Missed-publication record | A freeze past its cutoff with no prediction is written to `ledger_missed.jsonl` and alerted once | Creates a prediction for it |
| Daily integrity | Collector `verify` (read-only, frozen collector code) after every chain change and at least daily; audit of every ledger receipt (bound to its bytes, before its cutoff) and of the registration | Repairs anything |
| Missed-session detection | Collector MISSED records; a still-pending acquisition escalates WARN 18:30, ALERT 20:30, URGENT 07:30 on the deadline morning | Backfills |
| Transport diagnosis | While the pending reason is a transport failure, a DNS/TCP/TLS probe of `assets.upstox.com` and `api.upstox.com` and one unauthenticated HEAD on the public instrument file, at most every 30 minutes (`probes.jsonl`) | Uses the token, records an address or a message |
| Outcome maturation | Counts matured outcome files, official-close and reference receipts | Runs the ledger's `evaluate`: outcome statistics are looked at only on the registered diagnostics schedule |
| Operational reporting | One report per session (`reports/<session>.json`) and one summary message: counts and statuses only | Sends a price, symbol, ISIN or raw value |
| Failure notification | The owner's existing Telegram channel (keys read from the host `.env`, never logged), a local notification for ALERT/URGENT, and `alerts.jsonl`; each alert once per level | Sends text containing a secret (refused in code) |
| Power watch | Battery during 16:00–22:30 or 07:00–09:15 on a session day | Changes power settings |
| Safe recovery | Retries its own idempotent steps (the ledger until 10 minutes before the cutoff); everything else is an alert naming the owner step below | Loads, unloads or restarts any service |

## Evidence before activation

- **Tests:** `tests/test_ops_supervisor.py` (12; the twelfth runs a second frozen
  ledger, spec v4, beside v3): on-time run through the view;
  a freeze past its cutoff is missed and never predicted; nothing starts inside
  the margin; a moved or dirty ledger checkout is refused; escalation levels
  with a probe and once-per-level alerts; a Friday pending is URGENT only on
  Monday morning; power, not-loaded, stale and verify alerts; one sanitized
  report per session; the notifier never logs or sends a secret; overlapping
  roots are refused before anything is written; dry runs neither run the
  ledger nor send.
- **Live dry run, 1 Dec 23:43 IST** (read-only, scratch state root): 15.7 s,
  93 MB peak; collector loaded, last tick 6.7 min old; `verify` ok; ledger audit
  ok; no ledger run due; one sanitized session report.
- **Live rehearsal of the ledger path, 1 Dec ~23:50 IST:** the supervisor ran
  the frozen checkout as a subprocess through a view of the live collector root
  into a **scratch** ledger root. The registration identity equalled the live
  ledger's, and the 1 Dec prediction was identical (same freeze hash, book and
  ranks). The view was removed; the frozen checkout stayed clean; the
  collector root was untouched. The scratch root was deleted (rehearsal, never
  evidence).

## Activation (needs the owner's words: "approve research supervisor")

```bash
# S1: frozen, CI-green checkout of the supervisor (SHA = the CI-green commit that contains it)
git -C /Users/apple/0to100 worktree add --detach /Users/apple/QuantTermResearch/code-supervisor-<sha> <sha>
# S2: configuration (validated before it is written; refuses to overwrite)
PY=/Users/apple/0to100/.venv/bin/python; ST=/Users/apple/QuantTermResearch/supervisor
cd /Users/apple/QuantTermResearch/code-supervisor-<sha> && PYTHONPATH=$PWD $PY -m research.prospective.ops_supervisor init \
  --state-root $ST --collector-root /Users/apple/QuantTermResearch/prospective-upstox \
  --collector-code /Users/apple/QuantTermResearch/code-34ebdbb1 --shadow-root /Users/apple/QuantTermResearch/shadow-upstox \
  --ledger-root /Users/apple/QuantTermResearch/shadow-research --ledger-code /Users/apple/QuantTermResearch/code-research-67413c82 \
  --expected-ledger-head 67413c823250e5029b44e3ec7239a0c747a67713 \
  --expected-code-sha256 060a61b38d19706588f1fde58f6ac5586f754f21d559258e38d3fbdb3de3473d \
  --expected-spec-sha256 <spec_sha256 from shadow-research/SPEC.json> \
  --python $PY --start 2026-12-02 --env-file /Users/apple/0to100/.env --notify telegram,local
#   optional, with "approve research v4": the R2c ledger as an extra ledger. Freeze it at the same SHA and
#   take its expected code hash from the frozen checkout itself:
#   V4=/Users/apple/QuantTermResearch/code-research-v4-<sha>; git -C /Users/apple/0to100 worktree add --detach $V4 <sha>
#   (cd $V4 && PYTHONPATH=$V4 $PY -c "from research.prospective import shadow_research_v4 as V; print(V.code_sha256(), V.spec_sha256())")
#   then pass --extra-ledgers-json with [{"name": "v4", "module": "research.prospective.shadow_research_v4",
#   "root": "/Users/apple/QuantTermResearch/shadow-research-v4", "code": "$V4", "store_arg": true,
#   "expected": {"git_head": "<sha>", "code_sha256": "<printed>", "spec_sha256": "<printed>"}}]
mkdir -p $ST/log
# S3: one dry tick, then one message to prove the channel
PYTHONPATH=$PWD $PY -m research.prospective.ops_supervisor tick --state-root $ST --dry-run
PYTHONPATH=$PWD $PY -m research.prospective.ops_supervisor notify-test --state-root $ST
# S4: load (between collector ticks; it never touches the collector)
sed -e "s#__CODE__#$PWD#g" -e "s#__STATE__#$ST#g" deploy/launchd/com.quantterm.research.supervisor.plist \
  > ~/Library/LaunchAgents/com.quantterm.research.supervisor.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.quantterm.research.supervisor.plist
# S5: after the first tick
PYTHONPATH=$PWD $PY -m research.prospective.ops_supervisor status --state-root $ST
```

**Rollback:** `launchctl bootout gui/$(id -u)/com.quantterm.research.supervisor`.
Nothing else changes: the collector, the shadow ledger and the research
ledger keep their own state, and the supervisor's state root can stay for
audit.

**While it is loaded, the Claude evening checks become verification only**
(they confirm the supervisor's report and fill the five-session table). The
ledger run is idempotent: whichever runs first writes, the other reports
`already`.

## What each alert asks of the owner

| Alert | Meaning | Owner step |
| --- | --- | --- |
| POWER | On battery in a critical window | Plug in AC; keep the lid open (lid-close sleep stops every agent) |
| COLLECTOR_NOT_LOADED | The collector's launchd agent is gone | `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.quantterm.research.prospective-upstox.plist` (the existing plist, unchanged) |
| COLLECTOR_STALE | No collector tick for 40+ min while the host is awake | Check `log/launchd.err.log` in the collector root; ask Claude to diagnose |
| ACQUISITION_PENDING | Today's data not acquired yet; the probe line says whether DNS, TCP or TLS failed | Network/DNS on the Mac, or provider outage; the collector keeps retrying until 09:00 |
| SESSION_MISSED | The collector chained a MISSED record | None possible after the deadline; the reason is in the record |
| LEDGER_MISSED_PUBLICATION | No research prediction before the cutoff (the host was asleep or the run failed) | None: the formation is lost, never faked |
| LEDGER_REFUSED | The frozen research checkout moved or its registration differs | Do not run the ledger by hand; ask Claude to investigate |
| VERIFY_FAILED / LEDGER_AUDIT_FAILED | Integrity problem | Stop and investigate; nothing was repaired |
| SESSION_REPORT | One per session; INFO when everything passed | None |

## Activation record (2 Dec 2026, owner approval: "I approve the research supervisor. I approve research v4 and the separate R2c prospective shadow ledger", at b5195eaf, CI 10/10)

| Gate | Done | Evidence |
| --- | --- | --- |
| S1 frozen checkouts | 07:51 IST | `/Users/apple/QuantTermResearch/code-supervisor-b5195eaf` and `/Users/apple/QuantTermResearch/code-research-v4-b5195eaf`, both HEAD b5195eaf966ac, clean |
| v4 expected identity | from its own frozen checkout | code `57d91bfdc4c5…`, spec `d8417aa77b5b…`, first session 2026-12-02 (the 1 Dec freeze can never be predicted by v4) |
| S2 configuration | 07:52 | state `/Users/apple/QuantTermResearch/supervisor`, start 2026-12-02; ledgers v3 (code-research-67413c82) and v4 (store_arg); notify telegram + local; `activation/extra_ledgers.json` kept |
| S3 dry tick | 07:52 | no errors; verify ok; both ledgers with nothing due; a real POWER warning (on battery 88% inside 07:00–09:15) |
| Telegram delivery | 07:53:02 | `notify-test` through the frozen code: Telegram API accepted (HTTP 200); token never logged (checked) |
| S4 launchd | 07:53:17 | `com.quantterm.research.supervisor` bootstrapped; **install-time deviation:** stdout → `/dev/null` (every tick is already in `ticks.jsonl`; the full stdout copy would add ~250 MB a year); stderr → `log/launchd.err.log` (empty) |
| S5 first tick | 07:53:18 | launchd run 1, exit 0, verify ok, POWER warning delivered via Telegram |
| Autonomy | 08:04:31 | launchd run 2 on its own 10-minute schedule, exit 0, no errors, the POWER warning not repeated (deduplicated): no Claude session involved |

**v4 registration** happens on its first eligible formation, the 2 Dec freeze,
between this evening's acquisition and 09:15 on 3 Dec, through the
supervisor's on-time view. The distinctness rule (Spearman with R2 ≤ 0.9) is
enforced at that moment; if it fails, v4 refuses and nothing is written.
