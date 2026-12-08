# Upstox collector: the first five sessions (operational checks)

**Deployment:**
- **Collector:** frozen `/Users/apple/QuantTermResearch/code-34ebdbb1`.
- **Root:** `/Users/apple/QuantTermResearch/prospective-upstox`.
- **Shadow ledger:** `/Users/apple/QuantTermResearch/shadow-upstox`, in the
  tick, spec of 34ebdbb1.
- **Research ledger:** `/Users/apple/QuantTermResearch/shadow-research`. It is
  run by the scheduled evening checks, after the freeze and before 09:15 IST,
  **from the frozen checkout named below and nothing else**, so that its
  registered code hash stays fixed:
  - research ledger code: `/Users/apple/QuantTermResearch/code-research-67413c82`
    (detached at 67413c82, CI green on that exact SHA; spec
    `research.prospective.shadow-research/3`). Its code identity is the
    whole first-party import closure (about 537 files, parent packages
    included), recorded in `SPEC.json` at registration with the interpreter
    and numpy/pandas/scipy versions.
  - **Superseded, never run, do not use:** `code-research-c5ef6b12` (spec
    v2) and `code-research-c1148a17` (its code hash covered
    `shadow_research.py` alone; the independent review of 1 Dec found the
    narrow hash and then 9 executed files missing from the first closure fix).
    Deleting them is left to the owner.

**A session passes when:**
- the source receipt is SESSION (returned ≥ 98%, dated ≥ 97%, clock trusted);
- the FREEZE is chained, with an on-time publication receipt;
- the shadow prediction and the research prediction are written before 09:15;
- the previous session's official-close receipt is OK (morning or after
  15:45);
- `verify` is ok, and there are no unexplained errors.

Intelligence capabilities are enabled one at a time, only after all five
sessions pass.

| Session | Acquisition | Freeze / publication | Shadow | Research ledger | Official close (prev. session) | verify | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-01 | **SESSION** at 20:58 IST: 8 requests; 3,005 asked, 100% returned, 3,003 dated (99.93%), 2 undated, 8 no-trade; clock skew 0.35 s. Before that, 13 ticks (16:44–19:49) were PENDING `MASTER_UNAVAILABLE:TRANSPORT` (see known issues) | FREEZE seq 0: 2,627 rows, 739 eligible; published 20:59, on time (deadline 09:00 2 Dec) | Written 20:58 with its receipt; learner INACTIVE (expected) | **Registered 22:52** from `code-research-67413c82` (code `060a61b3…`, spec `440ae98d…`, 537 files): R2 PREDICTED (700 ranked, 5 in book); R1, R3, R4, R5 FEATURES_UNAVAILABLE (no intel root, as planned); an immediate re-run reported `already` with the identity check passing | n/a (first live session) | ok (chain 1) | **PASS.** Adjacency SEED_BOUNDARY (expected for the first live session). CA rotation 150 per tick, 1 flagged. The host clamshell-slept on battery 19:56–20:46 (charger off), which explains the 69-minute tick gap. The 19:50 check fired into a session that had lost its computer at 15:26, so it ran at 22:20 in a new session |
| 2026-12-02 | **SESSION** at 18:57 IST: 8 requests; 3,007 asked, 100% returned, 3,005 dated (99.93%), 2 undated, 8 no-trade; clock skew 0.65 s. Before that, 3 ticks (18:09–18:41) were PENDING `MASTER_UNAVAILABLE:TRANSPORT`; the supervisor's probe found **DNS failing** for both Upstox hosts at 18:15 (host network down) and DNS/TCP back with TLS still failing at 18:48 | FREEZE seq 1: 2,629 rows, 740 eligible; published 18:58, on time (deadline 09:00 3 Dec) | Written with its receipt; learner INACTIVE (expected) | Run by the research supervisor: **v3** (code `060a61b3…`, spec `440ae98d…`) R2 PREDICTED (701 ranked, 5 in book), R1/R3/R4/R5 FEATURES_UNAVAILABLE as planned; **v4 REGISTERED 19:14** from `code-research-v4-b5195eaf` (code `57d91bfd…`, spec `d8417aa7…`, 542 files), distinctness check rank correlation with R2 0.41 (gate ≤ 0.9), R2c PREDICTED (701 ranked, 5 in book); both write-once with receipts, identities match | 2026-12-01: OK, captured 18:58 (after 15:45); 2,995 of 2,995, 1,493 differ from the evening snapshot (as A3 found) | ok (chain 2); CA listing lag 0 | **PASS.** CA rotation 150 per tick, 0 flagged. Supervisor SESSION_REPORT 19:25 delivered; its 18:35 POWER and ACQUISITION_PENDING alerts did not reach Telegram (same network outage). Host on battery from the evening (47% at 19:40) |
| 2026-12-03 | **MISSED**: no acquisition. The host was in low-power sleep from 13:02 (drive off the bus) | Chained `MISSED` (seq 3, `SESSION_MISSING`, deadline 4 Dec 09:00), detected 7 Dec 16:57 | none | none | n/a | ok | Host outage; not recoverable from a later quote (no fabricated bars) |
| 2026-12-04 | **MISSED**: no acquisition (host outage continued) | Chained `MISSED` (seq 4, `SESSION_MISSING`), detected 7 Dec 16:57 | none | none | n/a | ok | Host outage |
| 2026-12-07 | **SESSION** at 16:41 IST: 8 requests; 3,018 asked, 100% returned, 3,015 dated (99.90%), 3 undated, 2 no-trade; clock skew 0.47 s | `FREEZE` seq 2 at 16:41:42, chained | 16:41:43 | v3 16:43:32, v4 16:44:15 (before 09:15 on 8 Dec) | UNAVAILABLE: the previous session, 4 Dec, was MISSED | ok (chain 5, 8 Dec 08:2x) | |

**Five-session qualification (Q5), recorded 8 Dec: FAIL by the registered rule.**
- 3 and 4 Dec are MISSED (host outages), not SESSION.
- The official close for 4 Dec is unavailable.
- 1, 2 and 7 Dec pass every operational check; `verify` is ok throughout.

Intelligence capabilities stay off. Qualification restarts with the next five consecutive sessions on a host that
stays on AC with the lid open.

## Known issues (found in the checks; fixed only at the next collector redeploy)

- **Master download failures are not diagnosable.** On 1 Dec the instrument
  master failed with `TRANSPORT` on 13 consecutive ticks (16:44–19:49) and
  succeeded at 20:58. The acquisition receipt keeps only the error code: the
  client's redacted exception text (DNS, connect, read timeout on a
  multi-megabyte file) is dropped. The 09:00 deadline was never at risk on
  1 Dec, but a failure lasting into the morning would cost a session. Fix:
  keep the redacted text in the pending reason and the tick log. Bundle it with
  the 2027-calendar redeploy (about 15 Dec); a frozen collector is not changed
  for diagnostics alone.
- **The in-tick shadow ledger's code identity is narrow.**
  `shadow_upstox.py` hashes only its own file and not `shadow.py` (same class
  as the research ledger's defect fixed in 67413c82). Its registered spec
  cannot change without a new shadow root, so the fix waits for a redeploy
  that starts a new shadow root; until then its identity covers less than it
  claims.

## Evening check procedure (self-contained; any session can run it)

Run after 19:50 IST on each session day. Read-only on the collector; the only
write outside the repo is the research ledger.

```bash
R=/Users/apple/QuantTermResearch/prospective-upstox
PY=/Users/apple/0to100/.venv/bin/python
D=2026-12-0X            # the session being checked
# 1. host and service
date; pmset -g batt | sed -n 2p; launchctl list | grep prospective-upstox
pmset -g log | grep -E "^$D .*(Sleep|Wake) " | tail     # sleeps explain tick gaps
# 2. acquisition, freeze, publication, shadow, official close, reference
cat $R/status.json; cat $R/chain.jsonl
grep '"pending": \[[^]]' $R/log/ticks-*.jsonl | tail -3   # e.g. MASTER_UNAVAILABLE:TRANSPORT
ls $R/receipts/source $R/receipts/publish $R/receipts/official $R/receipts/ref
ls /Users/apple/QuantTermResearch/shadow-upstox/predictions /Users/apple/QuantTermResearch/shadow-upstox/receipts
# 3. integrity (frozen collector code)
cd /Users/apple/QuantTermResearch/code-34ebdbb1 && $PY -m research.prospective.upstox_collector verify --root $R
$PY -m research.prospective.upstox_collector ca-lag --root $R
# 4. research ledger, ONLY from the frozen checkout, before 09:15 IST next session
cd /Users/apple/QuantTermResearch/code-research-67413c82 && env -u QT_SOURCE_ALLOW -u QT_RUNTIME_ROOT \
  PYTHONPATH=$PWD nice -n 10 $PY -m research.prospective.shadow_research run \
  --collector-root $R --out-root /Users/apple/QuantTermResearch/shadow-research
```

Then fill the session's row (counts and statuses only: the repository is
public, so no raw values), commit in `/Users/apple/QuantTermResearch/dev-alpha-research`,
push to both `claude/takeover-20261129` and `claude/alpha-research-20261201`,
and wait for every CI workflow on that exact SHA (the workflows cancel
in-progress runs, so do not push twice while one is running).
