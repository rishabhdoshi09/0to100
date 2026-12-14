# Cloud continuation progress (8 Dec 2026 onward)

> **Errata, 14 Dec 2026 (owner):** D2 permits held-archive research only. Allowing `nse_web` or `nse_indices` in CI is not a D2 option, and Product Acceptance (real data) needs a permitted EOD source (C3, `corrections_2026-12-14.md`). The text below is unchanged.

Branch `claude/cloud-20261208`, started from `claude/integration-20261208` at `2584f0f5`.
Statuses: VERIFIED, FAILED, BLOCKED, UNVERIFIED. Live trading HARD-LOCKED; nothing deployed;
no market data acquired or committed; no broker contact. No profitability claim is made anywhere here.

## Task 1: CI at the branch head

Baseline `2584f0f5` (runs triggered by `claude/integration-20261208`, same SHA as this branch's start):

| Workflow | Run | Result |
| --- | --- | --- |
| CI | 47974609228 | success |
| Terminal UI | 47974609291 | success |
| Host Migration Gate | 47974609259 | success |
| Dependency Vulnerability Advisory | 47974609226 | success |
| Product Acceptance | 47974609249 | **failure: BLOCKED (D2 / source policy)** |

**Product Acceptance diagnosis (VERIFIED from the job log, job 147168927436).** The job starts the full
stack on a clean runner and waits up to ~15 min for READY. Official history never becomes current:

```
bhav_insufficient_history      have=0
MARKET OPS BLOCKED   LONG_TERM_REFRESH · 0.7s · BHAVCOPY_NOT_READY
MARKET OPS BLOCKED   MARKET_SCAN · HISTORY_NOT_READY
```

All 538 bhavcopy sessions "completed" in 0.7 s with zero rows: every fetch is refused by E3's
`data/egress_guard.py` (F1), because `nse_web` is UNRESOLVED in `data/source_permissions.py`. The same
workflow passed on Claude's pre-merge head `90e38272` (run 47973160440: bootstrap READY in 73 s, 521
sessions downloaded from NSE by the runner) and has failed on every E3 head since the guard landed
(`fd4588bf` 47971866908, `b240900a` 47888137524, `c249f6a1` 47875536578).

This is not a code defect and the test is not wrong: the acceptance gate requires a real, current NSE
history acquired by the product, and acquiring it is exactly the automated NSE collection that the guard
now refuses until the owner decides D2. The only ways to green are owner decisions:
`QT_SOURCE_ALLOW=nse_web,nse_indices` for the CI job (D2 approval), or a licensed/permitted EOD source the
runner can use. Fabricating fixture history for the acceptance gate would violate invariant 1 and was not
done. **Product Acceptance: BLOCKED on owner (D2 / EOD source).** The other four: see the head table below.

## Task 2: keeper for the FULL-sync learning-observations store

**Change** (`product/learning_observations.py`): `_connect` now calls
`product.sqlite_runtime.keep_open(path)` (the existing mechanism used by `product/decision_freeze.py`) after
the schema is current. Nothing else changed: every writing connection is still `journal_mode=WAL`,
`synchronous=FULL`, `make_sqlite_durable` (`fullfsync` + `checkpoint_fullfsync` on macOS); claims, outbox
and two-phase apply SQL are untouched. No keeper was added to any `synchronous=NORMAL` store
(`sqlite_runtime.connect` still never keeps; pinned by a test).

**Tests** (`tests/test_learning_observations_keeper.py`, 10 cases, disposable tmp fixtures; 4 of them fail
on the old code, which shows they test the change):
- one keeper per process for the store; NORMAL stores get none;
- every writing connection is `synchronous=FULL` (2) on every call; on macOS also `fullfsync` and
  `checkpoint_fullfsync` = 1, and the keeper checkpoints behind the barrier (darwin-only cases skip on Linux);
- crash recovery: a child commits 25 events + 25 claims + 13 applies and dies with `os._exit` (no atexit,
  no keeper close, WAL never checkpointed); the reopened store has every row, `integrity_check` ok, the
  12 un-applied claims are returned by `claimed_unapplied` with their payloads;
- SIGKILL mid-workload: every claim whose call returned is present, integrity ok, and still dedupes;
- idempotency: claim / claim_payload / mark_applied / enqueue / upsert_pending_event / finish_event
  behave exactly as before, in one process and across two processes with two keepers;
- fork safety: a forked child parks the parent's keeper, writes through its own, exits without atexit;
  the parent's keeper is intact and sees the child's commit;
- counting on a fixture workload (20 settlement units = 80 calls: enqueue, claim, mark, finish):
  **checkpoints at close 80 → 0; connections opened 80 → 81 (one keeper)**; identical rows and integrity;
  the keeper's exit close does the one deferred checkpoint and leaves an empty/no WAL.

Regression: `test_sqlite_keepers`, `test_learning_exactly_once`, `test_good_wait_crash_safety`,
`test_ledger_wedges`, `test_learning_observation_dedupe`, `test_learning_durability`,
`test_overnight_review_20261121`, `test_cycle2_20261121`, `test_learning_policy_source_guard`,
`test_cycle9_review` and every test file touching the learning store / settlement all pass here.

**Fixture benchmark (this Linux container, no F_FULLFSYNC; NOT the host):** the 7 Dec settlement's write
count (1,300 events enqueued + finished, 492 observations claimed + applied = 3,584 calls):
checkpoints at close 3,584 → 0; 2.59 s → 0.87 s. The host gain (where each avoided checkpoint is an
`F_FULLFSYNC`) is **UNVERIFIED** until the owner deploys and measures. Not deployed.

Operational note: a store with a live keeper keeps a non-empty `-wal` while the desk runs (as
`decision_freeze` already does). Anything that copies the store must copy `-wal` too or use the SQLite
backup API; `product/sqlite_index_repair.py` already requires a stopped desk.

## Task 3: redundant JSON work in settlement: documented, code UNCHANGED

Design review in `docs/research/settlement_json_rewrites_design_2026-12-08.md`. Neither reduction was
provably durability-equivalent at a lower cost:

- **Audit publish as a plain append:** NOT equivalent. Under F1's out-of-order block persistence, a cut
  multi-line append can leave garbage before complete lines. The torn-tail quarantine only repairs the
  last line, so every later publish would refuse. The equivalent append-intent design needs about 4–5
  flushes per publish against the rewrite's 2.
- **One ledger rewrite instead of two:** possible with a new sidecar-intent recovery protocol. It saves
  one 43 MB write per settlement but replaces a five-checkpoint crash-tested protocol. Not worth it
  without a host profile.

Both are per-settlement constants (fixture here: 43 MB durable rewrite 0.05 s, full parse 0.22 s). The
per-event cost on 7 Dec went through `learning_observations` (task 2).

## Task 5: research-free engineering loop

### 5.1 Safari and the Zerodha web-login state cookie (master §2): fixed, VERIFIED in tests; Safari itself UNVERIFIED

**Problem.** `/api/kite/login` set `qt_kite_state` with `Secure`. Safari does not store a `Secure` cookie
from a plain-HTTP response, even on `http://127.0.0.1` (Chrome and Firefox treat loopback as trustworthy).
The callback then always failed with `state_invalid`.

**Fix** (`terminal_product_api._kite_state_cookie_secure`). `Secure` is dropped only when all of these hold:
- the request is plain HTTP to a loopback host (`localhost`, `127.0.0.0/8`, `::1`);
- no forwarded scheme or non-loopback forwarded host says a proxy sits in front;
- `QT_PUBLIC_READ_ONLY` is off.

Every other request keeps `Secure`. Plain HTTP on a LAN or a real host still fails closed. Unchanged:
`HttpOnly`, `SameSite=Lax`, the `/api/kite` path, the TTL, the single-use hashed server state, and the
constant-time compare. A loopback request never crosses a network, so `Secure` protected nothing there.

**Tests** (`tests/test_kite_web_login.py`, +14 cases):
- the 4 loopback forms are not `Secure`;
- 8 non-loopback, TLS, proxied and public cases stay `Secure`;
- a loopback forwarded host keeps the exception;
- a full `http://127.0.0.1` login → callback round trip persists the token into a temporary `.env`.

**Host checks still open:**
- Real Safari behaviour is not testable here (no WebKit in this container): **UNVERIFIED** until the
  owner logs in from Safari.
- The Kite app's registered redirect URL must use the **same host name** the desk was opened on.
  Cookies are host-scoped, not port-scoped: a login started on `localhost` and returning to `127.0.0.1`
  cannot carry the cookie.

### 5.2 Repository hygiene (master §2): scan VERIFIED clean; E3 platform files left for the owner or E3

- **Secrets:** a scan of tracked files for Telegram, OpenAI/Anthropic, AWS, GitHub and Slack token
  shapes, PEM private keys, and assigned `KITE_*`/`TELEGRAM_*`/`DEEPSEEK_*`/`UPSTOX_*` values matched
  only `tests/test_redact.py`'s fake token.
- **Market data:** no price data is tracked. The only data-like files are `data/nse_symbols_fallback.csv`
  (320 symbols and company names, no prices) and an old `models/lgb_trading_model.pkl`.
- **E3 platform artifacts** are still tracked: `.emergent/*` (job id, an agent hand-off summary, env
  variable *names*), `memory/PRD.md`, `test_reports/pytest/*.xml` (agent-pod hostnames), and the
  `backend/` scaffold. They are harmless, but not this product's. Deleting another agent's files is the
  owner's or E3's call, so they were not removed. `test_reports/` is now git-ignored so regenerated
  reports are not committed again; tracked files are untouched.
- `.gitignore` contains stray `-e ` lines and a duplicated credentials block (an `echo -e` artifact).
  Cosmetic; left as is.

### 5.3 Egress guard coverage (E3 F1): one unguarded launcher process fixed; tests added

E3 described the guard as installed by "every launcher process". `product/host_supervisor.py` starts
four Python children; three installed it. **`report_api` (uvicorn `report_api:app`, :8766) did not**,
and its `/reports` path lazily imports `data.bhavcopy_runtime.get_ohlcv`: shared data-layer code. It now
installs the guard at module top, before any other import. This is strictly more restrictive: a
refused source is a transport error that callers already treat as "data unavailable".

`tests/test_egress_guard_launchers.py` (new):
- every Python child of `host_supervisor.child_specs()` must be classified: guarded, or proven
  egress-free (none today). A new or renamed child fails the test until someone decides;
- `main()` installs the guard before dispatch; `market_ops`'s `__main__` installs it before
  `run_worker()`;
- importing `terminal_product_api_parallel` or `report_api` in a fresh interpreter leaves the guard
  installed;
- `/api/source-permissions` had no backend test. Now covered: unresolved sources are not automatable;
  `QT_SOURCE_ALLOW` overrides exactly one source; mutating methods are refused.

### Local CI emulation

`scripts/run_ci_local.sh` (12 shards, a fresh interpreter per file): 613 files, 1 failure, in
`test_sigkill_mid_workload_loses_at_most_the_call_in_flight`. That is a race in this session's own test:
the child rewrote its progress marker with `open('w')`, so the parent could read an empty file. The marker
is now written atomically (tmp file + `os.replace`) and read once. It passed 3/3 reruns. No product code
was involved.

## Host-session review (8 Dec, ~09:20 IST) and responses

1. **`3fe38063` keeper: approved on reading.** Host attribution is still pending: the passive sampler
   runs on the host 17:55–19:45 IST and will show which store dominates the 73 min. **No minutes
   saved are claimed** until then; the fixture numbers above are from this container only.
2. **`fe530716` state cookie: change requested, done.** The loopback decision used the client-written
   `Host` header, so a LAN client could send `Host: 127.0.0.1`. The connection's **peer address**
   (`request.client.host`) must now be a loopback IP as well. The forwarded-header refusals and the
   `QT_PUBLIC_READ_ONLY` refusal are kept. New tests: `Host: 127.0.0.1` from peers `192.168.1.50`,
   `203.0.113.9`, `testclient`, `localhost` (a name, not an address) or empty keeps `Secure`, and an
   IPv6 `::1` peer keeps the exception. Behind uvicorn's proxy-header handling, a local proxy that
   forwards a non-loopback `X-Forwarded-For` also keeps `Secure`, which is stricter.
3. **Deployment impact of the egress guard (including `db386c99`'s `report_api` install).** Deploying
   **any** build that installs `data/egress_guard.py` stops the desk's daily automated NSE bhavcopy
   download, because `nse_web` is UNRESOLVED: it fails closed, and the desk keeps its old data and goes
   stale. This branch only extends the guard to one more process; the integration branch already has
   it in `market_ops`, `main.py` and the API. **Deployment stays an owner decision**, after D2 or another
   EOD source is decided.

## CI at the last code head `5d178273587c89483c3cd983fa4c054ac71eea7b`

| Workflow | Run | Result |
| --- | --- | --- |
| CI (12 shards + partition audit + deterministic safety) | 47981483320 | **success** |
| Terminal UI | 47981483334 | **success** |
| Host Migration Gate | 47981483473 | **success** |
| Dependency Vulnerability Advisory | 47981483458 | **success** |
| Product Acceptance | 47981483494 | **failure: BLOCKED (D2)**. Same cause as at `2584f0f5`, from job 147191667512: `bhav_insufficient_history have=0`, `BHAVCOPY_NOT_READY` after 0.4 s. Its `macos-intel-runtime-smoke` job passed |

Every commit after `5d178273` changes documentation only.

## Stop: nothing independent remains

Items in master takeover §2, §12 and §13 that need no private data, owner decision or host are done
(above). Everything left is host-only or owner-only:
- D2, which also unblocks Product Acceptance;
- the EOD data source before any deploy;
- power on the host;
- the review relay branch;
- the vendor forms;
- the pending deploy and store-repair gates;
- the F&O outage-exit fix;
- the learning ON/OFF experiment and the trade-autopsy results (host night queue);
- host attribution of the 73-min settlement (passive sampler);
- the real-Safari login check;
- E3 platform-file pruning.

The task-3 rewrites stay documented until a host profile after the keeper is deployed shows they matter.
