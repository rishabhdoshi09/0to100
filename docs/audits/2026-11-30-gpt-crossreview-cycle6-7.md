# Independent GPT cross-review, cycles 6–7 (30 Nov 2026)

**How it was run.**
- Range: `8f77d04c..9ae3ff08`, via `scripts/gpt_crossreview.sh`.
- Setup: a frozen detached checkout, a read-only sandbox, and no secrets.
- Scope: the Upstox client and history store, the source-permission registry,
  experiment selection, the shadow ledger, `pit_facts`, and the two route
  documents.
- GPT is a reviewer, not an approver.

**How the findings were handled.**
- Every finding was turned into a deterministic test.
- Each test was run against the reviewed code: the base `62472297`, with this
  review's tests copied in. The client fake was relaxed so that the base fails
  only on the defect itself.
- **All 13 reproduced. All 13 are fixed.** Each main reproducer failed on the
  base for the reason the finding gives (failure lines are below).
- 32 tests were added. All of them fail on the base and pass on the fix, and
  every pre-existing test in those files passes on both.

| ID | Finding | Base failure | Fix | Effect on results already produced |
| --- | --- | --- | --- | --- |
| QT-01 | A shadow prediction computed at 09:14 IST and published at 09:16 was scored | formation scored (`[...] == []`) | A write-once receipt per prediction, bound to its SHA-256, with the time read **after** the link. The prediction is admissible only if `published_at` is before the open. No receipt, or a mismatched one, means `publication_unverified` | None: no shadow ledger exists yet |
| QT-02 | Formations with zero scored names, or fixed baselines alone, unlocked `learning_claim_allowed` | `True is False` | Only scoreable formations (B1 and B2 both scored) count toward the sample. The claim is never granted by this ledger (`NO_LEARNER_REGISTERED`). Coverage counts are kept | None |
| QT-03 | A 200 with no `candles` array became `EMPTY` and was never retried | `['EMPTY'] == ['ERROR']` | `EMPTY` only for an explicit, well-formed empty array. A missing array or unusable rows is a retryable `ERROR`, with the raw body and provenance kept | None: no Upstox request has been made (no token) |
| QT-04 | Requests followed redirects past the allowlist and the limiter | `allow_redirects` was not `False` | `allow_redirects=False` on both request paths, and a 3xx is `REDIRECT_REFUSED`. Path fields (key, unit, interval, dates, exchange, ISIN, kind) are validated before the path is built. The prepared URL is re-checked: https, exact host, decoded path | None |
| QT-05 | An `errorCode` echoing the token reached `health()`, the console and the manifest | marker found in the `health()` JSON | Only codes shaped like `UDAPI100011` that contain no token are exported, anything else becomes `UNRECOGNISED_ERROR_CODE`. Provenance parameters and refusal text are redacted | None |
| QT-06 | The collector's own PIT XML host (`nsearchives.nseindia.in`) was `unknown`, so `QT_SOURCE_ALLOW=nse_web` could not release it | `(False,'unknown')` | The host is registered under `nse_web` (still paused by default). The XML receipt keeps the exact `SOURCE_PERMISSION_*` reason | None: collection is paused, and the insider log is off unless `QT_COLLECTOR_PIT_LOG=1` |
| QT-07 | `rank()` and `assess()` with no permission set treated permission as established | `CANDIDATE` | With no explicit set, the registry decides. Absent permission evidence is `BLOCKED_PERMISSION` | None: no proposal was ranked with the default |
| QT-08 | A present-but-unreadable `ExceptionalItemsBeforeTax` let post-exceptional PBT stand in as E | `15.0 is None` | The parser records `unreadable_fields` for the selected period (additive, so `facts` and `PARSER_VERSION` are unchanged). `earnings_measure` withholds the fallback when the line is unreadable (`EXCEPTIONAL_LINE_UNREADABLE`), and for records without presence evidence (`PRESENCE_NOT_RECORDED`) | None: H-SUE-01 is a draft and has not run |
| QT-09 | Assembly ignored open interest; conflicting held bhavcopy files resolved silently; float tolerance gave a 100% match *and* "adjusted" | no conflict / did not raise / `True is False` | Overlaps compare every retained field, `oi` included. A content-date conflict raises `BhavConflict`, which the pilot reports. One integer-paise predicate decides both match share and mismatch | None |
| QT-10 | The 429 circuit never reset; `Retry-After: 120` was cut to 60 s | `circuit open` after 3600 s / `[60.0] == [120.0]` | A monotonic cooldown deadline (≥ the longest window), then one probe; a 429 on the probe reopens it. `Retry-After` is honoured in full, and above 300 s it opens the circuit instead of blocking. Pacing and the circuit live on a limiter shared per process | None |
| QT-11 | A mapping-shaped `errors` envelope raised `KeyError` | `KeyError: 0` | A typed `UpstoxError` with `MALFORMED_ERROR_ENVELOPE` | None |
| QT-12 | A plain directory at `/Volumes/Expansion` satisfied the bulk guard, and `Store()` created directories first | did not raise | Bulk needs `allow_bulk` **and** a real mount point on its own device, with the destination on that device. `Store()` creates nothing until a write | None |
| QT-13 | F1 said "Allowed: continued private analysis"; the Upstox doc said "back to 2000 for every ISIN" | strings present | F1 now marks continued use as **unresolved** pending D2. Upstox "January 2000" is the documented endpoint boundary; coverage is reported per instrument | Wording only |

**Found outside the review: CI was red on the pushed head `62472297`.** Two
repository guards failed on the Upstox code. They are fixed in this commit,
each with a test:
- `test_atomic_writers`: `Store.put_raw` used a fixed `.tmp` name. It now uses
  `core.atomic_io.atomic_write_bytes`, and the pilot report is written
  atomically too.
- `test_runtime_root_isolation`: the pilot CLI built its `--bhav` default from
  `__file__`.
  - The default is now resolved lazily through `core.runtime_paths`.
  - The pilot stops before any request when the directory holds no CSV, so it
    can't spend requests with nothing to validate against.
  - The documented command passes `--bhav` explicitly. In the main checkout, the
    runtime pointer leads to the ejected external runtime.

**Verified correct by the reviewer:**
- GET-only requests to a fixed HTTPS base;
- the limiter's caps of 40/s, 400/min and 1,600/30 min;
- gap-free planning;
- `ERROR` stays retryable;
- the bhavcopy header and value parsing;
- the archive branch's redirect refusal;
- the power formula;
- verdict order;
- `quality_grade`.

**Tests added (32)** in:
- `test_upstox_client.py`
- `test_upstox_history.py`
- `test_prospective_shadow.py`
- `test_source_permissions.py`
- `test_experiment_selection.py`
- `test_research_pit_facts.py`
- `test_prospective_eod.py`

One more test covers the pilot's no-bhavcopy stop.

**Local runs.** The run was guarded: PATH stubs for the host tools, blank
credentials, one interpreter per file, and a memory watchdog. These files pass:
- the 7 files above;
- `test_atomic_writers`, `test_runtime_root_isolation`;
- the XBRL and PIT dependents: `test_phase_a_xbrl`, `test_fundamentals_truth`,
  `test_pit_xbrl_v3`, `test_phase6_pit_warehouse`,
  `test_pit_backfill_resource_cleanup`, `test_card_fundamentals_acquisition`,
  `test_historical_replay_truth`, `test_thesis_consistency`.

**Not changed:**
- production stays suspended;
- no Upstox request was made;
- no predictive look was spent;
- no money limit was touched;
- live trading stays locked.
