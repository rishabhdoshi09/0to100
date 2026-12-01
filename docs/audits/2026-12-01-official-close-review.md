# Independent review: official-close exit (1 Dec 2026)

**Scope:** commit 83081e07 (parent b5444d04): the Upstox collector's outcomes
exit at the exchange's official close, captured the next session.

**Reviewer:** a fresh agent with no part in writing the change. Codex was
unavailable (usage limit until 4 Dec). The reviewer read the code, ran tests on
a `git archive` copy, and proved findings with failing tests and mutations. It
made no network calls and read no real data.

## Findings and resolution

| # | Severity | Finding | Proof | Resolution |
| --- | --- | --- | --- | --- |
| 1 | MEDIUM | The new tests did not prove the main claims: falling back to the last-trade close (M1), replacing the ENTRY session's close (M2) and removing verify's re-derivation (M3) all left the tests green | Three mutations, all tests passing | New tests fail under each mutation: <br>• an UNAVAILABLE receipt settles the outcome `UNRESOLVED_OFFICIAL_CLOSE` with no rows <br>• an implausible value gives an UNRESOLVED row <br>• an h=5 exit at the last window session's official close <br>• tampering a receipt that no outcome binds is caught by re-derivation alone |
| 2 | MEDIUM | The ex-date guard needed a corporate-action list showing an ex-date on the exit's NEXT session. Coverage only required a list fetched by the exit day, so a 09:35 tick could mature the outcome first | Probe: the adjusted base used as the exit, outcome about 1.9 pp wrong | Coverage now has to reach the exit's next session (`through = exit_next`). Test: under production cadence, with lists that show an action only from its ex-date, the 09:35 tick waits, and after the evening fetch the row is `UNRESOLVED_EXIT_EX_DATE_NEXT` |
| 3 | MEDIUM | Session dating uses the v3 full quote's `ohlc.ts`, which had not been measured on a real response. Without it, every capture fails safe and stays UNRESOLVED | Probe | Upstox's v3 documentation example has `ohlc.ts`. The A3 run on 1 Dec measures it on about 2,640 real quotes before deployment (see the pilot document) |
| 4 | LOW | "Intermediate closes cancel" is exact for share factors, but with a cash dividend inside the window the yield is taken on that day's last-trade close | Direct `daily_returns` probe: −1.99e-4 for a ₹5 dividend | Kept exit-only. Using official closes on every day would import adjusted bases on ex-dates, a first-order error. The code comment now states the second-order effect |
| 5 | LOW | verify raised `zlib.error` on a corrupt gzip body instead of reporting it (the seed `rehash` helper too) | Probe | `zlib.error` is reported in both places. Test added |
| 6 | LOW | The session check cannot rule out an unlisted special session between the stored session and the next | Code reading | Each receipt now records the reference index's previous close minus the stored evening index close (`reference_prev_close_minus_evening`). The A3 run measures it. It becomes a gate once it is measured stable |
| 7a | LOW | A root initialised by older code would silently switch exit semantics | Code reading | `official_protocol(store)`: only roots whose frozen CONFIG declares `exit_close` capture or use official closes. Older roots keep the last-trade exit, labelled in the outcome. Test added |
| 7b | LOW | Write-once at the first tick after 09:20 lost names not yet traded that morning | Code reading | One morning attempt is written only if every returned name is already dated the next session. Otherwise the capture is retried after 15:45, when the day's dated set is final, with at most 4 attempts per session. Undated names stay UNRESOLVED. Test added |

## Checked and correct (reviewer)

- **Capture windows and timing:**
  - capture windows never overlap;
  - UNAVAILABLE is written only after the window closes;
  - holidays and weekends come from the verified calendar;
  - a missing next session means "wait".
- **Ex-date arithmetic:** an ex-date on the exit session itself is correct.
- **Ex-date frames:**
  - the frames are typed;
  - an empty frame is safe;
  - `exit_next=None` matches nothing.
- **verify:** it skips UNAVAILABLE receipts and older outcomes without a
  binding.
- **Arithmetic:** no division by zero; float round-trips are exact.

## After A3 (1 Dec 09:16, real data)

- **Finding 3 resolved:** real v3 full quotes carry `ohlc.ts`, dated IST
  midnight of the quote's session. 14 of 2,998 had not rolled to 1 Dec and are
  refused.
- **Listing timeliness:** whether Upstox lists an action by its ex-date could
  not be measured within budget. Rather than assume it, maturity now waits for
  lists fetched 3 sessions after the exit's next session, and
  `ca_listing_lag` / `ca-lag` reports actions first listed after their ex-date.
  The monitoring of the first five sessions reads it.
