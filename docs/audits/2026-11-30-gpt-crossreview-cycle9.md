# Codex cross-review, cycle 9: seed, shadow ledger, intelligence logs, learning layer (30 Nov 2026, night)

**What was reviewed:**
- Range `cdd88ea8..6d0aa228`, through `scripts/gpt_crossreview.sh` (frozen
  checkout, read-only sandbox).
- The scope note put deploy-critical paths first.

**What reached Codex:** only the public repository (code, synthetic tests,
docs).

**Protocol:** every claim became a test, run against 6d0aa228. **All 11
failed there**, and all were fixed.

| # | Sev | Claim | Fix |
| --- | --- | --- | --- |
| F01 | P0 | The shadow ledger scored rehearsal (ephemeral-test) outcomes as forward evidence, and trusted an outcome's own window | A rehearsal root is never evidence and never trains the learner. A scored formation needs a chained FREEZE with this hash, an on-time publication receipt, and a window equal to the collector's own next h SESSION receipts |
| F02 | P0 | Frozen versus adaptive subtracted ICs computed on different names | Paired ICs on the names both scored, with shared coverage ≥ max(10, 80% of the smaller set); the claim uses only paired values |
| F03 | P0 | Intelligence observations were stamped with the tick's start, not the response's arrival | `observed_time()` = max(tick time, validated `completed_at`) for fundamentals, news first sightings and depth (the last batch) |
| F04 | P0 | Outcome availability changed the inputs and ranks used to score a formation; the learner's training ranks were taken over outcome survivors | Scores, ranks, expected excess and quintiles come from the full as-of cross-section, with outcomes joined only to measure. Learner training ranks over the full eligible freeze |
| F05 | P0 | A caller's `data_kind="PROSPECTIVE"` made synthetic, unregistered inputs "evidence" | Generic walk-forward never emits evidence. DEVELOPMENT and PROSPECTIVE runs need registered, permitted features. Evidence is decided only by the shadow ledger |
| F06 | P1 | Seed verification checked raw responses and completeness for existence only | Every artifact is re-hashed (raw responses, master, completeness, plan); unreadable files fail |
| F07 | P1 | A literal `~` root was checked expanded but written unexpanded (inside a checkout) | Every store normalises its root once (expanded, resolved) and writes to the path it checked |
| F08 | P1 | The close check could explain any mismatch by an ex-date flag | `EX_DATE_ADJUSTED` needs a verified adjusted price from Upstox's own dated action (dividend: close − amount; bonus/split with ratio and details agreeing: close ÷ factor) within ₹0.05. Quotes must belong to the verified next session (`WRONG_SESSION` otherwise) |
| F09 | P2 | The seed cap counted calls, not wire attempts; the master preceded the guard; a resume recomputed the cap | The client's wire counter is capped per call (retries included). Guard and cutoff run before the master. Master attempts are recorded. A resume enforces the stored cap |
| F10 | P2 | The seed could publish after the 16:30 cutoff, and a tick could run during it | The seed holds the collector's tick lock. The cutoff is checked after every artifact and right after publication; a late SEED.json is quarantined |
| F11 | P2 | Upkeep could consume the time between a late freeze and the open before shadow predictions were published | Shadow predictions run immediately after the freeze loop, before reference checks, corporate actions, maturation and intelligence |

**Codex verified as correct:**
- the SEED_BOUNDARY withholding;
- 261-session retention with every row labelled BACKFILL_NOT_PROSPECTIVE;
- shadow receipt and cutoff checks.

**Consequence for the morning run:** the close check now needs Upstox's dated
action for any explained difference. It spends at most 20 extra requests on
names that differ.
