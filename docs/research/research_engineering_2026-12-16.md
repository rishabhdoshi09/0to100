# Research engineering, 16 Dec 2026: verified lifecycle, data audit, re-pin preparation

Scope, per the owner directive of 16 Dec:
- Preserve MAX's frozen protocol and continue prospective validation.
- Close the remaining lifecycle gaps.
- Audit DalalOS.
- Measure whether learning helps.
- Prepare the collector re-pin.
- Resolve source-permission inconsistencies without widening them.

Live trading stays locked. Holdouts, frozen experiments and approval boundaries are unchanged.

## 1. v5 lanes feed decay monitoring (MAX)

Verifying this found **three defects**, each fixed with a regression test (commit `7479508f`).

| Defect | Consequence if left | Fix |
| --- | --- | --- |
| Decay compared the **signed** forward IC (v5 and the auto ledger score sign × primitive) with the **raw** confirmed IC | A persisting AVOID finding (MAX: sign −1, IC −0.061) would have been declared decayed | Expected effect = sign × confirmed IC |
| A decay wrote a **new** belief instead of marking the confirmed one | The confirmed belief would never show DECAYING | The lane stores the exact belief (statement and signal) that `confirm.py` wrote |
| A finding v5 already forward-tests had **no** decay monitoring | MAX unmonitored | Write-once **linked lane**; observations come from that ledger's own frozen `evaluate` (subprocess, read-only) |

**Host verification (16 Dec, 08:13 IST).** The provider ran v5's frozen checkout `evaluate` in about 14 s and
returned **0 observations**, which is correct.
- N1 (MAX): its 15 Dec formation was FEATURES_UNAVAILABLE.
- N2: immature.

MAX's first forward rank IC needs N1 to predict, which takes 21 consecutive collected sessions, and that formation to
mature (10 more). That means **mid-February 2027 at the earliest**, and later if the host misses a session.

## 2. Expression-search leads: autonomous confirmation with strict safeguards

- **Identity.** The exact parse round trip to the registered signature and definition hash. A malformed lead is
  refused before anything is written.
- **Distinctness.** Measured on **development data only** (no outcomes): the search's own mean daily rank
  correlation. |ρ| ≥ 0.7 with an idea already looked at on this window means deferred, recorded once.
- **Variants.** |ρ| ≥ 0.3 with a primitive makes the expression a variant of that mechanism. Its consumed looks then
  refuse it at the gate (consumed periods; the reserved holdout always refused).
- **Multiplicity.** The **same** LORD++ confirmation stream as primitives. `search.py` joins the frozen-definition
  hashes. Verdicts teach an `X-GP` family posterior.
- **A defect found:** the distinctness mask was empty (`PR.eligible` returns long pairs), so every correlation was
  None. Every expression would have looked distinct and unrelated. Fixed, with measured examples on the FIXTURE:

| Expression | Largest correlation with a primitive |
| --- | --- |
| `ts_mean(ret, 5)` | ρ = −0.999 with `reversal_5`: a near-duplicate |
| `delta(ret, 5)` | ρ = −0.42 with `reversal_5`: a variant |
| `zprior(logvol, 21)` | ρ = 0.98 with `volume_shock_50`: a variant |
| `ts_std(logvol, 21)` | max ρ 0.05: distinct |

## 3. DalalOS audit (Pro since 13 Dec)

**Terms and limits.**
- **Plan:** ₹699/month for 20,000 REST credits a month, 120 requests a minute and 10 years of history.
- **Licence:** private research and internal tools only. No redistribution or public display; never ground truth
  for a competing dataset.
- **Registry:** `dalalos_api` PERMITTED, host `mcp.dalalos.in`. The validation clients use exactly that host.
- **Spend:** December, all ledgers: 273 credits over 1,072 requests.
- **Integration:** gate harnesses and private raw stores only. No DalalOS data enters any running process, store or
  collector. The `dalalos-store` of the integration plan was never built.

| Dataset | History served | Gate | Status | Usable for |
| --- | --- | --- | --- | --- |
| Security history, any series | 2016+, incl. later-delisted | G4 | **PASS** (OHLCV 2,010/2,010; delisted 1,084/1,084) | BE/BZ gap fill (owner's store-repair decision) |
| Delivery fields in security history | 2016+ | **G4-D (new, 16 Dec)** | **PASS**: 2,314 EQ sessions, 97 symbols; qty exact 100%, pct ±0.01 100%, coverage 100% | A *separately registered* prospective delivery experiment (§3a) |
| Corporate actions | 2017+, from the current ISIN | G3 | FAIL 97.5% | not admitted |
| Identity history | mostly current ISIN | G12 | FAIL 71% | not admitted |
| Price-band hits | effectively Aug 2024+, touch-based | G5 | FAIL | not admitted |
| Results/announcement clocks | sparse before 2026 | G11 | FAIL 9% | not admitted |
| Fundamentals (versioned) | backfilled from Sep 2026; delisted 0/40 | V2/V3 | UNSUITABLE (single-source UNRELIABLE) | current values only, never history |
| Shareholding (Dec 2021+), pledge (Dec 2022+) | | G7 | pending (Upstox reference, trading day) | ownership features, short history |
| Daily market cap | Mar 2024+, no delisted | G13 | pending | forward size feature |
| Index events | Feb 2022+ | G6 | BLOCKED (needs NSE Indices releases) | quarantined |
| F&O ban list | current only | G8 | BLOCKED (needs NSE ban lists) | quarantined |
| Insider trades | | G10 | BLOCKED (needs an owner sample) | quarantined |
| Bulk/block deals | BSE ~2024+ | G9 | descriptive only (no second source) | descriptive |
| Calls, guidance, BRSR text | | n/a | not admitted (no LLM; no validated extraction) | metadata only |

**What DalalOS can add to historical research: very little beyond the held data.** Its one passing history
(security history) transcribes the same NSE archives we hold, and those are already survivorship-free for 2019–2025.
Fundamentals, ownership and corporate-event history either fail or are too short or blocked. No historical
fundamental or ownership factor can be admitted.

### 3a. Prospective delivery experiment: feasible on a reduced universe, owner decision

- **Permitted** (registry) and **validated** (G4-D PASS).
- **Published by the next morning:** a probe at 08:28 IST on 16 Dec found 15 Dec and 14 Dec present. That is an
  upper bound of about 14.5 h from one probe, not a measured distribution.
- **Cost:** the probe was charged **1 credit per symbol call**. (V4's ledger had recorded 0 for the same endpoint,
  so the count is reconciled conservatively.) Daily full-universe collection (~737 names) would cost about 15,500
  credits a month, over budget. The **200 most liquid names cost about 4,200 a month**.
- **Registration path, not taken:** a new frozen spec (v6, lane `delivery_z_60` from DalalOS `deliv_pct`, first
  session after activation) plus a daily acquisition job. v5's N3 stays `DATA_UNAVAILABLE`, with its frozen source
  specification untouched. A new daily acquisition stream is an owner decision.

## 4. Does learning make research cheaper? (simulation of the real rule; FIXTURE)

2,000 identical simulated worlds, budget 30. The real `Learner` and value of information, versus the same priors
never updated, versus random order:

| Comparison | Extra true confirmations per budget (95% CI) | False confirmations | Worlds better / worse |
| --- | --- | --- | --- |
| vs fixed priors (prior noise 0.15) | **+0.135** (0.11–0.16), +3.3% | −0.007 | 353 / 127 |
| vs fixed priors (noise 0.35) | **+0.29** (0.26–0.32), +8% | −0.006 | 525 / 90 |
| vs random order | +1.55 (1.49–1.61), +58% | −0.040 | 1,445 / 18 |

**Negative evidence:**
- Learning reaches the *first* true finding slightly **later** (6.7 vs 6.3 steps).
- Every policy wastes about 3 confirmations per budget.
- Most of the efficiency comes from good priors.

**On real data so far, learning has changed nothing selectable.** MAX's confirmation moved its mechanism's P(confirm)
from 0.50 to 0.67, but every remaining real lead is refused by the gate (consumed windows), so no selection depended
on it yet.

## 5. Collector re-pin: prepared, not executed

**Target:** `1986af34` on `claude/collector-hotfix-20261216`. It is the live `9a17262b` plus only the TLS-EOF
exception-chain fix and its tests. `upstox_collector.py`, `shadow_upstox.py` and `shadow.py` are byte-identical; the
shadow v1 frozen-bytes test passes. The alternative, `9f97cf99`, would change about 70 files in the collector's
537-file import closure, including the egress guard.

**Evidence:**
- **Local tests:** transport 15/15, frozen bytes 2/2, collector suite 54/54, atomic writers 8/8.
- **Exact-SHA CI:** all five workflows that exist on this base are green (CI 49705420068, Product Acceptance
  49705419836, Terminal UI 49705419969, Host Migration 49705419858, Dependency Advisory 49705420041). The
  FinTel and real-data workflows postdate `9a17262b`.
- **`verify`** on the real root with the hotfix code: ok, chain 11.
- **Offline tick** on a non-temp copy, with the network blocked: rc 0, no errors, and `verify` ok afterwards.

**Kit** in `QuantTermResearch/jobs/collector-repin-1986af34/`:
- `repin.sh`: refuses during a tick; checks the store before; backs up the store and plist (tar + SHA-256); swaps
  PYTHONPATH and WorkingDirectory only; checks the store after the first tick.
- `rollback.sh <TS>`: restores the plist; the data is untouched.

**Needs:** the owner's words "re-pin collector". The 2027 calendar stays a separate, independently tracked change
(scheduled check on 22 Dec).

## 6. `perf-20261208/rt`: verified disposable, deleted

It held a 4.0 GB rsync copy of the desk runtime's `logs/` (12,047 files).
- 12,045 files exist in the production source.
- The 2 copy-only files were SQLite sidecars from the benchmark's own opens.
- The 4 files written after the profiler change were benchmark writes.
- The benchmark's results (`profile_out/`, `run.log`) were kept.

Deleting it took free disk from 4.1 to 8.1 GB. The internal disk had reached 96.3% used because swap files share
the APFS container. The nightly perf step now refuses to re-copy below 9 GB free.

## 7. Source permissions: running reality versus the registry (nothing widened)

| Running component | Automated egress | Registry | State |
| --- | --- | --- | --- |
| Upstox collector | Upstox API and assets | PERMITTED | consistent |
| Research supervisor | Telegram; Upstox probe | PERMITTED | consistent |
| Lifecycle worker, v3–v5 and auto ledgers | none | — | consistent |
| NSE prospective collector | NSE archives and APIs | `nse_web` UNRESOLVED | **stopped** 15 Dec; **persistently disabled** 16 Dec (`launchctl disable`) |
| Expired one-shot jobs, Nov soak probe | various | — | persistently disabled (they would have re-armed at login) |
| Desk (production `472d331c`, no egress guard) | NSE bhavcopy; yfinance and Google Finance fallbacks; Business Standard RSS; DeepSeek (owner-facing) | UNRESOLVED / UNRESOLVED / PROHIBITED / PERMITTED | **inconsistent.** Resolving it needs the owner's EOD-source decision and a deploy of the guarded line (approval boundaries) |

## 8. The unattended lifecycle, end to end (controlled)

`tests/test_native_lifecycle_e2e.py` runs the following with nothing chosen by hand:
1. A simulated power cut stops the first automatic confirmation, and a restart resumes it with disclosure.
2. One lead is rejected and one confirmed.
3. A forward lane is registered for the confirmed finding.
4. The **real** auto ledger predicts that lane on freezes committed after registration and measures it on
   admissible, matured formations, which were built to deteriorate.
5. CUSUM decay marks the confirmed belief DECAYING.
6. A cross-family replacement is nominated and investigated first.
7. A restart repeats nothing.

## 9. Operating constraint found

Heavy research requires free swap ≥ 1,100 MB (the owner's rule). On this Mac, free swap has stayed at 500–900 MB
since activation, with memory pressure normal and about 64% of memory free. So **the lifecycle has deferred every
heavy step** (about 30 times): no discovery or confirmation has run unattended yet. It will run after free swap
recovers (for example, after a restart or with Chrome closed overnight), or under a different rule if the owner
chooses one, such as a memory-pressure-based rule like the runner's approved low-swap exception.
