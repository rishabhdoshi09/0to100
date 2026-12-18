# Autonomous cycle, memory study and data priorities (18 Dec 2026)

## 1. The autonomous research cycle, verified

**Controlled run (FIXTURE).** `python -m research.native_discovery.lifecycle demo` from the deployed lifecycle code
(`code-lifecycle-43616c81`) runs on a synthetic panel with isolated stores. Planted: `reversal_5` (development and
validation) and `overnight_mean_21` (development only, a trap). It took 22 s at 237 MB peak RAM. No LLM is
imported anywhere on this path (`tests/test_no_llm_native_path.py`).

| Step | What QuantTerm did on its own | Cycle stage |
| --- | --- | --- |
| 1 | Chose `intraday_mean_21` by expected yield; screened it PROMISING | generate, prioritize |
| 2 | Wrote `PR-AUTO-…-001` (write-once, LORD++ level 0.0125), tested it: **not confirmed** (IC −0.04) | preregister, test, evaluate |
| 2 | Recorded the failure; the mechanism's confirmation posterior fell 0.50 → 0.33 | learn |
| 3–7 | Re-ordered the queue by the new posteriors; screened the rest; declined to spend a look on the planted trap (same mechanism as the failure) | improved generation |
| 8 | Wrote `PR-AUTO-…-002` (level 0.0042), tested the planted `reversal_5`: **confirmed**; registered a forward lane | preregister, test, learn |
| 9–10 | Ran an expression search; then IDLE | generate |

**Real data, last 36 hours** (`native-discovery-20261214/state/actions.jsonl`):
- refused three confirmations itself (consumed validation window);
- ran a native expression search: lead `ratio(ts_std(logvol, 21), deliv)`, part-B IC −0.048 (p 8×10⁻⁶ < LORD++ 0.004);
- refused to confirm that lead on the consumed window;
- learned the 18 Dec reversal result (`LEARNED_CONFIRMATION`, M-RV-STR confirmation posterior → 0.333).

On real data the loop has not yet written its own preregistration, because every lead's only confirmation window
was spent. That is the gate working, not a fault.

**Why it went IDLE.** Three rules met at once:
1. every catalogue primitive has been screened on the development window;
2. expression searches run every 7 days (`SEARCH_EVERY_DAYS`; next ≈ 24 Dec), because each search spends a
   LORD++ test on held-apart data;
3. confirmations were possible only on the 2024-11..2025-10 window, consumed for most mechanisms, and a refusal
   excluded an idea permanently.

**How research continues beyond the queue (in place now):**
- **Registered historical windows** (`43616c81`): `confirm_sources.json` lists untouched windows; refusals now
  apply per window. The first one is the DalalOS delivery window 2017-04..2019-07, registered after the frozen
  delivery look runs (so the lifecycle cannot take that look first).
- **The weekly expression search** keeps generating leads.
- **Forward lanes** (v5, and the lifecycle's own lanes) feed decay monitoring; a decayed lane nominates a
  replacement from another mechanism family.
- **New data** (delivery, forward from today) widens what the grammar can express.

**The next lever** is another admissible window for price-volume ideas: the 2010–2013 legacy panel, once its
corporate actions are adjudicated (it is fresh for reversal, overnight and MAX; momentum is consumed by literature).

## 2. Memory study (samples every 30 s, `/Users/apple/QuantTermResearch/memory-study-20261218/samples.csv`)

| Measure (07:58–09:19, 162 samples) | Value |
| --- | --- |
| macOS memory pressure level | normal (1) in 100% of samples |
| Free RAM | 50–58% |
| Free swap | 639–1,093 MB; ≥ 1,100 MB in **0%** of samples, ≥ 700 MB in 76% |
| Correlation, free swap vs free RAM | −0.67 (they move in opposite directions) |
| Swap-out bursts > 1 MB/s | 5 samples, peak 5.1 MB/s, all with ≥ 50% RAM free and pressure normal |
| Who holds the swapped pages | idle Chrome renderer tabs (~1.9 GB swapped); QuantTerm desk ~360 MB |

**Measured job peaks (`/usr/bin/time -l`):**

| Job | Peak RSS |
| --- | --- |
| lifecycle FIXTURE demo | 237 MB |
| delivery data-quality validation (968k vendor rows) | 713 MB |
| lifecycle heavy search (observed 17 Dec) | ~1.2 GB |
| legacy confirmation looks | recorded tonight (`*.time.log`) |

**Conclusion.** On this host, free swap does not measure available memory. It stays low because macOS keeps idle
pages swapped, and it rises only when those processes exit. The 1,100 MB rule blocked every heavy job while
memory was plentiful and pressure normal.

**Candidate rule (shadow only, not active):**
- **Start** when pressure is normal AND free RAM minus 1.25 × the job's measured peak ≥ 25% of RAM AND free swap
  ≥ 500 MB (the existing kill floor) AND no other heavy job.
- **Stop** a job when free swap < 500 MB (as today), or pressure ≥ 2 for 60 s, or swap-out > 20 MB/s for 2 min.

**Validation before any change:** log both rules' decisions for at least five sessions, including real heavy runs,
and compare pressure escalations, kills and desk API latency. The owner decides.

**Runner changes made today (safeguards unchanged):**
- per-job peak RSS recorded;
- one heavy queue: the runners wait for each other, for the lifecycle, for maintenance scripts and for pytest;
- a guard kill now reaches the child process;
- research panels are read from SSD copies (no contention with the desk's USB drive);
- the memory-light panel loader is used.

## 3. Data and mechanism priorities (ranked)

Criteria: evidence prior, data permission, an untouched confirmation window, cost, and independence from the
price-only signals already tested.

| Rank | Data / mechanism | Why | Status / cost |
| --- | --- | --- | --- |
| 1 | **Delivery participation** (DalalOS) | strongest discovery lead (IC +0.035); India-specific; independent of price | backfilled 2016-12..2019-07 (4,288 credits); forward top-200 live (≤ 500/month); frozen look tonight |
| 2 | **2010–2013 legacy panel admission** | a fresh confirmation window for every price-volume lead | adjudicate corporate actions; compute only, no purchase |
| 3 | **FII/DII and F&O participant positioning** (DalalOS `/market-fii-dii-flow`, `/fii-dii/sectors`, `/fo-participant-activity`) | market- and sector-level flow, independent of stock prices; candidate exposure timing | permitted; small credit cost; needs a validation gate first |
| 4 | **Promoter pledge and shareholding changes** (DalalOS G7) | documented Indian governance-risk effect | history from Dec 2021/2022 only: forward-led; G7 needs the Upstox reference |
| 5 | **Results and announcement timing** (post-earnings drift) | classic mechanism; H-EAR-01 inconclusive for lack of clocks | needs a permitted dissemination-time source (DalalOS G11 failed; NSE automated collection not permitted) |
| 6 | Index inclusion, F&O ban entry/exit, surveillance-list changes | NSE-specific event mechanisms | blocked: need NSE releases (owner-supplied documents or a licence) |

**Not worth pursuing now:** more variants of price-only setups. The loss attribution found no selection alpha
(−0.17% vs the equal-weight basket), and the reversal confirmation failed on fresh data.
