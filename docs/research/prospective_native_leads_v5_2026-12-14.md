# Pre-registration: prospective experimental lanes for the four native-discovery leads (spec v5, 14 Dec 2026)

**Owner directive (14 Dec):** register prospective experimental paper lanes for MAX, overnight drift, delivery
participation and short-term reversal, subject to validated data availability. Use the existing shadow
infrastructure. Compare each lane independently against plain 12-1 momentum and exposure-matched benchmarks,
with realistic costs. Freeze definitions and criteria before any new outcome. Report daily operations without
treating interim performance as confirmation.

**Frozen in this commit, before any outcome of a predicted session exists.** The first predictable session is
**2026-12-15**; its first 10-session outcome cannot mature before about 29 Dec.

| Item | Value |
| --- | --- |
| Module | `research/prospective/shadow_research_v5.py` (a separate ledger root; never pooled with v3 or v4) |
| Spec SHA-256 | `f95ef6445d326b5a0b4079f2005fc144f12fc82c0e9fc3e5df48fa313a69c2c3` |
| Code identity | SHA-256 over the module's full import closure, recorded in the ledger's `SPEC.json` from the frozen host checkout at the first on-time prediction |
| Definitions | `research/native_discovery/primitives.py`, the bytes frozen for discovery (`be889f08…`), with each primitive's engine definition hash |
| Tests | `tests/test_shadow_research_v5.py` (13), including an end-to-end run on the collector's own store pipeline |

## Lanes

| Lane | Primitive | Discovery (development window only) | Role | Data availability (validated) |
| --- | --- | --- | --- | --- |
| N1 | `max5_of_21` | IC −0.046 (se 0.010), LORD++ pass | AVOID (score = −MAX) | OHLC on Upstox: **available** |
| N2 | `overnight_mean_21` | IC −0.033 (se 0.008), LORD++ pass | AVOID (score = −overnight) | OHLC on Upstox: **available** |
| N3 | `delivery_z_60` | IC +0.035 (se 0.005), LORD++ pass | LONG | **DATA_UNAVAILABLE** (see below) |
| N4 | `reversal_5` | IC +0.027 (se 0.009), LORD++ pass | LONG | OHLC on Upstox: **available** |

**Why N3 has no data.** The permitted prospective series (Upstox) has no delivery data; the collector removed it
from its feature set. Automated NSE collection is not permitted: D2 covers held-archive research only
(`corrections_2026-12-14.md` C3). N3's definition is frozen, and it records `DATA_UNAVAILABLE` every session.
It can be tested only under a new, separately registered spec on a validated, permitted delivery source. Nothing
is imputed.

**Prior use (disclosed).**
- The 27–28 Nov Gauntlet programmes looked at variants of reversal, delivery and overnight on 2024-08..2025-10.
  Their validation windows are consumed, which is why these lanes are prospective.
- MAX has a separate frozen historical validation (PR-2026-12-14-MAX5-VALIDATION). This lane is independent of
  it, and the two are never pooled.

## The executable rule, identical for every lane and every comparison book

1. Formed from session t's close and published before 09:15 IST of t+1 (the supervisor's on-time view; a late
   prediction is never scored).
2. Bought at the t+1 open in equal ₹10k slots, using the collector's bar-simulated fills. `NO_ENTRY` means no
   fill and is counted.
3. Held to the official close of the 10th window session. No stops.
4. Costs: 45.6 bp per round trip (₹10k statutory charges and DP floor, plus 4 bp slippage a side).
5. A book name with no usable outcome takes the formation's worst gross.
6. Universe: the collector's eligible names (₹10 crore median turnover). Discovery used ₹1 crore, a disclosed
   difference.
7. Formations are non-overlapping, with v3's admissibility rules: chained freeze, on-time receipt, verified
   window.

## Comparisons, per lane and never pooled

| Measure | Definition |
| --- | --- |
| vs plain 12-1 momentum (B1) | Lane top 5 gross minus the top 5 by `mom_12_1`. A net difference, because both books pay one round trip |
| Exposure-matched net excess | book gross − cost − beta_book × basket gross (`beta_60`) |
| Equal-weight net excess | book gross − cost − eligible-basket gross |
| Rank IC | Spearman(signed score, outcome gross) |
| Incremental IC | The same, after removing the score's linear dependence on the momentum rank (value beyond 12-1) |
| Overlay (AVOID lanes) | Top 5 by momentum outside the signed score's worst quintile, paired against plain B1. Dropped names are tracked against their replacements: missed winners vs correct exclusions |

## Decision rule (frozen)

**When decisions happen.** Only when scored formations reach a checkpoint: 12, 24, 36 or 48 (about 6 to 24
months), each look on exactly its first *n* formations. Each look uses a two-sided 2.5% stationary-bootstrap
interval: one-sided 1.25%, Bonferroni over four looks.

**REJECTED** at a checkpoint if either upper bound is below zero:
- the primary statistic (LONG: paired vs B1; AVOID: overlay paired vs B1);
- the mean rank IC.

**PASSED_FOR_OWNER_REVIEW** at 24 or more formations if all of these lower bounds are above zero:
- the primary statistic;
- the mean incremental IC;
- for LONG lanes, the exposure-matched net excess.

A pass recommends an owner-approved paper trial. **It creates no BUY, never enters validated recommendations,
and never changes capital or limits.**

**Between checkpoints:** COLLECTING before 12 formations, HELD_AT_n afterwards. **INCONCLUSIVE (closed)** after
48 formations with neither.

**Power, stated honestly.** At discovery-sized effects, a long-only top-5 book may well end INCONCLUSIVE. That is
a valid result, not a failure of the method.

## Daily operations (interim, never confirmation)

`python -m research.prospective.shadow_research_v5 daily-report --collector-root … --out-root …` writes
`reports/<date>.json` in the ledger root (private, host only). Per lane, it reports:
- today's prediction status, eligible and scored names, book size, and the avoided count;
- next-open simulated fills for the last five predictions (filled / `NO_ENTRY`);
- scored formations and skips by reason;
- compounded net equity and maximum drawdown for the lane book, plain momentum and the overlay;
- interim mean paired difference, rank IC and incremental IC;
- per formation, dropped-vs-replacement outcomes.

Every report is labelled *"OPERATIONAL INTERIM RESULTS - not statistical confirmation"*. The status it shows is
the registered one, which moves only at checkpoints.

## Learning (native, no LLM)

`learn --discovery-root <native discovery state>` feeds each checkpoint verdict back to native discovery:
- the mechanism's Beta posterior (`native_discovery.learning`), once per lane and verdict;
- a Scientific Memory record, belief or negative.

Interim statuses teach nothing and are never recorded. The posterior then orders the engine's next cycle (value
of information), so QuantTerm's own prospective results steer what it tests next. `tests/test_no_llm_native_path.py`
now covers v3, v4, v5 and the research supervisor.

## Activation (host; needs the owner's word, as v4 did: "approve research v5")

Nothing runs until a frozen checkout is added to the research supervisor as an extra ledger:

```bash
V5=/Users/apple/QuantTermResearch/code-research-v5-<sha>; git -C /Users/apple/0to100 worktree add --detach $V5 <sha>
(cd $V5 && PYTHONPATH=$V5 $PY -c "from research.prospective import shadow_research_v5 as V; print(V.code_sha256(), V.spec_sha256())")
# add to the supervisor's extra ledgers (as v4):
#   {"name": "v5", "module": "research.prospective.shadow_research_v5",
#    "root": "/Users/apple/QuantTermResearch/shadow-research-v5", "code": "$V5", "store_arg": true,
#    "expected": {"git_head": "<sha>", "code_sha256": "<printed>", "spec_sha256": "f95ef644…"}}
# evening, after the collector's freeze: daily operations
(cd $V5 && PYTHONPATH=$V5 $PY -m research.prospective.shadow_research_v5 daily-report \
   --collector-root /Users/apple/QuantTermResearch/prospective-upstox --out-root /Users/apple/QuantTermResearch/shadow-research-v5)
```

**Sessions before activation are not predicted.** They are lost forward data, not backfilled. Activation adds no
broker access, capital, limit or desk change; live trading stays LOCKED.
