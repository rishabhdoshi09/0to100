# Owner daily brief, 15 Dec 2026 (cloud; not deployed)

**Branch:** `claude/blissful-carson-nhkssk`, based on `claude/p0-canonical-20261213` at `89dd30c8`.

**Safety status:**
- live trading HARD-LOCKED;
- nothing deployed;
- no data acquired;
- no source newly permitted;
- no ledger, spec or capital touched.

## Why

On 14 Dec the owner asked for a daily report covering seven items:
1. stocks selected and reasons;
2. experimental trades taken;
3. opportunities rejected and missed;
4. net returns after costs;
5. benchmark-relative performance;
6. newly discovered hypotheses;
7. what QuantTerm learned and how it adapted.

The v5 ledger's own `daily-report` measures items 1–5 for its lanes. Items 6–7 sat in native discovery's state, and no report read it:
- the experiment registry;
- `mechanisms.json` (the posterior);
- `lord.json` (the online FDR stream);
- Scientific Memory (decay).

## What

`research/daily_brief.py` composes one brief per session from those recorded outputs.

| Item | Source (read-only) | What the brief adds |
| --- | --- | --- |
| 1 Selected and why | v5 report `today` | — |
| 2 Experimental trades | v5 report open and completed formations | which completions are new since the last readable brief |
| 3 Rejected and missed | v5 report (no prediction, no fill, refusals, overlay drops) + v5 `predictions/` + collector `outcomes/<s>/h10.json` | refusals reported once as new, then counted as earlier; each name the AVOID overlay dropped is compared on its **recorded** 10-session gross with the names added instead: `EXCLUSION_HELPED`, `DROPPED_NAME_DID_BETTER` or `UNKNOWN` (never imputed) |
| 4 Net returns | v5 report `portfolio` | a lane with no scored formation shows "no result", not the Rs 0.00 the v5 report writes |
| 5 Benchmark-relative | v5 report (vs plain 12-1 momentum, basket, beta-matched) | — |
| 6 New hypotheses | experiment registry (programmes `native-screen-v1`, `native-search-v1`, confirmatory looks). If the registry can't be read, `cycles/*.json` (screens only, and it says so) | trials since the last brief whose registry was readable |
| 7 Learned and adapted | `mechanisms.json`, `lord.json`, `engine.plan()` on the recorded state, v5 registered statuses, Scientific Memory `DECAYING` beliefs | posterior changes and the trials behind them, new LORD++ tests and discoveries, changes in the next screening order, checkpoint status changes, new decay marks |

## Rules

Each rule is pinned by a test in `tests/test_daily_brief.py`.

- **Read-only.** SQLite files are opened in `mode=ro` and never created; the registry's own `list_experiments()` creates a missing database, which is why the brief never calls it (negative control in the tests). Ledger, collector and discovery roots are never written; the brief refuses an output root inside one.
- **Missing inputs.** A missing input is `UNAVAILABLE` with its reason. If there is no v5 report for the session, the brief says which earlier report exists and does not show it as today's.
- **Differences.** Each difference is computed against the newest earlier brief in which that input was readable, so a one-day outage does not relabel old trials as new.
- **No pooling.** Lanes are separate books; they are never summed.
- **No authority, no LLM.** The brief creates no BUY and changes no status, capital or limit. There is no LLM: `research.daily_brief` was added to the P6 LLM-isolation proof (`tests/test_no_llm_native_path.py`).
- **Names stay on the host.** The brief contains stock names, so it stays on the host. Its log line and the supervisor's alert carry the location and availability only.

## How the host runs it

**By hand:**

```bash
python -m research.daily_brief --out-root <brief root> --v5-root <shadow-research-v5> \
  --collector-root <prospective-upstox> --discovery-root <native discovery state root> \
  --registry-db <that runtime's experiments.db> --memory-db <that runtime's scientific_memory.db>
```

**Every session, by the research supervisor.** Add an optional `brief` block to its `CONFIG.json`, by the usual reviewed replacement:

```json
"brief": {"code": "<checkout>", "out_root": "<brief root>", "ledger": "v5",
          "discovery_root": "...", "registry_db": "...", "memory_db": "..."}
```

The supervisor (`research/prospective/ops_supervisor.py`, step 3c) behaves as follows:
- it runs the brief once per session, only after that session's v5 daily report was written;
- it retries on failure with a WARN;
- its INFO alert carries only the location.

The supervisor validates the block before writing anything:
- the named ledger must be a reporting ledger;
- `out_root` must lie outside the collector, shadow, state and ledger roots;
- unknown keys are refused.

**Without the block, the supervisor is unchanged.** A test pins this: no command, no state key, no alert.

## Merge note for the host

- **v5 identity unchanged.** Verified in this tree against `89dd30c8`:
  - v5 `code_sha256` stays `9f458cb3…`;
  - `spec_sha256` stays `f95ef644…`;
  - v3 and v4 code identities are unchanged.

  Neither changed module is in their closures.
- **Merge after v5 activation.** The supervisor change is inert without a `brief` block, but merging after v5 activation keeps the activation steps (T0b) exactly as handed over. The activation deadline is 09:15 IST on 16 Dec.
- **Both input roots are needed.** The brief's discovery inputs must be the staging runtime's registry and Scientific Memory, the ones native discovery writes. The production runtime's databases would describe a different programme.
- **Tests.** `tests/test_daily_brief.py` has 13 tests and `tests/test_ops_supervisor.py` gained 4. I deliberately broke the module five ways, one at a time, and each was caught by a failing test:
  - comparing with the last brief rather than the last readable one;
  - imputing an unknown outcome;
  - writing Rs 0 for no result;
  - showing an older report as today's;
  - creating a missing database.
