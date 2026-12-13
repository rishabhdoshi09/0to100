# P0: one canonical strategy semantics (13 Dec 2026)

**Blueprint:** PR #336, phase P0 "correctness before intelligence".

**Status:** implemented on branch `claude/p0-canonical-20261213`. It is not deployed: production keeps running the
old code until the owner decides on a deploy.

## What was wrong (verified 13 Dec, Addendum 2 of the discovery audit)

- The live paper runtime chose a hard-coded adapter by **family name** and ignored the spec's rules. Two different
  specs in one family traded identically.
- `backtest_evaluator(spec, split)` returned the same EXP-006 backtest for every candidate.
- `signals_for` returned every scanner row for any strategy.
- `generate()` always took the first k blocks of a family.
- Tests encoded the defect: they took a generated momentum spec and relabelled its family "breakout" to get breakout
  behaviour.

## What changed

| Component | Change |
| --- | --- |
| `research/strategy_studio/semantics.py` (new) | The one meaning of a spec's rules, `SEMANTICS_VERSION = 1`. Point-in-time blocks; stops and exits; entry timing; cross-sectional ranking (`rank_by`, `top_n`). Reason-coded refusals: `UNSUPPORTED_RULE`, `UNAVAILABLE_DATA`, `UNSUPPORTED_ORDER`, `STALE_HISTORY`, `HASH_MISMATCH`, `NO_ENTRY_RULES`. Signals carry `strategy_hash` (= `config_hash()`) and `semantics_version`. `legacy_family_rules()` states each retired adapter's exact calculation as explicit rules |
| `research/intelligence/strategy_runtime.py` | Family adapters retired. `signals` and `entries_for` execute the spec's own rules through the canonical semantics. `is_executable(spec)` and `verify_signal(spec, signal)` added. `Bar` gains optional `volume` (volume rules refuse without it) |
| `runtime/autonomous_loop.py` | Executability is decided by the rules. A refusal is recorded with its reason (`STRATEGY_RUNTIME_UNSUPPORTED`), never swallowed. Every signal is verified against its spec before use |
| `runtime/context_builder.py`, `registry.py`, `data/snapshot.py` | Readiness, registration and snapshot support follow the spec's rules (warm-up from `required_history`) |
| `auto_research/scheduler.py` | The in-sample backtest uses the spec's own rules. The cache key includes the semantics version, so evidence made by the retired adapters is never reused (it stays on disk) |
| `auto_research/providers.py` | First **failed closed** (`fa80d4e3`). Now replaced by the canonical per-spec evaluator on registered splits, with independent verification and canonical `signals_for`: see `p0_p1_acceptance_gaps_2026-12-13.md` (gap 1) |
| `strategy_studio/discovery.py` | `generate()` samples which blocks, instead of a fixed prefix |

## Acceptance evidence

**New tests: `tests/test_p0_canonical_strategy.py`, 24 passed** (synthetic, deterministic):

- Breakout rules and pullback rules on the same panel give different signals.
- The same rules under two family labels give identical signals.
- A rule that never fires gives zero.
- Refusals with the right reason code: unknown or ambiguous block, wrong rule syntax, delivery, fundamentals or
  sector data, no entry rules, unsupported order timing, stop or exit, stale history, another spec's or another
  version's signal.
- A wild future bar does not change an earlier decision.
- The explicit legacy breakout rules reproduce the retired adapter's entry, stop and target exactly.
- Cross-sectional ranking respects its key, `top_n` and the universe (a symbol not trading that day is excluded).
- `backtest_evaluator` no longer runs EXP-006.
- `signals_for` returns nothing even when the scanner has rows.
- Discovery produces non-prefix rule sets.
- The registry disables a spec whose rules cannot execute, with the reason.

**Affected suites under the Mac guard:** intelligence, intelligence runtime, production data, paper auto, paper
auto closeout, snapshot runtime, Kite data, Kite activation, autonomy closure, strategy studio, auto research,
growth, paper autonomy, autonomy enhancements, autonomy. **All 16 files pass.**

Test changes:
- Specs built by relabelling a family now state that family's legacy rules explicitly. Families with no adapter
  get an undefined rule, so "unsupported" tests keep their meaning.
- Two assertions on renamed labels were updated: the exit policy is now named by its rules (`atr_stop+atr_target`),
  and the registry reason is now "rules not executable: …".

**Defect detection:** the new tests were run against the pre-P0 runtime, providers and discovery code (see the
commit message).

## Prior evidence from the defective paths (reconciled; nothing deleted)

A read-only scan of production found **34 grammar-generated strategies (STR-…)** in paper evaluation:
- 1,504 `SIGNAL_GENERATED` events from family adapters;
- 68 evidence cards and 68 allocation decisions built on that in-sample evidence;
- dated 14 Aug – 2 Sep 2026;
- plus 3 in-sample cache entries.

None became a paper position; the paper book's only trade is the scanner's (`QT_RECO_ENSEMBLE`).

A private manifest (`QuantTermResearch/p0-quarantine-20261213/manifest.json`) lists every record ID with its
reason, hashed against the exact production files.

Under P0 these records cannot be reused:
- the cache key now requires `sem1`;
- signals without `semantics_version` cannot pass `verify_signal`;
- each STR strategy now executes its own rules, and those needing sector, context or fundamental data are refused.

`signals_for` was never reachable in the canonical stack (`start_worker=False`). `backtest_evaluator` produced no
production evidence (`auto_research/knowledge.json` and `experiments.db` are empty).

## Acceptance gaps closed after review

The independent review of `fa80d4e3` and `e918d005` named five gaps. Their closure is in
`p0_p1_acceptance_gaps_2026-12-13.md`:
- the canonical evaluator, verifier and `signals_for`;
- the settled-hypothesis gate;
- write-once historical verdicts;
- the semantics-epoch guard on persisted state and forward evidence;
- CI.

## Not in P0 (assigned to P1 by Addendum 3)

Explicit information states for missing values (`cs_rank` / `matrix()` neutral fill).

## Deployment

Not deployed. Until a deploy, production keeps evaluating the 34 STR strategies with the retired adapters (their
allocation is 0, so no positions result). Deploying is the owner's decision.
