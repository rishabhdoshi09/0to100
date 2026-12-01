# In-tick shadow ledger: code-identity migration proposal (2 Dec 2026)

**Status: proposal.** The existing v1 series is not modified.

## The defect

The in-tick shadow ledger (`research/prospective/shadow_upstox.py`, spec
`60e6ddcc…`, registered 1 Dec in `/Users/apple/QuantTermResearch/shadow-upstox`,
run inside the deployed collector `34ebdbb1`) records its identity narrowly:

- **Registration** (`SPEC.json`) stores the spec hash only, with no code hash.
- **Each prediction** stores `code_sha256` = the hash of `shadow_upstox.py` alone.
- **`run` checks the spec only**, so a changed `shadow.py` (ranking helpers,
  publication rules), a changed feature builder in the collector, or a changed
  numerical library would change v1's predictions **under the same identity,
  silently**.

This is the class of defect fixed in the research ledger at 67413c82 (closure
identity). The deployed and development bytes of `shadow_upstox.py` and
`shadow.py` are still identical (checked 2 Dec).

## Protection already in place (2 Dec, `tests/test_shadow_v1_frozen_bytes.py`)

The development branch pins `shadow_upstox.py` and `shadow.py` to the deployed
bytes, and v1's spec to `60e6ddcc…`. Any commit that changes them fails CI, so
no collector redeploy (for example the transport-diagnostics one) can alter v1
by accident. The freeze builder's own version is in every freeze (`code` = the
collector SHA), so v1 evaluation can be split by collector version if a
redeploy ever changes the features.

## Proposal: v2 as a separately versioned, out-of-tick series

| | v1 (unchanged) | v2 (proposed) |
| --- | --- | --- |
| Spec | `60e6ddcc…` | v1's models and rules, schema `shadow-upstox/2` (so a new spec hash) |
| Runs | inside the collector tick (frozen collector code) | from **its own frozen checkout**, by the research supervisor, like the research ledger (no collector redeploy ever touches it) |
| Identity | spec hash; per-prediction hash of one file | **closure identity** (every first-party module the process can execute, parent packages included), recorded at registration with the environment; `run` **refuses** on any spec or code change |
| Freeze provenance | not checked | each prediction records the freeze's collector `code`; evaluation is stratified by it |
| Root | `/Users/apple/QuantTermResearch/shadow-upstox` | `/Users/apple/QuantTermResearch/shadow-upstox-v2` |
| First session | 2026-12-01 | the first session after approval; **no back-filled predictions** |
| Pooling | — | never pooled with v1 (different spec hash); both are reported |

**Retiring v1** is a later, separate decision: v1 runs until a collector
redeploy would have to change `shadow_upstox.py`/`shadow.py`, or the owner
retires it. Its evidence stays valid for its spec and its pinned bytes.

## Work to activate (after approval)

1. A thin `shadow_upstox_v2.py` that reuses v1's model functions unchanged,
   with v2's spec, closure identity (shared with the research ledger's
   `code_closure`, generalised to an entry module) and refusal on mismatch;
   tests that v2's predictions equal v1's on the same freeze, apart from the
   identity fields.
2. The supervisor's configuration gains a second ledger entry (module, frozen
   checkout, root, expected identity); the same on-time view and
   missed-publication rules apply.
3. A frozen CI-green checkout; registration on the first freeze after approval.

**Owner words needed:** "approve shadow v2" (separately from the supervisor).
