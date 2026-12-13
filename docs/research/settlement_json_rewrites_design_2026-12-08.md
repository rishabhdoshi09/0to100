# Settlement JSON rewrites: design review, code left unchanged (8 Dec 2026)

Scope: master takeover §12 / cloud task 3. Two per-settlement costs in `product/autonomous_loop.py`:

1. `_publish_settlement_audit` reads the whole learning JSONL, `json.loads` every line, and rewrites the
   whole file atomically (`atomic_write_text(..., durable=True)`) to add the new audit events.
2. `settle_official_outcomes` rewrites the 43 MB counterfactuals ledger once with outcomes plus
   `pending_settlement_audit` markers, then `_replay_settlement_effects` rewrites it a second time to
   strip the markers after the effects (audit publish, candidate close) have landed.

**Outcome: code UNCHANGED.** Neither reduction could be shown durability-equivalent at a cost lower than
the cost it removes. The reasoning and the designs that would be equivalent are recorded below, so the
owner can choose with numbers from the host.

## Scale first: these are per-settlement constants, not per-event costs

Each item runs **once per `settle_official_outcomes` call**: one publish, two ledger rewrites. The
7 Dec settlement's per-event work (1,300 outbox events, 492 observations, about 3,600 store calls) went
through `learning_observations`, where each call's close was the last close and paid a barriered WAL
checkpoint. That per-event cost is what task 2's keeper removes (`docs/research/cloud_progress_2026-12-08.md`,
fixture: 3,584 checkpoints at close → 0). On this Linux container a 43 MB durable rewrite takes 0.05 s and a
full read and parse takes 0.22 s. On the host's USB stack each `F_FULLFSYNC` costs about 0.4 s and the
write is slower. That is seconds per settlement, not the minutes it took on 7 Dec. Host timings for both
are **UNVERIFIED**.

## 1. Audit publish: a durable append is not automatically equivalent

The atomic rewrite either leaves a reader the old file or the complete new one: the new content is
written to a temp file, flushed with `F_FULLFSYNC`, and only then renamed into place.

The proposed replacement is `open(..., "ab")`, one write, `durable_sync`, recovered by
`quarantine_torn_jsonl_tail`. It is weaker in one case that matters on this host. Finding F1 showed that
without a barrier the owner's storage stack persists blocks **out of order** across a power cut. A
multi-line append that is cut can therefore leave:

- a zero-filled or garbage block in the middle;
- followed by complete later lines.

`quarantine_torn_jsonl_tail` only judges the **last** line, by design: an invalid line before the last is
treated as corruption, and the reader must keep refusing it. The publisher's `json.loads` over every line
would then fail on every later settlement, and settlement would stop releasing learning for good. The
atomic rewrite cannot produce this state.

**An equivalent design.** It is the counterfactual ledger's existing append-intent protocol
(`counterfactual_learning._append_at` / `_recover_append`), applied to the learning JSONL:

1. Under `writer_lock(LEARNING_PATH)`, read and validate the file as today; compute the new events and
   `prefix_sha256` of the current bytes.
2. Write `<name>.append-intent.json` = {offset, prefix_sha256, suffix, suffix_sha256} durably, and sync
   the directory.
3. Append the suffix and `durable_sync` it. Unlink the intent and sync the directory.
4. **Every** writer of the file (the publisher **and** `_append_jsonl_durable`'s memory refresh) must
   run the intent recovery under the lock **before** the torn-tail quarantine:
   - if the prefix hash still matches, truncate to `offset` and re-append the suffix;
   - otherwise refuse loudly (the file was changed outside the protocol).

Crash cases:

| Crash | State after recovery | Same as today? |
| --- | --- | --- |
| Before the intent is durable | Old file; the ledger markers remain, so the next settlement replays | Yes |
| After the intent | Exactly prefix + suffix | Yes |
| After the unlink | Done; replay dedupes by `settlement_event_id` | Yes |

**Why it was not adopted.** It costs about four or five full flushes per publish: the intent file, its
directory, the append, and the directory after the unlink. The rewrite costs two: the file and the
directory. On a host where flushes dominate, it is a win only if the learning JSONL is large enough that
writing it costs more than two or three extra `F_FULLFSYNC`s. Its size on the host is unknown here. It
would also change the crash-injection points of `tests/test_official_settlement_crash.py` (`after-audit`
hooks `atomic_write_text`). Recommended only if a host measurement shows the publish is material.

## 2. Ledger: one rewrite instead of two needs a new recovery protocol

**Why two writes exist.** The first rewrite is the write-ahead record. Once outcomes and their audit
events are durable in the ledger, any later run replays the effects:

- publish, which dedupes by event id;
- `candidate_lifecycle.close_counterfactual`, which is a no-op once the candidate is CLOSED or beyond.

The second rewrite only acknowledges the effects.

**An equivalent single-rewrite design:**

1. Under `locked_ledger`, before settling anything, recover a sidecar `<ledger>.settlement-intent.json`
   if one exists. It holds {counterfactual_id → audit event}.
   - If those rows carry a classification, the ledger commit landed: replay the effects, then delete
     the sidecar.
   - If they carry none, the commit never landed and no effect ran: delete the sidecar.
2. Compute outcomes. Write the sidecar durably and sync the directory.
3. Rewrite the ledger **once**, with outcomes and no markers.
4. Run the effects, then delete the sidecar.

Reader-visible states are the same as today: the ledger has its outcomes before any audit event is
published, and an effect is never applied twice.

This saves one 43 MB write per settlement. It adds a small durable file write, a directory sync, and an
unlink with its own sync. **Why it was not adopted:**

- the gain is a few seconds per settlement at most;
- it replaces a protocol with five crash-injection tests (before-commit, after-commit, after-audit,
  after-transition, after-ack) with a new one;
- the `after-ack` checkpoint disappears, so those tests must be rewritten rather than kept as a fixed
  oracle;
- recovery would have to key rows by `counterfactual_id` across other ledger rewriters (good-wait
  credits, retention) between a crash and recovery.

Without a host measurement showing the second rewrite matters, a new crash protocol in the
money-adjacent learning path is the wrong trade.

## What would change this decision

A host profile of one settlement after the task-2 keeper is deployed. If `_publish_settlement_audit` or
the second ledger rewrite is still a material share of wall time, implement design 1 or 2 above. Add
crash-injection tests at every new step (intent durable, partial append, garbage block mid-append, after
unlink), and keep `test_official_settlement_crash.py`'s end-state oracle: one ledger row, one audit event,
one CLOSED transition.
