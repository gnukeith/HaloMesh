# INTERFACE.md — exact comparison interface for A117

Development-only. No engine edit, no hardware, no service, no real logs. Everything below
is what a future paired run must satisfy to obtain a stage attribution from this intake.

## Entry point

    python3 work/mf1/f1_run.py          # full suite, writes work/mf1/out/
    bash    work/mf1/run.sh             # same, with the assigned core, lock and limits

Library use:

    from f1_compare import compare, aggregate_intake
    verdict = compare(arm_a, arm_b, mode="greedy", upto=None, shift_window=8, confirm=3)

## Arm object

    {"arm": str, "repeat": int, "request": str, "stream": int,
     "mode": "greedy" | "sampled_seeded_replay" | "sampled_law",
     "provenance": str, "prompt_digest": 64-hex, "first_ordinal": int,
     "events": [record, ...]}

## Record

Link fields are mandatory on every record: arm, repeat, request, stream, step, slot, rank,
domain, time_ns, kind, ordinal, count. `count` is the per-kind running count and must be
contiguous; a hole is a dropped record. `slot` may be null (host UINT32_MAX).

Payload by kind:

| kind | required payload |
|---|---|
| target_commit | token_id, abs_pos, prior_digest, state_in, sampling{temperature,top_k,top_p}, logits_present, rng{seed,step_id,seq_id,emit_index} |
| callback, client_receipt | token_id, abs_pos, prior_digest, state_in, flags |
| proposal_offer | state_in |
| verification | state_in, counts{offered,eligible,executed,rejected,discarded,unused,replay} |
| accepted_prefix / correction / bonus | state_in, counts{accepted} / {corrected} / {bonus} |
| prefix_lookup, restore | state_in |
| prefill_begin, prefill_end | state_in, counts{input_count,reused,executed} |

`state_in` is required on every record and must carry cache_key_digest, input_count,
reused, executed, prefix_start, prefix_end, history_end, rank (equal across arms) plus
cache_id, step, slot (present, not required equal). `prior_digest` is the engine-side
chain digest over prompt ids plus committed tokens before this ordinal; it is never
derived from the event label.

## Verdicts

    status: FIRST_MISMATCH | NO_DIVERGENCE | REJECTED
    rejection codes: SCHEMA_INVALID, MISSING_STATE_CONTROL, MISSING_DATA, ORDINAL_GAP,
      DUPLICATE_COMMIT, COUNT_MISMATCH, RECORDER_INCONSISTENT, IDENTITY_MISMATCH,
      PROVENANCE_MISMATCH, MODE_CONTROL_MISMATCH, STATE_CONTROL_MISMATCH, OFF_BY_ONE,
      DIFFERENT_PREFIX
    stage: target | decision | delivery   (earliest stage that differs at `ordinal`)
    stages_differing: every stage that differs at that ordinal
    compared: the exact values compared at that ordinal
    prior_identity: identical_through, prompt_length_a, prompt_length_b

The verdict has no cause field and the emitted text is checked against a causal-vocabulary
guard. `establishes_cause` is always false.

## Order of checks at each ordinal

1. prior identity equal, else offset search (bounded window) then OFF_BY_ONE or
   DIFFERENT_PREFIX;
2. link rank equal, else IDENTITY_MISMATCH;
3. absolute position equal, else RECORDER_INCONSISTENT;
4. state_in equal on the equality fields for target, callback and client receipt, else
   STATE_CONTROL_MISMATCH;
5. logits_present true on both target records, else MISSING_DATA;
6. mode control: greedy needs temperature 0; seeded replay needs equal rng identity;
   sampled law needs distribution evidence;
7. proposal presence equal on both arms, else STATE_CONTROL_MISMATCH;
8. stage comparison in the order target, decision, delivery.

NO_DIVERGENCE is returned only when every control held over the whole compared range.

## What this interface refuses

* No cause, ever. A stage is where the first difference is observed, not why it happened.
* No cross-arm time subtraction; `pair_span_ns` returns null across clock domains.
* No task-success field: truncated or reasoning-only output cannot establish success.
* No sampled-law verdict without distribution evidence.
* No stage attribution from aggregate facts; `aggregate_intake` returns the gap list.

## Recording obligations

See `tap_plan.json`: anchors, record kinds, missing rules and the opt-in gate. The gate is
the existing `HALOMESH_DECODE_TELEMETRY` flag; the paired recorder must not subsample.
