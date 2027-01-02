# mf3 PLAN — independent CONSUMER repair for halomesh.spec_telemetry.v1

Assignment: F3, critical. Inputs: d90, pinned/f15, d64 only. Sole output: work/mf3.
Core 11, one job, no runtime edits, no network/services/hardware, commit nothing.

## Current full path / cost
Producer (pinned/f15 runtime/src/spec_telemetry.hpp) emits JSONL frames:
step, periodic/drain summary (inline or split), aggregate_detail, aggregate_end.
Every frame carries a cumulative sink ledger (records_attempted/written,
frames_dropped, write_failures, bytes_*, partial_messages) that is a snapshot
taken **before** that frame's own write. Split pieces are gated at 4096 bytes.
The only shipped consumer of these frames is d90/validate_frames.py, which
checks per-frame types, two ledger equalities, group order and end counts.

## Work to remove (consumer-side blind spots)
d90's consumer cannot see: a group whose terminator never arrived, a group
whose summary never arrived, committed tokens silently read as delivered
tokens, duplicate or missing slot/generation identities, split chunks moved
between aggregates, overflow counters that invalidate a breakdown, and
histories that are invalid or truncated (head loss, mid loss, tail loss,
cut final line, reordered or duplicated frames).

## Assumptions
1. Frames are appended in producer write order and the file is what the sink
   received; ledger counters are therefore usable as a write-order sequence.
2. A healthy producer never emits a frame larger than its own framing bounds
   (split piece <= 4096, inline aggregate <= 12288, any frame <= 65536).
3. Per-step delivery census is the fold of that step's completed records;
   cancelled/failed records carry unknown (null) delivery.
4. Aggregate census and totals are cumulative for the run; step frames carry
   per-step values. The two must never be added together.

## Conditional end-to-end opportunity and counterargument
If the repaired consumer is used to gate every v1 history, no arm can be scored
from a history with a missing terminal, a missing summary, regrouped chunks,
duplicate slot/generation identities or an unproven tail. Counterargument: a
stricter consumer rejects histories that a lax one accepts, so a run that
"passed" before may now fail; that is the intended fail-closed behaviour, and
every rejection is reported with the exact frame and counter that caused it.

## Minimal disproof
Feed real producer frames (healthy) and twelve deterministic mutations of those
same frames (negative) to both d90's consumer and the repaired one. The repair
is disproved if any negative case passes the repaired consumer, or if any
healthy case fails it.

## Exactness
No producer source is touched. The consumer only reads bytes and JSON. The
4096-byte split-frame gate is enforced unchanged; every d90 validation is kept.

## Independent validation
Negative control: d90's validator is run on the same negative cases and its
verdicts are recorded next to the repaired consumer's, so each new check is
shown to discriminate. Out-of-band evidence (the producer's final diagnostic
snapshot) is emitted by the generator and consumed only through an explicit
flag, never inferred from frames.

## Future isolated hardware protocol
Not applicable: this lane is a pure CPU consumer. D1 may reuse the same
generator and consumer on a captured real history; no hardware is involved.

## Retention and fallback experiment
If the repaired consumer proves too strict for a real capture, the fallback is
--allow-loss (downgrade disclosed loss to a warning) plus --final-snapshot
(out-of-band closure of the tail gap). Disabling any check is not a fallback.
