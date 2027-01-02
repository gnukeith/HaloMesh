# mf3 REPORT — independent CONSUMER repair for `halomesh.spec_telemetry.v1`

Lane F3, critical. Inputs used: `d90`, `pinned/f15`, `d64`. Sole output: `work/mf3`.
One job, core 11, no runtime edits, no network, no services, no hardware, nothing committed.

## Decision

Gate every v1 frame history with a consumer that refuses to accept it when the
history has no terminator, no summary, unaccounted delivery, a missing or
duplicated slot/generation identity, an undisclosed overflow, regrouped chunks,
or an invalid or truncated shape. D1 should run it before any arm is scored.

## What the consumer now checks

`consumer/validate_frames_v2.py` keeps every d90 check and the unchanged
4096-byte split-frame gate, and adds:

- **Missing terminal** — a split aggregate without its `aggregate_end` frame, or
  a run with no `drain` frame, is rejected. The producer's own rule is that the
  terminator decides whether a split aggregate can be trusted.
- **Missing summary** — a group whose summary frame is absent is rejected; when
  the terminator discloses `summary_written=false` it is reported as disclosed
  loss instead of an impossible structure.
- **Committed vs emitted vs refused vs callback** — per step, the delivery census
  must equal the fold of that step's completed records (four counters, stream
  count, incomplete count, `ok` flag). Cancelled and failed records must keep
  `null` delivery; a measured zero there is rejected. More callback outcomes than
  commits is rejected. Fewer is reported as an unknown gap, never as zero and
  never merged into "delivered".
- **Missing or duplicate slot/generation identity** — detail keys must match the
  value they carry, keys must be unique inside an aggregate, identity sets must
  grow monotonically across aggregates, and a complete run's aggregate slot and
  generation sets must equal the sets seen in the step records.
- **Overflow** — `aggregate_overflow`, `generation_overflow`, `pos_overflow` and
  `rejection_depth_overflow` are validated; a non-zero generation overflow marks
  the per-generation breakdown as incomplete instead of letting it read as whole.
- **Chunk regrouping** — every detail in a group must agree on `detail_total` and
  match the summary and terminator counts; the number of absent chunk indices must
  equal the terminator's disclosed drop count.
- **Invalid and truncated histories** — a final line without its newline, a cut
  frame, head/middle/tail frame loss, duplicated frames, reordered steps,
  falling cumulative counters, an impossible ledger, and any frame above the
  producer's own framing bounds (split piece 4096, inline aggregate 12288, any
  frame 65536).

## Original and strongest qualified references

- Original consumer: `d90/validate_frames.py` (assigned input, used unmodified as
  the negative control).
- Producer: `pinned/f15/candidate/runtime/src/spec_telemetry.hpp`, included
  read-only. No producer file was edited.
- Strongest qualified reference for producer behaviour: the producer's own
  constants and semantics — `kMaxSplitSummaryBytes` 4096, `kInlineAggregateBytes`
  12288, `kMaxRecordBytes` 65536, `kMaxSlots`/`kMaxSlotGens` 256, `kMaxK` 16, the
  ledger snapshot taken *before* a frame's own write, and the terminator fields
  `detail_chunks`/`detail_sent`/`detail_dropped`/`summary_written`.
- `d64` was inspected and not used: it is an SSE/JSON workload harness, not a
  consumer of these frames.

## Hypothesis versus rival

Hypothesis: every defect class above is decidable from the frames, because each
health-carrying frame carries a cumulative ledger snapshot and each split
aggregate carries a terminator that discloses what was sent and dropped.

Rival: the frames cannot prove completeness, so a consumer can only say
"unknown", and a stricter consumer would reject honest histories.

What separates them: every negative history has its ledger rebuilt so it is
record- and byte-coherent. A ledger-only consumer passes all of them; the
structural checks still reject them. Five healthy producer histories stay clean.

## Results

37 cases, all as expected (`results.json`, `tests/check.py`):

- 5 healthy producer histories (inline, split, refused delivery, cancelled and
  failed streams, combined): verdict `clean`, 0 errors, 0 losses, 0 gaps.
- 5 producer histories with real loss or contradiction: generation table
  overflow, a producer-dropped step frame, two real descriptor-sink loss runs,
  and a caller that over-reports delivery. All rejected.
- 27 negative histories derived from real captures: all rejected, each with its
  expected finding code.
- Negative control: d90's validator accepts **all 24** discriminating negatives
  and rejects only the 3 controls (cut final line, malformed line, renumbered
  chunks). The repaired consumer rejects all 27.

Overhead: 0.032 s on the largest history (977 frames, 677 KB) against 0.019 s for
d90 — a validation pass, not on any inference path.

## Disproof

The repair is disproved if a healthy producer history is rejected or a negative
history is accepted. Neither happened: 5/5 healthy clean, 27/27 negatives
rejected, including the 24 that d90 accepts.

## Negative results and limits

- A history that a middlebox re-serialises *and* rewrites consistently — frames
  removed, ids renumbered, ledger and totals recomputed — cannot be caught from
  the frames alone. `head_truncated` and `mid_frame_lost` are caught only because
  the terminal totals disagree with the captured steps; rewriting the terminal
  totals too would hide them. Only out-of-band evidence closes that.
- Committed tokens with fewer reported callback outcomes is a gap, not an error:
  the producer copies the caller's `TokenDelivery` verbatim and the pinned tests
  exercise streams with no delivery pointer at all.
- A caller can report more delivered tokens than committed. The consumer rejects
  the frame, but which number is right is unknowable from frames.
- `producer_loss_stream` uses a live reader thread, so its drop counts vary
  between runs; only the verdict class is asserted.
- Frames carry no integrity tag, so a mutated frame is visible only through the
  byte and record ledger, never through its content.

## Cannot be proven from frames

1. Tail truncation after the last captured frame.
2. The last frame's own write outcome (its ledger snapshot excludes itself).
3. Content integrity of any frame.
4. Client receipt of a token — `delivery.accepted` only means the callback
   returned 0.
5. Parity: committed counts come from producer counters; this packet has no
   matched target logit, activation, RNG or per-token client tape.
6. Whether an emission was never attempted or was attempted and lost, beyond the
   attempted/written counters.

## Trusted out-of-band evidence

`--final-snapshot` takes the producer's own final `DiagnosticSnapshot`, written
by the generator next to each capture. It closes gaps 1 and 2 and cross-checks
frame count, byte count, dropped frames, split census, drain verdict, terminal
completeness, totals and delivery. It does not close gaps 3 to 6. It is never
inferred from the frames; without it the consumer reports the gap explicitly.

## Evidence level

L3 host prototype for consumer behaviour: real producer frames produced by the
pinned header on this machine, real CPU execution. No performance claim is made
and nothing here qualifies any speed result. L0 for any statement about real
captures.

## Reproduce

```
bash tests/run_all.sh
```

Builds the generator against the pinned header, regenerates every frame,
rebuilds the negatives, runs both consumers and asserts every expectation.
Frame generation is deterministic: two runs of `healthy_split` produced identical
SHA-256.

## Artifacts and checksums

| Path | SHA-256 |
| --- | --- |
| `PLAN.md` | 66be5e49421b2a07b757e3330a7885d3641f847c14f37a340176f7228223ef51 |
| `consumer/validate_frames_v2.py` | 940f84060c9c5116f77e1b65cc0b015fa7c6c8f5f067c8773ecf75fb9a985b07 |
| `gen/gen_frames.cpp` | 9fe544667fcbec58a66c8c20c96518ecbf93135f8a55fcf924483ac63d52d41b |
| `tests/make_negatives.py` | 5cb572eb940690656d6ea314c4a0aa506b39f0b84bcde327b3afd7a61856bece |
| `tests/check.py` | ea0cb33a2e902eeb15c11f5c1a8aa23d4cbeb0d1349fed0780207afcabcb7f66 |
| `tests/run_all.sh` | a02a913e1b4ef69ac82aa9c3909e267b6b3cc3515dd6b0cf6ad402ab115f868b |
| `patch/consumer_repair.patch` | 8b08841a87cb2682edb6a8a3f039fb6f268176fab9043543fe441e86c177bf71 |
| `results.json` | 304de4d508fb19a4178970290863d0bbf09d8c71487a55e65b25030d4a431775 |

`patch/consumer_repair.patch` is the unified diff from `d90/validate_frames.py`
to the repaired consumer and applies cleanly (`patch --dry-run`). Full checksums
for every artifact, including the frames, are in `checksums.txt`.

## Next named consumer

D1. Use `consumer/validate_frames_v2.py` as the gate on every v1 history, pass
`--final-snapshot` whenever the producer's final snapshot is available, and read
the `accounting` block of the JSON report for committed, emitted, refused,
suppressed, unattempted and unknown counts kept strictly separate.

## Retention and fallback

`--allow-loss` downgrades disclosed loss to a warning; it never downgrades an
error. Removing a check is not a fallback.