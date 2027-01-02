# F12 report - token delivery honesty in spec telemetry

Status: preliminary work only. No approval, no merge, no deployment, no
sign-off. Nothing outside `work/f12` was written; the supplied inputs were
read-only and are byte-identical to my scratch copies (checks below).

## 1. What was wrong (read from the supplied source)

`TokenSink::emit` (`runtime/src/forward.cpp:2835`) invokes the client callback
only while `!engine.cfg.rank && callback && status == HM_ENGINE_OK`. A non-zero
callback return latches `status = HM_ENGINE_E_PROTOCOL`; every later emit still
commits the token (`++s.emitted`, history append, EOS) but skips the callback.
Both the speculative path (`forward.cpp` ~3545) and the plain path (~3612)
counted `sink.emit` calls as `committed`. Telemetry therefore reported a stream
whose callbacks were refused or suppressed exactly like a delivered one, and
`committed` is the numerator of every published rate.

Separately, `spec_telem::HostPhase verify_phase` (`forward.cpp:3112`) spans
target layers, sampling, rollback **and the emit/callback block**, so client
callback wall time was charged to `verify_ms` for every slot in the batch,
including the slots that ran after the slow callback.

## 2. What the patch does (small, no behaviour change)

`delta_f12_delivery_honesty.patch` (643 lines, 39 hunks, +296/-36):

- `spec_telemetry.hpp`: new `TokenDelivery` / `DeliveryCensus`; per-record,
  per-slot, per-slot-generation and run-wide delivery counters
  (`accepted`, `refused`, `suppressed`, `unattempted`, `streams`,
  `incomplete_streams`, `ok`); `exclude_phase_ns()`; per-slot and
  per-generation `partial_streams` / `partial_unreached`; new diagnostic words.
- `runtime_internal.hpp`: four counters plus `callback_ns` on `TokenSink`.
- `forward.cpp`: `TokenSink::emit` classifies each commit and times **only** the
  client callback call, and only while telemetry is enabled; both emit loops
  pass per-stream delivery deltas into `complete_stream` / `complete_plain`;
  after `verify_phase.stop()` the step's callback time is removed from the
  shared verify scope and published as `callback_ms`.

Semantics preserved: no emit is reordered, no control flow changes, the engine
status still latches `HM_ENGINE_E_PROTOCOL` and is still returned by
`finish()`/`run_step`, and telemetry finalizes with that real status.

Delivery is never treated as success: `delivery.ok` is false when anything was
refused, suppressed, or never attempted (no callback configured is not
success). Model commits stay in `committed`; delivery is a separate census.

Phase scopes are documented as non-additive: frames carry
`"phase_scope":"shared_batch_non_additive;verify_excludes_client_callback"`.
Verify time is one shared batch number; it is never divided among slots.
Per-session participation is expressed by the per-slot / per-generation census
and stream counts, not by splitting time.

## 3. Evidence

Commands (from the worktree root, one job, core 8, `ulimit -f 16384`):

    bash work/f12/src/build.sh

| artifact | base tree | patched tree |
|---|---|---|
| `test_spec_telemetry` (unmodified) | exit 0, checks=108440 failures=0 | exit 0, checks=108440 failures=0 |
| `test_spec_telemetry_f10` (unmodified) | exit 0, f10 checks=173 failures=0 | exit 0, f10 checks=173 failures=0 |
| `review_regression` D90 (unmodified) | exit 0, review_checks=1509 failures=0 | exit 0, review_checks=1509 failures=0 |

No assertion in any supplied test was edited; input checksums match the
supplied files exactly (see section 5). Compiled binaries were cleared after
the run; the stdout/build logs under `work/f12/out/` are kept as evidence and
`src/build.sh` rebuilds everything.

New `f12_delivery` test (110 checks, 0 failures) drives the **real**
`TokenSink::emit` body - a verbatim slice of the supplied `forward.cpp`
extracted by `src/slice.sh`, not a paraphrase - against host stand-ins for
`Engine`/`SeqState`. Expected values come from the scripted plan and from an
independent callback ledger that never reads telemetry state.

Discriminating pair (`f12_defect`), same scenario, callback accepting all
tokens vs refusing at token 2, identical engine status:

    base    : delivered_frame_bytes=1413 refused_frame_bytes=1413 frames_identical=1 has_delivery_field=0
    patched : delivered_frame_bytes=1720 refused_frame_bytes=1721 frames_identical=0 has_delivery_field=1

Negative controls (same test, deliberately wrong replay) must fail and do:

    F12_BUG_NO_EXCLUDE               exit 1, failures=6
    F12_BUG_SUPPRESSED_AS_ACCEPTED   exit 1, failures=14
    F12_BUG_UNATTEMPTED_AS_ACCEPTED  exit 1, failures=4

Covered by the test: refusal latches and suppresses later callbacks; per-slot
and per-generation separation; two generations of one slot stay separate;
engine status preserved (`"ok":false,"status":9` in the frame); no-callback and
non-zero-rank runs are `unattempted`, not success; plain path; callback time
removed from verify for later slots too; `callback_ms` published; observed
bytes equal the delivery ledger and the sink byte ledger
(`bytes_written == frame bytes`, `loss_consistent()`); zero allocations across
200 emits with telemetry enabled; per-slot/per-generation partial-unreached
counts.

## 4. Cost of the patch (measured, host stand-in)

`f12_bench`, 200k emits, trivial callback, median of 7 runs, ns per emit:

| tree | telemetry | median ns/emit |
|---|---|---|
| base | off | 3.408 |
| base | on | 3.247 |
| patched | off | 3.439 |
| patched | on | 122.349 |

Disabled telemetry pays one pointer test (difference is inside run-to-run
noise). Enabled telemetry pays two telemetry-clock reads per delivered token.
That is a real cost and it is opt-in (`HALOMESH_SPEC_TELEMETRY=1`); it is not a
speed claim in either direction. A cheaper alternative (time the whole delivery
block once per stream instead of per token, which would also move detokenizer
time out of verify) was not taken because it changes what "callback time"
means.

## 5. Checksums

Supplied inputs (unchanged, verified against my scratch copies):

    d2e0094af82047766682ade08b32939ee1abcf66ce713b651bf1b97dcf3b10dd  runtime/src/spec_telemetry.hpp
    26f3047c2f2055ec3c8102e3bb8cde68be4d97dcff358829efa31b21f5fb0e11  runtime/src/forward.cpp
    4444b477d0a63cb45e31e0500368eb6a02756b0799165b4fb7bb51c257d07879  runtime/src/runtime_internal.hpp
    46e3b4358ac73948683d4bd0613471ad1c24b933ad08b88bafb77cc6c709745b  runtime/tests/test_spec_telemetry.cpp
    4112114f1dabbac7e79aa1541cfc1526a92a75940f10a36e5ab8ad69f3964cd1  runtime/tests/test_spec_telemetry_f10.cpp
    56a97902f0f1bf64ca2ec5da115620a8dc1b84d2d2925dac7fdbef418b99be32  review_regression.cpp

Artifacts (relative to the worktree):

    89666733663f372c71719d963e487d8d774e0f6e9626e675a6f1193cfd6adda0  work/f12/delta_f12_delivery_honesty.patch
    f0c91843919e92de1e65dc604b808a556a32c4f3882ff81e002c22a984114bf5  work/f12/src/f12_delivery.cpp
    42481fd3a27ee12477612e12c1c96c48639d68aef1d383981c56e624e3ade79a  work/f12/src/f12_defect.cpp
    ddf98576f9a2a82cb9bbd8541ff4f3b1366d19590f869423f8420bcb94f7500d  work/f12/src/f12_bench.cpp
    94313f0067eb7ec79ca4d749e0c88f39f268c2bd1556625990ab49a814a8a0a5  work/f12/src/f12_standin.hpp
    98f12a22480d6f9a7b47539391fa783f36d3e5eead75acb46973ff1264e48ccb  work/f12/src/build.sh
    996fe574b12ba3bed1cdf3b90d50124b61a4ed8c0e38d678160d276cd8274d6d  work/f12/src/slice.sh
    002d64726f45148ef7b589215b5f060398dedd96553c3240e47a5b2823fcb609  work/f12/gen/patched_sink_emit.inc
    82f9d28385e20c939ee26bc4b5fd825a95df7ff0b95a4fcc67ed49567128c2d8  work/f12/gen/patched_sink_decl.inc

The delta applies with `patch -p1` to a pristine copy of the supplied tree and
reproduces the patched files byte-for-byte (verified).

## 6. Unsupported costs, gaps and limits

- **Not compiled:** the `forward.cpp` emit-loop and verify-exclusion hunks and
  the `runtime_internal.hpp` struct change live in a HIP translation unit that
  cannot be built here. Only the `TokenSink::emit` body was compiled verbatim.
  The remaining hunks were checked by reading the patched source and by a
  replay that mirrors their call order, not by a compiler. This is the largest
  gap and it needs a device-side build before anything ships.
- **Detokenizer time stays in verify.** Only the client callback call is timed;
  `tokenizer_text` remains charged to the verify scope.
- **`step_profile` still charges callbacks.** The emit block still sits inside
  `step_profile::Stage::Sampling`; that scope was left alone.
- **Frame bytes grow.** Step and aggregate frames gain the delivery object,
  `callback_ms` and `phase_scope`; slot/generation rows gain five fields
  (measured: 1413 -> 1720 bytes for one single-stream step frame). Aggregates
  near the 12288-byte inline threshold could tip into split emission; all
  supplied suites stayed green, but no full-engine frame-size regression was
  run.
- **Unknown stays unknown.** Delivery is folded only for completed streams; a
  stream that never completed has unknown delivery and is absent, never zero.
- **Unreached slots.** "Partial unreached" is implemented as the per-slot and
  per-generation counterpart of the existing run-wide partial census. Slots
  planned but never reached at all (engine returned early) still land in the
  failed/unverified census; no separate batch-level unreached-slot counter was
  added.
- **Rank and no-callback.** Both count as `unattempted`; telemetry is rank-0
  only, so non-zero-rank numbers never reach a consumer.
- **No hardware, no engine run.** Nothing here measures decode speed, TTFT or
  prefill. This patch makes numbers true; it does not make anything faster.
- **Out of scope by instruction:** deep histogram work, generation overflow and
  shutdown locking were not touched.

## 7. One smallest next step

Compile the patched `forward.cpp` in a device-side build and run one
refusal-injection step end to end, confirming that the frame's
`delivery` object, `callback_ms` and engine status match this host replay.
