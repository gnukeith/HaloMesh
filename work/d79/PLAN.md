# D79 review plan: d01 drop consumer fence

Target: `cycle/d01/d01_drop_consumer_fence.patch` against `reference-v8` runtime
(collectives.cpp, runtime_internal.hpp, engine.cpp, forward.cpp) + transport
`acquire_ex`/`exchange_byte_slices` slot behavior.

## Current path / cost (v8)
- Every collective acquire: `drain_reduction` -> `retire_next_slot` (`pick slot=next_seq%S`,
  wait that slot's `slot_consumed` event only if gen > retired) -> `take_slot` (host
  `shrink_clear` on tx/out/rx tails if new bytes < dirty) -> GPU producer -> `sync_producer`
  (stream fence) -> `run(allreduce)` writes out -> consumer GPU op -> `record_consumed`
  records `hipEventRecord` on e.stream for slot (or fallback e.consumed). Retire skips event
  waits already covered by last producer fences via retired_consume_gen.
- Dual lane: `post_transfer` bypasses Engine events; per-slot `PipeSignals.consumed` written
  by `k_signal_seq` on the posting lane stream; next user of slot host-spins on it.
- Entry/exit: dual entry `retire_all_consumed`; exit `record_consumed(e)` on root a stream
  after a stream waits `split_done` recorded on b.
- CP graph: worker `acquire_ex` ahead, ready/done signals, >=2 slots.
- Stage/mrffn graphs: per-slot graph keyed on slot.tx; finish syncs stream then runs.

## Patch claims / changes
- `record_consumed` no-op, all slot events/consuming/gen removed; `acquire` no retire.
- Producer fence before every post is claimed to cover previous result reads; fence_stream
  added to raw-gather paths (index/equal/engram_wkv/broadcast_words), broadcast_bf16 keeps
  its stream sync, dual entry now `hipStreamSynchronize(a)` + `(b)`.
- Remaining lifts: `last_acquired_slot` writes now dead; test_runtime.cpp still assigns
  `e.consumed` (field removed).

## Work to remove / stress
1. Data lifetimes: host shrink_clear at acquire vs pending GPU reads/writes on A/B; GPU
   consumer after fence; dual exit -> single acquire; trust boundary.
2. Speculative multi-slot holds (dspine2 entry/ctx + explicit slot consumed); S=8 vs S=2.
3. Graph replay/capture + CP graph ring; raw gather host buffer overwrite and H2D source.
4. Two producers: overlap reserve/Posted worker + next GEMM; Posted vs main enqueue/drain.
5. Partial error drain: dual lane/worker failure, done=SIGNAL_ERROR, drain_pipe/drain_reduction,
   fabric_fatal flag, slot reuse after error/retry.
6. Timing separate: lost overlap in dspine2 Pass-1 (tail_hoist GEMM vs allgather), extra
   full syncs in spine hops/broadcast, saved event records per collective.

## Counterargument (why patch could be right)
Eager single-stream each finish syncs before run; a slot last consumed k-S: finish(k-1)
sync precedes acquire(k) when S>=2 unless consumer is enqueued after the last sync (dspine2
entry_finish after ctx finish) and S small. Pipe already waits consumed signals per post.
Dual exit has A wait done(B) before next A kernels, so GPU ordering holds; only host
shrink_clear happens before that wait executes. Graphs fence each stage.

## Minimal disproof
Bounded interleaving oracle (`oracle.py`) with streams A/B FIFO, host, worker; symbolic
cells gen*16+idx, per-slot dirty lengths, shrink_clear zeros tails; DFS over atomic steps
(host/enqueue/acquire/run/sync/signal/worker). Scenarios:
  dual(slots) exit->single shrink with lagging B copy;
  dspine2 entry/ctx + stage reductions for S=2,8 (ref waits entry event -> pass/fail diff);
  graph replay reuse; overlap Posted producer + drain; error run_pipe fail -> done error;
  raw gather host pack/H2D reuse.
Each case asserts observed consumer cells == writer gen, plus reference vs patch.

## Exactness / validation
No numerical change. Check compile impact grep/test line; optional hipcc syntax if headers.
Portable stdlib Python only, seeds/full DFS deterministic; run under taskset if available;
checksums; clear generated pycache.

## Isolated hardware protocol (future)
gfx1151 3-rank: run existing runtime test_pipe_transfers+test_cp_progress+test_runtime with
S=2/4/8, inject delayed B stream (spin kernel) before single collective, verify out tail
values; measure Pass-1 overlap wall/CPU vs patch (telemetry step profile). No hardware now.

## Retention / fallback
If patch keeps: add slots>=3/8 invariant? better remove per-slot shrink_clear race by
syncing both streams host-side at dual end when next call is single OR keep consumed events
for pipe-exit boundary; pass S threshold invariant; fix test; drop dead last_acquired_slot.
Fallback: keep old events or retire all at dual exit; leave fences off hot Pass-1 by passing
already_synced into allgather_equal_bytes (skip fence).
