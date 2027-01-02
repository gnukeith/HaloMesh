# C01 — inter-layer / inter-chunk wavefront for a genuinely cold 409,600-token prefill

[Local workflow details omitted.]
Inputs read (read-only): `../reference-v8` only. `../reference-wave8` not consulted (v8 is the
subject; the two must never be conflated).

## 1. Current full path and cost

Cold solo prefill of 409,600 tokens on reference-v8:

1. Control plane `run_prefill_batch` (control-plane/src/ffi.rs:4276-4380) feeds full ring chunks
   of `HM_STEP_PREFILL_RING_TOKENS = 8192` (ffi.rs:61). 409,600 / 8192 = **50 steps**, each one
   `forward_execute` call with `rows = 8192`, `kind = 1`, solo.
2. `can_yoco` is true for a solo prompt with no active decodes (ffi.rs:4309-4318), so
   `late_flags = HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS` (ffi.rs:4376) and `YocoPlan` is active
   (schedule.cpp:29-46).
3. `split_prefill` is true (runtime_internal.hpp:1735-1740: pingpong default true,
   pingpong_min 256) -> `dual_prefill` (forward.cpp:2010-2060): two HIP streams, two Engines
   (lane A = `e`, lane B = `e.lane_b`), one extra CPU thread (`ComputeLane`).
4. `prompt_partition` cuts 8192 rows into two 4096-row halves on the 4096 physical grid
   (runtime_internal.hpp:1921-1934, `PrefillSchedule::begin` 1767-1786).
5. Per layer, per lane: `target_stage` runs attention then FFN. Collectives are posted through
   `post_transfer` (collectives.cpp:311-368), which (a) serialises the two lanes with
   `PipeTurns::submit` (pipeline.hpp:76-91), (b) calls `drain_pipe` so **only one RDMA
   collective is in flight at a time**, (c) enqueues a device-side `wait_flag(done)` on the
   posting lane's stream, and (d) recycles ring slots with a `consumed` credit of depth
   `fabric_slots` (`HM_RDMA_RING_DEPTH = 8`, halomesh_transport.h:66).
6. `cache_boundary` (forward.cpp:927-939) is a CPU rendezvous plus a `hipStreamWaitEvent`:
   lane B may project Q/K/V early but must see lane A's final cache write for that layer.
   `dual_prefill` adds `pipe.turns.boundary` after every stage, so there are **three full
   barriers per layer** and both lanes are always in the same (layer, stage).

Cost attribution for the 50-step cold path (derived, not measured — see `ASSUMPTIONS`):

- Layers 0-20 do full work on all 8192 rows of every step.
- Layers 21-39 are pruned by `YocoPlan::spans` (schedule.cpp:66-88) to
  `begin(layer,end) = page - (40-layer)*128`; for a 409,600-token prompt they do work only inside
  the last ~2,560 positions, i.e. **only the final step**. 19 of 40 layers are almost free.
- Per step, the collectives are 2 embed + 21x2x2 backbone allreduces = 86 two-phase RDMA
  collectives, each 55.9 MB (attention, BF16 RS+AG) or 83.9 MB (FFN, FP32 RS + BF16 AG) of wire
  per rank.

## 2. Work to remove

The lane-by-lane lockstep wastes the GPU: while lane A's stream sits in `wait_flag(done)`,
lane B has already drained its own stage and has nothing queued, and `drain_pipe` forbids a
second in-flight collective. The GPU is therefore idle for essentially the whole wire time of
every one of the ~86 collectives per step.

Proposed: a **2-deep inter-chunk wavefront** that removes the per-stage barriers and lets lane B
run one stage behind lane A, so that one lane is always computing while the other is in its
collective. Same ops, same data dependencies, same collective order — only the timing changes.

## 3. Assumptions (explicit split)

MEASURED (archived, from the cycle brief, different builds — NOT v8):
- 409,647-token cold first event 385.541 s stock B8, 290.384 s v4b, 283.822 s v6.
- Solo short prose 39.37 tok/s; repetitive edit 90.43 tok/s.

UNKNOWN (must be measured before any of this is believed):
- **v8 cold 409,600-token prefill time.** The archived numbers are B8/v4b/v6, not v8.
- Per-rank sustained prefill GEMM throughput (TFLOP/s) at 4096 rows.
- Per-rank RDMA link bandwidth and per-phase latency.
- The fraction of v8's prefill time that is exposed collective wait.

DERIVED (from source, exact):
- Step count, chunk split, YOCO span structure, collective count, wire bytes, ring depth,
  barrier count, dependency edges.

## 4. Conditional end-to-end opportunity

If a stage's GPU time is `g` and its exposed wire time is `w`, and there are 160 stage
instances per step, the lockstep schedule costs `160(g+w)` and any overlap schedule is bounded
below by `max(160g, 160w)`. The recoverable time is therefore **at most `160*min(g,w)`** and
the best case is a 2x speedup, reached only when `g == w`. No deeper wavefront beats
`max(total GPU work, total serialised wire)`.

## 5. Counterargument

The GPU is one device. Two concurrent 4096-row stages do not run twice as fast; they share the
same CUs. Wavefront overlap only converts *idle* time into useful work, so it cannot beat the
compute roofline, and it cannot help at all if the current engine is already compute-bound with
the wire hidden. A deeper wavefront also multiplies in-flight collectives against an 8-slot
ring whose slots are ~80 MiB each.

## 6. Minimal disproof

Build the event DAG from the extracted dependencies, run the lockstep and wavefront schedules
with the same op costs, and check whether the wavefront makespan ever falls below
`max(total GPU, total wire)`. If the wavefront's makespan equals `160(g+w)` (i.e. overlap
achieves nothing), the idea is dead for this runtime. Separately: if a measured per-rank prefill
ceiling is below the TFLOP/s that 60 s demands, sub-60s is dead for *any* scheduler.

## 7. Exactness

The wavefront must not reorder any reduction, any cache write, or any collective. The prototype
checks (a) that both schedules execute the identical op set with identical data-dependency
edges, (b) RAW/WAR/WAW hazards on every shared buffer, and (c) bitwise-identical outputs on a
numeric microcase driven by each schedule's own execution order.

## 8. Independent validation

Not performed here (no reviewer, no target). The prototype is a CPU model; it is evidence about
*scheduling structure*, never about hardware speed. Every number it prints is a model output
under stated cost parameters, not a measurement.

## 9. Future isolated hardware protocol

On the cluster, with v8 built for the target arch: (1) measure cold 409,600-token prefill wall
time and per-step time; (2) measure per-rank sustained prefill GEMM TFLOP/s at 4096 rows;
(3) measure per-rank link bandwidth and per-phase latency with the existing `ar_bench`;
(4) measure exposed wait by instrumenting `post_transfer` entry/exit and the device-side
`wait_flag` window; (5) only then decide whether the wavefront is worth a kernel-level change.

## 10. Retention and fallback experiment

If the wavefront is rejected, retain the DAG and the cost model: they bound every other overlap
proposal in this department by the same `max(total GPU, total wire)` floor. Fallback experiment
is the one in section 9 step (4) — it is cheap, needs no engine change, and it is the measurement
that decides whether *any* overlap work is worth doing.
