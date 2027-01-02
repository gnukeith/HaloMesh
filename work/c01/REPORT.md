# C01 — inter-layer / inter-chunk wavefront for a genuinely cold 409,600-token prefill

[Local workflow details omitted.]
Source read: `../reference-v8` only. `../reference-wave8` was not opened.

## Verdict

**The wavefront is sound, deadlock-free, exact, and worth at most ~1.2x on this runtime. It cannot
reach sub-60s, and neither can any other overlap scheme.** The reason is structural, not
implementation: overlap only converts *idle* time into useful work, so it is bounded below by
`max(total GPU work, total serialised wire)`. A cold 409,600-token prefill on reference-v8 is
compute-bound under every cost ratio I can justify, so the exposed wire it could hide is a small
fraction of the wall time.

I am reporting a **negative result for the sub-60s target** and a **small positive result for the
scheduling structure**. Both are below.

## 1. Exact dependencies extracted from reference-v8

All line numbers are `kernels/runtime/src/` unless stated.

**Step and chunk structure.** `HM_STEP_PREFILL_RING_TOKENS = 8192`
(control-plane/src/ffi.rs:61), so a 409,600-token prompt is **50 steps of 8192 rows**.
`pingpong` defaults true and `pingpong_min` defaults 256 (runtime_internal.hpp:1522,1527), so
`split_prefill` (runtime_internal.hpp:1735) is true for every one of those steps and
`dual_prefill` (forward.cpp:2010) is the live path: two HIP streams, two Engines, one extra CPU
thread. `prompt_partition` (runtime_internal.hpp:1921) cuts 8192 rows into two 4096-row halves on
the 4096 physical grid.

**YOCO changes the shape of the problem.** `can_yoco` is true for a solo prompt with no active
decodes (ffi.rs:4309-4318), so `late_flags` is set (ffi.rs:4376) and `YocoPlan` is active
(schedule.cpp:29). For layers above `kCandidateLayer = 20`, `YocoPlan::spans` (schedule.cpp:60-88)
keeps only rows from `begin(layer,end) = page - (40-layer)*128` onwards and drops rows before
`begin-127` entirely. For a 409,600-token prompt that means **layers 21-39 do work only inside the
last ~2,560 positions, i.e. only in the final step**. The model reproduces this exactly: 4276
compute ops = 21 layers x 2 stages x 2 chunks x 50 steps (4200) + 19 late layers x 2 x 2 in the last
step (76).

**Per-chunk chain (data).** `target_stage` (forward.cpp:1839) runs, per layer, attention then FFN.
The hyper-connection state `batch.cur`/`batch.next` carries the residual, and `batch.normalized`
carries a fused `hc_post_collapse_rmsnorm` result forward so the next stage can skip
`hc_pre_rmsnorm` (forward.cpp:1878-1884, 1988-2007). So within a chunk:
`attn(L) -> ffn(L) -> attn(L+1)`, with the normalised activation as a carried value.

**Cross-chunk cache dependency (the one that constrains everything).** `cache_boundary`
(forward.cpp:924-939) states it in the source's own words: *"B may project Q/K/V and compressor
inputs immediately. It must see A's final write on this layer before it reads or overwrites any
cache state."* Concretely, chunk B's attention at layer L reads `window_ring`,
`kv_pages`/`page_table_dev`, `comp_state` and `topk_pos` written by chunk A at layer L. Chunk A
never reads chunk B (causal, A's rows precede B's), so **A may run arbitrarily far ahead of B, but B
may never be ahead of A at the same layer.**

**Collective order.** `post_transfer` (collectives.cpp:311-368) does four things that together
define the order: it serialises the lanes with `PipeTurns::submit` (pipeline.hpp:76-91); it calls
`drain_pipe` (collectives.cpp:325) so **only one RDMA collective is in flight at a time**; it
enqueues a device-side `wait_flag(done)` on the posting lane's stream; and it recycles ring slots
against a `consumed` credit of depth `fabric_slots`, where `HM_RDMA_RING_DEPTH = 8`
(halomesh_transport.h:66). `PipeTurns::boundary` (pipeline.hpp:92-106) is a two-lane rendezvous; in
`dual_prefill` it is called three times per layer per lane (forward.cpp:933 via `cache_boundary`,
and forward.cpp:2043 after each stage), so **the lanes never occupy different layers today**.

**Engram.** Layers 1 and 14 consume an async NVMe prefetch posted before layer 0
(forward.cpp:2945-2947, `EngramPrefetch::post`); `apply_engram` (forward.cpp:368) waits on
`Job::wait`. That is a cross-layer dependency inside a chunk, already overlapped by the existing
early post.

**Wire volume (exact from shapes).** `bf16_mode` (runtime_internal.hpp:143) sends both the
attention collective (BF16 in) and the FFN collective (FP32 in) through the two-round
reduce-scatter + allgather family at 4096 rows, so each rank sends `2*(B/3)` per phase, and the
FP32 mode halves phase 2 (rdma_fabric.cpp:2278). Per rank over the whole cold prefill this is
**279.4 GiB of backbone allreduce wire**.

## 2. The prototype

`work/c01/wavefront_dag.py` (612 lines, pure Python, no engine code imported) builds the op graph
from the dependencies above, then runs two schedules over one GPU server, one wire server and one
8-slot ring:

* **lockstep** — the current v8 path, with the `cache_boundary` edge and both `turns.boundary`
  stage barriers.
* **wavefront** — the proposal: the stage barriers removed, chunk B trailing chunk A by exactly one
  stage, the cross-chunk cache edge and the collective order preserved.

Both use the *same* per-lane op order; the only difference is the cross-lane edges. The schedule is
a static topological merge, never arrival-driven, which is what makes the collective posting order
identical on all three ranks.

Commands actually run (all on core 3, one job):

```
taskset -c 3 python3 work/c01/wavefront_dag.py --selfcheck
taskset -c 3 python3 work/c01/wavefront_dag.py --require
taskset -c 3 python3 work/c01/wavefront_dag.py --sweep --steps 2
taskset -c 3 python3 work/c01/wavefront_dag.py --sweep --steps 2 --wire-depth 8
taskset -c 3 python3 work/c01/wavefront_dag.py --scale 283.822
```

Checksums: `PLAN.md` `64e7451c0f1d90a68f27fe8c47d124baf1abe41e78584bcfbde5c6e3c3571693`,
`wavefront_dag.py` `be45249df35daddaeac5bab8fef744da112d918300e2acfaf6c2af9005f76483`.

### Microcase equivalence and dependency sufficiency

`--selfcheck` runs a 2-chunk, 2-layer float64 stand-in (residual, RMSNorm, causal KV cache,
3-rank allreduce with a fixed summation order) driven by each schedule's own op order:

```
lockstep vs wavefront, bitwise identical     True
cache edge removed -> output changes          True
lockstep sha256      5dd134718ab69995
wavefront sha256     5dd134718ab69995
no-cache-edge sha256 119a397275336700
```

So the wavefront is bit-exact against the current order, and deleting the cross-chunk cache edge
changes the output, which proves that edge is load-bearing rather than decorative.

### Deadlock freedom and bounded buffers

Over the full 50-step graph (4276 compute ops, 4376 collectives, 18,049 data edges) both schedules
report: DAG acyclic, static order complete, no stall, zero collective-order violations, and **max
in-flight collectives 1 of 8**. The ring is not the binding constraint; `drain_pipe` is.

### Overlap and critical path

`--sweep` varies the wire/compute ratio `w/g` with everything else fixed (model units):

| w/g | lockstep | wavefront | speedup | ideal overlap bound |
|---|---|---|---|---|
| 0.05 | 3.488 | 3.364 | 1.037x | 1.051x |
| 0.25 | 4.000 | 3.380 | 1.183x | 1.256x |
| 0.50 | 4.640 | 3.400 | 1.365x | 1.512x |
| 1.00 | 5.920 | 3.440 | **1.721x** | 1.977x |
| 2.00 | 9.360 | 6.880 | 1.360x | 1.488x |
| 8.00 | 30.000 | 27.520 | 1.090x | 1.122x |

The wavefront reaches 87-97% of the ideal overlap bound at every ratio, so the *implementation* of
the overlap is close to optimal. The ceiling is the structure: **the best case is ~1.7x, at w/g = 1,
and it decays on both sides.** At the compute-bound ratios the wire volume implies, the gain is
1.04-1.18x.

Relaxing `drain_pipe` to 8 in-flight collectives changes almost nothing once collective time is
modelled as 90% bandwidth and 10% latency, because a fixed link is a shared resource. If the
measured latency fraction turns out to be large, that lever is worth revisiting; it is not worth
assuming.

## 3. Falsifiable requirements for sub-60s

`--require` (60 s, 409,600 tokens, 3 ranks):

| Quantity | Value | Status |
|---|---|---|
| Full rows across all layers | 8,625,920 | derived, exact |
| FLOP estimate | 4.366 PFLOP | **estimate, at least +-30%** |
| Required cluster throughput | 72.8 TFLOP/s | derived from the estimate |
| Required per-rank throughput | **24.3 TFLOP/s sustained** | **MEASURE THIS FIRST** |
| Wire per rank | 279.4 GiB | derived, exact |
| Required link bandwidth | **4.66 GiB/s = 40 Gb/s per rank** | **MEASURE THIS SECOND** |

**Necessary condition, independent of any scheduler:**
`max(FLOPs/throughput, wire/bandwidth) <= 60 s`.

**Falsifiable statements.**

1. *If a measured per-rank sustained prefill GEMM rate at 4096 rows is below ~24 TFLOP/s, sub-60s is
   physically unreachable on this cluster for a cold 409,600-token prefill, for any scheduler.* This
   is the first thing to measure and it kills or clears the whole target in one shot.
2. *If the measured per-rank link bandwidth is below ~40 Gb/s, the wire alone exceeds 60 s and again
   no scheduler helps.* Much less likely, but it is a one-line measurement.
3. *The wavefront can remove at most the exposed collective wait.* Rescaling the model so the
   lockstep equals the archived v6 figure of 283.822 s (used only as a scale reference — it is not a
   v8 measurement) gives implied GPU work 233.5 s, implied serialised wire 63.3 s, wavefront 234.9 s,
   hard floor 233.5 s. **The wavefront would need v8's current cold prefill to already be <= 72.5 s
   for sub-60s to be reachable by scheduling alone.**

No gains are summed anywhere: the wavefront and the `drain_pipe` relaxation overlap the same wire
time, and the floor `max(gpu, wire)` is stated once, not added to anything.

## 4. Negative case (preserved)

The wavefront **cannot** deliver the ~4.7x that 283.8 s -> 60 s demands. Under every cost ratio in
the sweep the speedup stays at or below 1.72x, and at the compute-bound ratios implied by the wire
volume it is 1.04-1.18x. Two independent reasons:

* Overlap only fills idle time. Two concurrent 4096-row stages share the same CUs, so a
  compute-bound prefill gains nothing from running two stages at once. The prototype models this
  honestly with `gpu_overlap_gain = 0`.
* Even with unlimited overlap the floor is `max(total GPU, total wire)`. Reaching 60 s means
  reaching ~24 TFLOP/s per rank sustained, which is a kernel-efficiency question, not a scheduling
  question.

I also checked the obvious escape hatch — a deeper wavefront with more chunks — and it does not
help: the floor is the same `max(gpu, wire)` and the ring would have to grow past 8 slots at ~80 MiB
each on unified-memory nodes.

## 5. Robust next alternative

**Measure before building anything.** Three measurements, in this order, decide the whole lane:

1. Per-rank sustained prefill GEMM throughput at 4096 rows. If it is far below 24 TFLOP/s, the
   sub-60s target is dead for cold 409,600-token prefill and the department should stop spending
   effort on scheduling for this workload.
2. Per-rank link bandwidth and per-phase latency with the existing `ar_bench`. This sets the
   latency/bandwidth split and therefore whether relaxing `drain_pipe` is worth anything.
3. The exposed wait inside `post_transfer`: instrument the entry/exit of `PipeTurns::submit` and
   the device-side `wait_flag` window. This is the only number that can raise the wavefront's
   ceiling, and it needs no engine change.

If (1) says the compute ceiling is reachable, the productive work is in the kernels and in the
21-layer YOCO-pruned backbone, not in the schedule. If (1) says it is not, the honest answer to the
programme is that sub-60s for a genuinely cold 409,600-token prefill on three gfx1151 ranks is above
the hardware ceiling, and the target should be restated.

## 6. Limitations

* **No v8 cold-prefill measurement exists.** The archived 385.541 / 290.384 / 283.822 s figures are
  stock B8 / v4b / v6, not v8. Every absolute time in this report is a model output rescaled against
  one of those numbers as a reference, never a v8 measurement.
* The FLOP model is my own estimate from the weight shapes in runtime_internal.hpp. It omits the
  indexer scoring, the compressor and the hyper-connection mixing, and it assumes 640 keys per
  query. Treat 4.366 PFLOP as an estimate with at least +-30% error.
* The prototype models one GPU server, one wire server and an 8-slot ring. It does not model CU
  occupancy, memory-bandwidth contention, NVMe or the host enqueue rate. It is evidence about
  scheduling structure, never about hardware speed.
* Nothing here was reviewed by anyone. No target was touched. No engine file was modified.