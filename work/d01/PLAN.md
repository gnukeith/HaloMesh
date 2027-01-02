# D01 — hardware lead: removable host dispatch / synchronization class in v8

Lane: `work/d01`, CPU 8 (`taskset -c 8`), one job, host-only, no device, no target, no network
services, no global edits. Inputs read: `../reference-v8` only (plus `brief.md`).

## 1. Current full path and cost (as read from v8, not assumed)

Single-lane decode step, `rows=1`, `shape = 0`, `HALOMESH_CP_GRAPH` unset (0), `HALOMESH_HIP_GRAPHS=1`,
`HALOMESH_RDMA_ZEROCOPY=1`, `HALOMESH_GPU_SPIN_SYNC=1`, `HM_RDMA_RING_DEPTH=8`.

`forward_execute` → `target_layers` → `embed_rows` + `schedule.execute(target_stage)` over
`kLayers=40` × {attention, ffn}, plus 2 Engram layers (`kEngramLayers={1,14}`).
`CpProgram` sizes the same step as `kCpOps = 1+2*40+2*2 = 85` ops, of which **83 are collectives**
(the 2 Engram `cols=0` entries are prefetch waits, not collectives).

Per collective, in `OutputReduction::begin` → `reserve` → `acquire`, then graph replay, then
`OutputReduction::finish` with `direct != nullptr`:

| # | host action | kind | site |
|---|---|---|---|
| 1 | `drain_reduction` | atomic load, no wait (worker Idle) | `collectives.cpp:200` |
| 2 | `retire_next_slot` → `retire_slot` | **bookkeeping only at R=8** (see §3) | `collectives.cpp:211` |
| 3 | `hm_rdma_engine_acquire_ex` | **blocking** — spins on peer credit + local WR completion | `rdma_fabric.cpp:3608` |
| 4 | `hipGraphLaunch` (per-stage graph) | dispatch | `forward.cpp:1994` |
| 5 | `k_signal_seq<<<1,1>>>` | dispatch | `runtime_ops.hip:4586` |
| 6 | host spin on `gpu_sync_flag` | **blocking** — producer fence | `collectives.cpp:122` |
| 7 | `hm_rdma_engine_allreduce` | **blocking** — wire + host `reduce3` | `rdma_fabric.cpp:3783` |
| 8 | post-collapse launch | dispatch | `forward.cpp:1985` |
| 9 | `record_consumed` → `hipEventRecord` | dispatch, **gates nothing at R=8** | `collectives.cpp:235` |

Step tail: `check_device_error` (`sync_producer_impl`), `readback_args` (`sync_producer`).

Measured anchor (archived, unqualified): 39.37 tok/s solo prose ⇒ **25.40 ms/token**.
83 collectives ⇒ **306 µs of budget per collective**.

## 2. Work I intend to remove

The apparent candidate class is the **GPU→host consumer fence**: `record_consumed`,
`slot_consumed[HM_RDMA_MAX_SLOTS]`, `slot_consume_gen[]`, `consume_gen`, `retired_consume_gen`,
`consuming`, `mark_retired_through`, `retire_slot`, `retire_next_slot`, `retire_all_consumed`
(11 symbols, ~50 lines, 4 call sites for `retire_next_slot`, 1 for `retire_all_consumed`,
20+ for `record_consumed`).

Hypothesis H1: at `HM_RDMA_RING_DEPTH=8` this class is already discharged by the producer fence's
own `mark_retired_through(gen_before)` inside `sync_producer_impl`, so `retire_slot` never reaches
`hipEventSynchronize`, and the surviving cost is 83 dead `hipEventRecord` dispatches per token.

Hypothesis H2 (the one that would matter): there is a removable class of host *blocking waits*.
I expect H2 to be **false**; the model must say so with a reproducible counterexample, not a guess.

## 3. Assumptions, and the argument being tested

A1. `e.stream` is a single in-order HIP stream for the whole single-lane step. (Dual-lane and
    pipe mode are separate paths and are *not* covered by the argument.)
A2. The only GPU read of slot `s`'s result is the post-collapse kernel enqueued immediately after
    `finish` in the same stage (`forward.cpp:1985`), because `mapped` sets `*direct = slot.result`
    and the result is not retained anywhere else.
A3. Every `acquire()` caller posts its collective only after a producer fence on the same stream
    (`sync_producer`, or `hipEventRecord(e.produced)` + worker `hipEventSynchronize`).
A4. Slot `s` is reused exactly `R = fabric_slots` collectives later (`slot = seq % cfg.slots`).

Claim C (to be machine-checked): with A1–A4, for **any R ≥ 1**, the GPU read of slot `s`'s result
is ordered before the NIC write that reuses slot `s`, by the producer fence of the reusing
collective. Therefore the eager consumer fence is redundant in the single-lane in-order path.

Refutation conditions I must search for: any post that is *not* preceded by a producer fence on
the covering stream. Candidates found by reading: `gather_bytes` from `allgather_index_chunk`
(non-pipe) and from `gather_engram_wkv_chunk`; `allgather_equal_bytes`; `broadcast_words`;
`broadcast_bf16`; `dual_prefill` (two streams). These must keep a real fence.

## 4. Conditional end-to-end opportunity

Host waits removed: **0** if H2 is false (expected). Host dispatches removed: **83
`hipEventRecord` per decode token** (H1). At an assumed 1–2 µs CPU + 0.3–1 µs GPU per
`hipEventRecord` that is 0.1–0.25 ms of a 25.40 ms token ⇒ **0.4–1.0 %**. This is a *bounded*
opportunity and I will not inflate it.

Counterargument, stated up front: at 306 µs of budget per collective and only ~4–8 µs of
host+transport latency per collective, decode is not host-bound. If the model confirms this,
D01's real product is a **ceiling statement** — the 3× decode goal cannot come from host
dispatch or synchronization — plus a small, safe deletion.

## 5. Minimal disproof

A host-only discrete-event model that replays the exact v8 ordering rules with
(a) the real `consume_gen`/`retired_consume_gen`/`consuming` bookkeeping, and
(b) a hazard detector on every slot buffer (GPU read interval vs NIC write instant).
Run it at R ∈ {1,2,3,8} and under adversarial interleavings. If the hazard detector fires for
policy `v8` at some R, then C is false as stated and the patch must be gated. If it never fires
for the single-lane policy but fires for a policy that also drops the un-fenced gather paths,
the patch must keep an explicit fence there.

## 6. Exactness

No arithmetic, no weights, no precision, no wire format, no collective count, no slot order, no
seed, no sampling. The patch changes only *when the host blocks or records an event*, never what
is computed or what is sent. Greedy and sampled outputs are unchanged by construction; the model
asserts that the sequence of collectives, their payloads, modes and slots is bit-identical
between policies.

## 7. Independent validation

Read-only reviewer produces their own blind test against the model and the diff, without my
findings. I will not self-approve. No reviewer is available in this cycle, so I record the gap.

## 8. Future isolated hardware protocol (not run here)

On a dev machine with gfx1151, with `HALOMESH_TEST_GPU=1` and no cluster: instrument
`record_consumed`/`retire_slot` with counters, then run one decode step and read
`hipEventSynchronize` call count and `hipEventRecord` count. Prediction: 0 and 83. That single
counter pair discriminates H1 with no timing at all.

## 9. Retention and fallback experiment

Fallback: keep the whole class and only delete the `hipEventRecord` when
`fabric_slots >= 2 && !e.lane_b && !e.pipe`. If the model shows any hazard, retain the class
unchanged and report the counterexample. Negative findings are kept either way.