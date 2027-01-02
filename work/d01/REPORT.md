# D01 — hardware lead: removable host dispatch / synchronization class in v8

Lane `work/d01`, CPU 8, host-only, no device, no target, no network service, no global
edits. Read-only input: `../reference-v8` (v8 kernels). `../reference-wave8` and the
other agents' directories were not opened.

## 1. Core results

**R1 — There is no removable class of host *blocking waits* on the v8 decode path.**
Every blocking host wait that survives per collective is either transport-internal
(`hm_rdma_engine_acquire_ex` credit/WR-completion spin, `hm_rdma_engine_allreduce`) or
the semantically required producer fence. Host waits removed by the patch: **0**.

**R2 — The obvious candidate class is already dead, and that is a counterexample, not a
patch.** The GPU→host *consumer* fence class — `record_consumed`, `slot_consumed[]`,
`slot_consume_gen[]`, `consume_gen`, `retired_consume_gen`, `consuming`,
`mark_retired_through`, `retire_slot`, `retire_next_slot`, `retire_all_consumed` — never
reaches `hipEventSynchronize` at the shipped ring depth. `sync_producer_impl` captures
`gen_before` and calls `mark_retired_through(gen_before)` after its own fence
(`collectives.cpp:124,137,148`), so by the time the next `acquire` runs
`retire_slot`, `slot_consume_gen[slot] > retired_consume_gen` is already false. Measured
in the model:

| ring depth | `hipEventSynchronize` reached per token | `hipEventRecord` per token |
|---:|---:|---:|
| 1 | 82 | 83 |
| 2 | 0 | 83 |
| 3 | 0 | 83 |
| 4 | 0 | 83 |
| 5 | 0 | 83 |
| 6 | 0 | 83 |
| 7 | 0 | 83 |
| 8 (`HM_RDMA_RING_DEPTH`) | **0** | **83** |

The 83 surviving `hipEventRecord` calls gate nothing. Each one is a host API call plus a
GPU packet that, with v8's `hipEventCreateWithFlags(&ev, hipEventDisableTiming)`, still
performs a **system-scope acquire and release fence** (see §5, S1). That is the removable
class: **83 dead event records per decode token, each carrying a system-scope fence.**

**R3 — Why it is safe to delete, in plain English.** The compute stream executes in the
order work is enqueued. A stage writes its partial sums straight into the transport
slot's send buffer, then the host waits for that stage to finish, then the host posts the
all-reduce, which writes the result into the same slot's receive buffer, then the host
enqueues one kernel that reads that result. The slot is reused `R` collectives later.
Because the reuse's *own* producer fence waits for everything enqueued before it, and
that includes the earlier read, the transport can never overwrite a result the GPU is
still reading. The separate "has the GPU finished reading?" event is therefore asking a
question the producer fence has already answered.

**R4 — The producer fence is not removable, and I am not proposing to touch it.**
`k_signal_seq` (`runtime_ops.hip:925`) is a one-thread kernel that executes
`__threadfence_system()` before its release store. `hipStreamWriteValue64` is documented
as ordering after earlier commands but not as providing a system-scope fence, and HIP
ships `hipEventDisableSystemFence` precisely because visibility to the host is a separate
concern from ordering (§5, S1/S2). Replacing the kernel with a stream memory operation
would drop the fence that makes the GPU's writes visible to the NIC on a unified-memory
APU. Recorded as a counterexample, not a patch.

**R5 — v8 already contains a whole-class dispatch removal and it is off by default.**
`HALOMESH_CP_GRAPH=1` collapses 80 per-stage `hipGraphLaunch` calls plus 83 producer-fence
dispatches into one graph launch per token with device-side waits
(`halomesh_graph.hpp`, `cp_graph.cpp`, `forward.cpp:2161`). `engine.cpp:1207` defaults it
off, `engine.cpp:1204` makes it mutually exclusive with tier-1 fusions, and
`PERF_LEDGER.md` line 88 states "The hardware CP graph is off." That is the largest
host-dispatch lever I found in this lane, and it is not mine to enable.

**R6 — End-to-end opportunity is small and I will not inflate it.** At the archived
unqualified 39.37 tok/s solo prose (25.40 ms/token) with 83 collectives per token, the
budget is **306 µs per collective**. The patch removes 83 host dispatches and 83
system-scope-fenced GPU packets per token. At an assumed 1–2 µs CPU and 0.3–1 µs GPU per
record that is **0.1–0.25 ms, or 0.4–1.0 % of a token**. Those per-call costs are
assumptions; no hardware was available.

## 2. Artifacts and commands

All paths relative to `work/d01/`.

| file | what |
|---|---|
| `PLAN.md` | pre-work plan, assumptions, disproof design, fallback |
| `d01_event_model.cpp` | host-only event/protocol model, hazard detector, controls |
| `d01_event_model` | built binary |
| `run.log` | full model output |
| `make_patch.py` | builds the patch from the read-only reference into a private scratch copy |
| `patch/d01_drop_consumer_fence.patch` | the minimal isolated patch |
| `patch/a/`, `patch/b/` | pristine and patched copies of the 4 touched files |

```sh
cd work/d01
g++ -std=c++17 -O2 -Wall -Wextra -o d01_event_model d01_event_model.cpp
taskset -c 8 ./d01_event_model --all          # threshold + inventory + selftest
taskset -c 8 python3 make_patch.py            # regenerate the patch
```

Compile check of the patch (host front end only, no device code generated, nothing run):

```sh
REF=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels
INC="-I$REF/runtime/src -I$REF/runtime/include -I$REF/transport/include -I$REF/include"
hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -Wall -Wextra -fsyntax-only \
      -include hip/hip_runtime.h $INC b/collectives.cpp
```

SHA-256:

```
1f9a2722f1283075f02eba00a601cac6e6ed7dad0f06a65211099cca72f7b357  d01_event_model.cpp
7aa7e8663ec7c4114ff86d70478c016bb384dd1775bd1006511323fd8d3cd17d  d01_event_model
bc191b175778effb6f7ea7da7d9ec8fd614b796390a66ad066c5ed0767fc593d  patch/d01_drop_consumer_fence.patch
cfa42c61c0ca32640c56c95aba77f9b7d47f5e12bc1642e1467a7d436e32102a  make_patch.py
53b6e3a87646344078683573ffd6873633acd9268509cebd17ed8e5ab184a3a9  run.log
```

Patch size: `collectives.cpp` +22/−76, `engine.cpp` +1/−23, `runtime_internal.hpp` +1/−6,
`forward.cpp` +4/−2. **+28 / −107.** Both the pristine and the patched sources compile
with zero errors under the flags above, and the patch introduces **zero new warnings**
(diffed warning sets per file).

## 3. The model, its controls, and what it does and does not prove

`d01_event_model.cpp` replays v8's ordering rules with a discrete-event simulator: an
in-order GPU stream, a transport slot ring at `seq % slots`, a single host clock, and a
two-sided hazard detector.

The detector requires **a read to observe exactly its own write**:
`H_tx` fires if the NIC reads a slot's send buffer before that collective's GPU write has
ended, or if another collective's GPU write has started; `H_out` fires if a GPU read
starts before its own result was published, or if another collective's result lands
before that read ends. An earlier version of this detector only checked "write strictly
inside a read window" and missed both the early-read and the overwritten-before-read
cases; that version passed the dual-lane and un-fenced controls that it should have
failed, which is how I found the bug.

Cases run, 64 randomised host interleavings each, in three regimes (host-bound, balanced
near the 25.4 ms anchor, GPU-bound):

| case | expected | result |
|---|---|---|
| v8, R ∈ {1,2,8}, 3 regimes | clean | 0 hazards |
| candidate, R ∈ {1,2,8}, 3 regimes | clean | 0 hazards |
| candidate, two steps | clean | 0 hazards |
| candidate, abort at collective 40 then next step | clean | 0 hazards |
| **CONTROL** no producer fence | **must fire** | **83 H_tx + 75 H_out per token** |
| dual-lane, un-fenced post, abort-then-un-fenced-post | reported, not asserted | 0 hazards, see limitations |

Exactness: the collective sequence digest is identical between v8 and the candidate
(`64b2a4ce3dc1958d`), so no collective, payload, mode or slot changes.

**The control discriminates.** Removing the producer fence produces 83 `H_tx` and 75
`H_out` hazards per token in every regime; keeping it and deleting the whole consumer
fence class produces zero. The delta between those two runs is exactly the producer
fence's contribution, and it is the whole of it.

**Model limitations, stated because they bound the claim.** The host is one clock, so
the model cannot represent v8's prefill worker thread (`post_transfer`, `run_pipe`), and
therefore cannot exhibit a dual-lane hazard even though `dual_prefill` genuinely posts
from a second thread. The model also does not model v8's step-boundary fence
(`drain_reduction` + `check_device_error`), so it cannot expose a hazard for the raw
gather/broadcast posts either. Those cases are reported and **never asserted clean**. The
patch handles them fail-closed: the un-fenced post sites and the dual-lane entry gain an
explicit `hipStreamSynchronize`, which is a *stronger* fence than the per-slot event they
had. That is a design decision taken because the model cannot prove those sites safe, not
a proved result.

## 4. Checks the assignment asked for

- **Graph reuse.** The patch touches no graph key. `graph.tx != slot.tx` is still checked
  (`forward.cpp:1996`), and `gvec[slot.slot*stride + ...]` indexing is unchanged. The
  removed state was not part of any key.
- **Stream order.** The whole argument is single-stream in-order. The patch does not
  remove any ordering in the dual-lane or pipe paths.
- **Shape changes.** Row-shape changes select a different `stage_shape` and a different
  graph; the ring position is driven by the transport sequence, not by shape. The model
  runs two full steps with carried slot state and finds no hazard.
- **Memory publication.** This is the point of the patch. The removed `hipEventRecord`
  performed a system-scope acquire/release fence by default (S1); the retained producer
  fence performs `__threadfence_system()` in `k_signal_seq`. Publication is unchanged
  where it matters and removed only where it gated nothing.
- **Cancellation.** An abort at collective 40 leaves the stream unfenced. The model shows
  the next step's producer fence re-establishes order, so no hazard appears. The patch
  does not weaken this: nothing that ran before the abort is now un-fenced, because the
  deleted events were never waited on.
- **Fail-fast dependencies.** `acquire()` does **not** check `fabric_fatal` in v8 — a
  pre-existing gap I did not change. The patch does not make it worse: with the class
  deleted there is no fence to skip, and the un-fenced post sites fence explicitly.
- **Multi-rank causality.** The transport's own credit protocol
  (`hm_rdma_ring_slot_reusable`, `rdma_fabric.cpp:3608`) is untouched and still blocks the
  host until peers have consumed. The patch changes no sequence number, slot, payload or
  mode, so all ranks still issue the identical sequence; the model asserts this via the
  digest.
- **CPU involvement.** The all-reduce reduction is host-side (`hm_rdma_reduce3_*` in
  `rdma_fabric.cpp:3783`). Unchanged. The patch removes host *dispatches*, not host
  arithmetic.

## 5. Primary-source research (public, unauthenticated GET only)

**S1 — HIP 7.2.1 event flags.** <https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.1/reference/hip_runtime_api/modules/event_management.html>
(revision: ROCm Core SDK 7.2.1, HIP 7.2.53211 — the same version as the `hipcc` on this
dev machine). Lines read: the `hipEventCreateWithFlags` flag list and
`hipEventSynchronize`.
Mechanism: `hipEventDefault` "will use active synchronization"; `hipEventBlockingSync`
"the thread will block until the event completes"; `hipEventDisableTiming` events
"provide best performance if used for synchronization"; **`hipEventDisableSystemFence`:
"Disable acquire and release system scope fence. This may improve performance but device
memory may not be visible to the host and other devices if this flag is set."**
Hardware relevance: v8 creates its per-slot events with `hipEventDisableTiming` only
(`engine.cpp:1295`), so each of the 83 records per token pays a system-scope acquire and
release fence. On a unified-memory APU that is a real cost, not a bookkeeping no-op.
Limitation: the page states no cost figure. Concrete experiment: count
`hipEventRecord`/`hipEventSynchronize` calls on one decode step (§7, E1); the prediction
is 83 and 0.

**S2 — HIP stream memory operations.** <https://rocm.docs.amd.com/projects/HIP/en/docs-7.0.1/reference/hip_runtime_api/modules/stream_memory_operations.html>
(revision: ROCm Core SDK 7.0.1, HIP 7.0.51831; the API is unchanged in 7.2 and marked
`[BETA]`). Lines read: `hipStreamWriteValue32/64`, `hipStreamWaitValue32/64`,
`hipStreamBatchMemOp`, `hipGraphAddBatchMemOpNode`.
Mechanism: a write "is performed after all earlier commands on this stream have
completed the execution" — an ordering statement, with no visibility statement.
Hardware relevance: this is why `k_signal_seq` cannot become a stream memory operation;
`__threadfence_system()` is doing work the memory operation does not document.
Limitation: the page does not say the operation lacks a fence, only that it does not
promise one; I treat that as "not safe to rely on", not as "proven unsafe".

**S3 — HIP graphs.** <https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/hipgraph.html>
(revision: ROCm Core SDK 10.2.0 / HIP 7.17.0 page, same text as the 7.0.0 page).
Lines read: the "standard method of launching kernels incurs a small overhead for each
iteration" passage and the `hipGraphLaunch` note.
Mechanism: "scheduling the operations within the graph encompasses less overhead and can
enable some optimizations, but they still need to be associated with a stream."
Hardware relevance: supports R5 — CP-graph mode is the large dispatch lever.
Limitation: qualitative only; no microsecond figure.

**S4 — ROCR wait behaviour.** <https://rocm.docs.amd.com/projects/ROCR-Runtime/en/develop/api-reference/environment_variables.html>
(revision: ROCR develop; the page carries a "proposed changes for a future release"
banner). Lines read: `HSA_ENABLE_YIELDING_POLL`, `HSA_ENABLE_INTERRUPT`.
Mechanism: with `HSA_ENABLE_YIELDING_POLL=0` (the default) waits "spin for the whole
wait"; when enabled, after a 200 µs window (10 ms for the active hint) "the sleep starts
at 20 us and doubles up to 2 ms, so a completion is observed up to about 2 ms late".
"HIP (clr) waits with the active hint by default."
Hardware relevance: with defaults, v8's `hipEventSynchronize`/`hipStreamSynchronize` spin,
so a live fence costs a spin rather than a scheduler wake. If that variable were ever set
on the cluster, a single late observation of up to ~2 ms would be catastrophic for a
306 µs-per-collective budget. That is an ops-lane flag, not a code change.
Limitation: develop-branch page; the shipped 7.2 default is the same value but I did not
read the 7.2-specific page.

**S5 — gfx1151 identity and cache hierarchy.**
<https://rocm.docs.amd.com/en/docs-7.14.1/reference/gpu-specs.html> (revision: ROCm
7.14.1) lists Ryzen AI Max+ 395 / Radeon 8060S as RDNA3.5 / `gfx1151`, "Dynamic +
carveout" memory, 40 compute units, wavefront 32 or 64, 128 KiB LDS, **32 MiB L3, 2 MiB
L2**, 256 KiB L1 vector. <https://rocmdocs.amd.com/projects/llvm-project/en/latest/LLVM/llvm/html/AMDGPUUsage.html>
lists `gfx1151` as an APU target with `cumode`, `wavefrontsize64`, architected flat
scratch and packed work-item IDs, and documents `SCOPE_SYS` as the system syncscope.
Hardware relevance: an APU with a 32 MiB GPU-side last-level cache and host-visible
memory is exactly the configuration where a system-scope fence has a price and where the
fence is required for host/NIC visibility.
Limitation: the specs table gives cache sizes, not fence costs.

## 6. Cost assumptions, overhead, break-even

- Per-`hipEventRecord` CPU cost 1.5 µs and GPU cost 1.0 µs — **assumed**, not measured.
- Per-token removal: 83 host API calls, 83 GPU packets carrying a system-scope fence.
- Overhead added by the patch: one `hipStreamSynchronize` at each of the four un-fenced
  post sites (`allgather_index_chunk` non-pipe, `gather_engram_wkv_chunk`,
  `allgather_equal_bytes`, `broadcast_words`) and two at `dual_prefill`. These are
  per-step or per-block, not per-stage. The three hot `gather_bytes` callers that already
  call `sync_producer` get **no** extra fence.
- Break-even: the patch is a pure deletion of dead work plus a stronger fence on rare
  paths, so it breaks even immediately as long as those rare paths are not per-stage. If
  `allgather_equal_bytes` ever became per-stage, the added stream sync would cost more
  than the 83 records it saves, and the patch should be re-derived for that path.
- **The patch does not reach the 3× decode or 3× prefill goal, and no change in this lane
  can.** With a 306 µs per-collective budget and single-digit-microsecond host actions,
  decode is not host-bound. The lever must be bytes read per token. That is A01/B01's
  lane, and I flag it as a dependency rather than a conclusion.

## 7. Future isolated hardware protocol (not run here)

- **E1 (discriminates H1 with no timing at all).** On a dev machine with gfx1151, add two
  counters around `record_consumed` and `retire_slot`, run one warm single-sequence decode
  step with `HALOMESH_HIP_GRAPHS=1`, `HALOMESH_RDMA_ZEROCOPY=1`, `HALOMESH_GPU_SPIN_SYNC=1`
  and default ring depth. Prediction: 83 records, 0 event synchronizations. At
  `HM_RDMA_RING_DEPTH=1`, prediction: 82 synchronizations.
- **E2 (fence cost).** A/B the same step with the 83 records present and elided, five
  interleaved runs, identical prompts and clocks, reporting median tok/s, ITL p99 and
  TTFT. Prediction: 0.4–1.0 % on solo decode, within noise unless the fence cost is much
  higher than assumed.
- **E3 (the real lever, for A01/B01).** Measure achieved DRAM bandwidth during a decode
  step against the device ceiling. If decode is at the bandwidth ceiling, no host-side
  change can produce 3×.

## 8. Retention, fallback, and what is missing

- Fallback if E1 contradicts the model: retain the class unchanged and report the
  counterexample. The patch is a single revert.
- The patch is **not** applied to any engine tree. It lives in `work/d01/patch/`.
- **Independent review has not happened.** No reviewer was available in this cycle, so
  there is no blind test and no verdict; I am not self-approving. The mandatory
  pre-deploy review gate is not satisfied and nothing here may be deployed.
- Negative findings retained: R1 (no removable blocking-wait class), R4 (producer fence
  not removable), and the model's inability to represent the worker thread and the
  step-boundary fence.
- The drafter paths (`dspine2.cpp`, `spec.cpp`) call `record_consumed` at ~15 further
  sites. The 83-per-token count is for a plain single-sequence decode step; if the
  drafter is active in the measured workload, the real count is higher and the same
  argument applies site by site. Unverified.