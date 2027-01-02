# D93 REPORT — compiled GPU doorbell/event schedule replacing per-projection producer waits

## Verdict and scope
- **L3 host prototype only.** No hardware runs, HIP builds, RDMA, services, network,
  deployment, engine edits, or node access. Not L4–L7; no speedup claimed.
- Built a host-only schedule compiler + 3-rank dependency simulator for the existing
  captured decode execution (`CpProgram`, 85 calls: 83 reductions + 2 Engram waits).
  The compiled schedule removes the 83 host-blocking per-projection producer waits
  (`wait_ready(ready)` in the captured path; same 83 `sync_producer` waits on the active
  default decode path) from the step/transport API path, keeps exact rank-major reduction
  and failure/credit semantics, and replaces the sequential host wait loop with static
  GPU doorbell/wait dependencies and transport schedule entries.
- **Residual not eliminated:** with CPU-driven libibverbs transport, one GPU→host
  `ready` observation per collective remains on the transport scheduler (83/token).
  The prototype removes the host-blocking step-thread wait and per-projection host
  launch coupling, not all synchronization.
- **Independent review (including independent reviewer) is still required.** Nothing here is approved,
  merged, or self-approved.

## Source-grounded current path (read-only inputs)
- Active default decode (`hip_graphs=true`, `cp_graph=false`, `gpu_spin_sync=true`,
  `rdma_zero_copy=true`; `runtime_internal.hpp:1530`, `engine.cpp:1139-1215`):
  - 80 per-stage captured graphs replayed per token (`PERF_LEDGER.md:12`).
  - **83 per-projection host-blocking producer waits per token**:
    embed 1 (`forward.cpp:2062-2092`, `reduction.finish` at 2076);
    38 normal layers × 2 (attn+ffn; `target_stage` `forward.cpp:1839-2008`, finish at
    1982); 2 Engram layers × 3 (Engram `allreduce_f32_to_bf16` at `forward.cpp:472`
    plus attn+ffn). Each wait enters `OutputReduction::finish`
    (`collectives.cpp:432-470`) or `reduce` (`collectives.cpp:472-533`) →
    `sync_producer` (`collectives.cpp:122-153`): `k_signal_seq`
    (`runtime_ops.hip:925-934`, `__threadfence_system` + system-scope release store) and
    host spin/hipStreamSynchronize poll, then synchronous allreduce.
  - D01 patch (`d01/d01_drop_consumer_fence.patch`) already removed consumer event
    fences (`record_consumed`/`retire_*`); remaining waits are producer waits. D01 adds
    `fence_stream` only for posts without a covering producer fence. The 2 Engram host
    prefetch waits and the final head readback wait (`forward.cpp:508-516, 2322`) are not
    projection reductions and are tracked separately.
- Existing captured execution (`CpProgram`, `cp_graph.cpp`): 85 calls
  (`cp_graph.cpp:12-25`, `kCpOps` `runtime_internal.hpp:1240`):
  - 83 reductions: embed 1, attn+ffn 80, Engram 2. 2 wait-only Engram calls.
  - 251 HSA signals = 3×83 + 2 (`cp_graph.cpp:57`, `PERF_LEDGER.md:97` = 2,008 B).
  - Host `CpProgram::progress` (`cp_graph.cpp:117-156`) sequentially acquires a slot,
    sets `acquired=1`, **host `wait_ready(ready)` per projection (83)** (line 149), runs
    synchronous `hm_rdma_allreduce_signal` (line 151), publishes done; 2 host
    `prefetch->wait` waits for wait-only calls.
  - GPU nodes/reduce: `wait acquired`; guarded `cp_transfer` input→tx; combined batch
    memop node `{write ready, wait done}` (`cp_graph.cpp:58-74`, 2 ops); guarded
    `cp_transfer` result→output. Copy kernels are required because
    `slots[i] = {wire.tx,result}` pointers change per replay.

## Compiled schedule and artifact
- `compile_schedule()` produces an IR of GPU nodes, transport entries and explicit edges.
  For each of the 83 reductions it emits/orders:
  `Compute` → `WaitAcq` (GTE on acquired, error-releasing) → `CopyIn` (guard exact-1;
  fail-closed) → `PublishReady` (system-scope release doorbell) → `WaitDone` (GTE on
  done, error-releasing) → `CopyOut` (guard exact-1) → next stage;
  transport entry: `AcquireCredit` → `GrantAcquired` → `ObserveReady` → `Reduce`
  (rank-major) → `PublishDone` (1 or `HM_RDMA_SIGNAL_ERROR`).
- `{write ready, wait done}` is split into two stream-ordered nodes (+1 node/projection,
  83 total). Upstream FreeToken (`gpu_sync_hip.cpp:142`) states batch-memop-node ops run
  in parallel and issues writes in separate nodes so ordering holds; splitting removes
  reliance on undocumented intra-batch ordering.
- Explicit retire/credit edges for slot reuse at `seq >= D`: `CopyOut(seq-D) → Acquire(seq)`
  and `PublishDone(seq-D) → Acquire(seq)`. Static DAG validation passes (no cycles).
- Emitted schedule artifact: `work/d93/schedule_cp_r8.txt` (rows=1, ring depth 8):
  85 calls, 500 GPU nodes including 83 compute markers (417 dependency nodes),
  1,232 edges, reference digests.

## Counts — removed waits vs added dependencies (per layer and total)

Baseline = existing captured execution (`CpProgram`); active default path numbers are
noted after. Per reduce baseline GPU dependency nodes = 4 (wait acquired, copy in,
combined ready/done node, copy out); compiled = 5 (+1 split node); wait-only calls = 1.

| kind | layers | calls | reductions | removed projection waits/layer | baseline nodes/layer | compiled nodes/layer | added nodes/layer | copy kernels/layer | ready release fences/layer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| normal | 38 | 2 | 2 | 2 | 8 | 10 | +2 | 4 | 2 |
| Engram | 2 | 4 | 3 | 3 | 13 | 16 | +3 | 6 | 3 |
| embed | 1/token | 1 | 1 | 1 | 4 | 5 | +1 | 2 | 1 |
| **total** | 40 + embed | **85** | **83** | **83** (+2 prefetch waits) | **334** | **417** | **+83** | **166** | **83** |

- Removed host-blocking waits: **83/token** (76 normal layers + 6 Engram layers + 1
  embed); 2 Engram prefetch host waits also become compiled done-wait dependencies.
- Active default decode baseline additionally removes: 83 `sync_producer` waits, 83
  `k_signal_seq` kernel launches, 80 per-stage graph replays (replaced by one whole-step
  captured replay). Moving default path to this captured form adds the captured
  execution's 166 guard-copy kernels and copy traffic below.
- New/retained dependency inventory (D=8): GPU dependency nodes 417 = wait_acq 83 +
  copy_in 83 + publish_ready 83 + wait_done 83 + copy_out 83 + wait_engram 2;
  compute markers 83; signal words 251 (same bank size as v8); edges: stream_order 499,
  transport_order 332, cross-domain 251 (3×83 + 2), retire 150 = 2×(83−8) (D=2 → 162).
- Persistence/ordering charges: 83 ready-doorbell publication release fences (one per
  `PublishReady`; see risk below), 83 transport `PublishDone` release fences retained
  (`_mm_sfence` + release store, `rdma_fabric.cpp:4623-4628`), 166 exact-equality guard
  checks retained (`k_cp_transfer`, `runtime_ops.hip:941-954`), 166 GTE waits retained,
  **83 residual host ready observations** on the transport scheduler, 166 copy kernels
  retained. Retire edges are static constraints (no runtime instruction) but restrict
  schedule freedom if ring depth is small.
- Bytes: reduction wire bytes and rank-major arithmetic unchanged. Copy traffic inherited
  from the captured execution (per rank per token): **2,375,680 B** at rows=1
  (normal layer 51,200 B; Engram layer 204,800 B; embed 20,480 B) and **38,010,880 B**
  at rows=16 (normal layer 819,200 B; Engram layer 3,276,800 B; embed 327,680 B).
  Modes per `bf16_mode` (`runtime_internal.hpp:144-149`): rows 1–2 use one-round bf16/
  fp32 for attn/ffn + two-round Engram; rows 4 attn one-round / ffn two-round; rows
  8–16 attn/ffn/Engram two-round; embed switches one→two-round at rows 7+. Protocol wire
  rounds per token from modes: rows 1–2 → 85; rows 4 → 125; rows 8–16 → 166 (D03 covers
  wire-level protocol simulation; this prototype models each collective as a credit-
  checked barrier, not wire timing).

## Exactness and floating-point behavior
- Compiled with reference FP semantics:
  `g++ -O2 -std=c++20 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror`
  (matches reference CMake flags, e.g. `runtime/CMakeLists.txt:45-46, 89`).
- Reduction: rank-major `((p0+p1)+p2)` with `rank_add(a,b) = a!=a ? a+a : a+b`
  first-NaN priority (`reduce3.hpp:27-35`); BF16 widening by high-half shift and RNE
  with NaN quieting (`rdma_fabric.cpp:1832-1848`). Math unit tests cover ties, NaN
  payloads, SNaN quieting, overflow, order sensitivity.
- Simulator checks every projection output byte digest against an independently generated
  deterministic reference for all 3 ranks × 2 token steps × rows {1,2,4,8,16}
  (19 valid runs; 498 output checks/run = 83×3×2; errors=0) including special operands
  (±0, ±inf, subnormal, rank-distinct NaN payloads, BF16 ties, inf−inf, overflow).
  Exact schedule count checks: deadlock search and valid runs pass.
- Negative controls (all detected): rank-order swap at NaN payload (fails digest),
  BF16 truncation instead of RNE (fails), wire byte flip (fails), missing publication
  fence/visibility (fails), D=1 ring gate deadlock. `transport_fail` injected at **all
  83 positions** and `gpu_guard_fail` at **all 83 positions** all abort all ranks without
  deadlock; failure in token step 1 (after 83%8 slot shift) also detected.

## First failure, failure publication, credit ownership, lifetime
- First failure: transport returns error → `hm_rdma_allreduce_signal` publishes
  `HM_RDMA_SIGNAL_ERROR = UINT64_MAX` on `done` (`rdma_fabric.cpp:4595-4630`);
  `CpProgram::progress` fail path sets `acquired`/`done` to ERROR for all remaining
  calls (`cp_graph.cpp:120-127`). Compiled schedule also forces `ready=ERROR` on a
  failed/aborted guard (`PublishReady` fail-closed) so transport does not reduce zeroed
  input. GPU GTE waits release on `UINT64_MAX`; next guard sees value != 1, zeroes output,
  sets `device_error` (`runtime_ops.hip:941-954`). `fabric_fatal` set; no stale result
  accepted. **Assumption / gap:** the prototype models cross-rank abort as global; in a
  real patch, a GPU-observed guard failure must be propagated to peers (or peers hit the
  transport/collective timeout). v8 `acquire` has a credit-poll deadline and returns
  `HM_TRANSPORT_E_CREDIT_TIMEOUT` (`rdma_fabric.cpp:3676-3712`), engine sets
  `collective_timeout_ns = 1 s` (`engine.cpp:1323`); no silent-progress guarantee is
  assumed beyond that.
- Credit ownership: existing ring gate
  `hm_rdma_ring_slot_reusable(seq,D,rx.last_rx_seq)` requires `D>=2` and
  `rx.last_rx_seq >= seq-D+1` (`rdma_fabric.cpp:1767-1779`); acquire also checks lane WR
  credits with timeout (`rdma_fabric.cpp:3683-3700`). Compiled retire edges additionally
  require the earlier slot owner's GPU `CopyOut` (consumed) and transport `PublishDone`
  before reusing `seq-D`. Simulator asserts slot ownership, source hashes, and
  consumed-before-overwrite; valid runs pass.
- Lifetime: signal bank reset only at token boundary after all GPU nodes complete
  (reference comment `runtime_internal.hpp:1238-1239`; `CpProgram::replay` resets before
  replay, `cp_graph.cpp:167-171`). Simulator enforces step quiescence and tests the
  transport sequence shift (83 reductions/token, 83 mod 8 = 3) across 2 steps. Slots
  remain owned across tokens; consumed/done history is preserved at boundaries.
- Fallback/retention: baseline path stays behind a flag; prober must confirm stream
  wait-value support and graph capture/upload before enabling; schedule is retained only
  if target parity/failure/regression gates pass. No silent RDMA fallback.

## Premature buffer retirement counterexample
Executed by the prototype (`COUNTEREXAMPLE ... detected=1`):
1. **Result buffer retired on transport done before GPU copy-out**: D=2, seq 0 owns slot 0;
   transport publishes done(0); a naive scheduler retires slot 0 on done and posts seq 2,
   whose collective writes result B into out_slot[0] while GPU copy_out(0) is pending.
   GPU copy_out(0) then reads B and publishes it as seq 0's output. Reference digest
   `93b7216be7045f50` vs observed `ef37885694d1f4df` → mismatch detected. The compiled
   schedule prevents this by `CopyOut(0) → Acquire(2)` retire/consumed edge (single-stream
   ordering also places `ready` after copy-out; moving result copy to another stream
   without an event/retire edge breaks this).
2. **Source tx slot retired while RDMA WRITE in flight**: D=2, WRITE posts reading
   `tx[0]` at delivery time (v8 WRITE source-read semantics, D03 sim); a naive acquire
   skips lane WR credit/retire, seq 2's copy-in overwrites `tx[0]` before delivery.
   Source hash post `12a8ed079d2ae09a` vs delivery `ff1aa81b47b1055e` → corruption
   detected. Valid schedule requires prior collective/lane credit before slot reuse.

## Deadlock proof (bounded ring depth; explicit progress assumptions)
- Exhaustive state-space BFS over all interleavings of 3 ranks' GPU phases and host
  transport phases for small N reductions, D ring depth:
  - Model states: per rank `(gpu_op, gpu_phase{wait_acq, copy/publish_ready, wait_done,
    copy_out}, transport_seq, transport_phase{acquire, observe_ready, post/publish})`;
    every local transition enabled by waits/credits is explored, no timing assumptions.
    Acquire checks `D>=2`, ring credit `rx_credit >= seq-D+1`, `consumed(seq-D)`, and
    previous-done credit; GPU waits check acquired/ready/done; collective completion
    requires all ranks posted.
  - Results: **D=1: 1 state, 0 transitions, deadlock** (matches v8 gate refusing
    `slots<2` and D03 `slots=1` control). **D>=2: no deadlock reachable for N=1..8**
    (e.g. N=8, D=2: 7,181 states / 23,544 transitions; D=3/4/5/8 same; N=1 D=2: 188
    states / 444 transitions). No state overflow (cap 1.5M).
  - Progress measure: every transition strictly increases
    `Σ_r [(4*gop+gph) + (3*tseq+tph)]` (gph 2→3 etc. and rollovers increment op/seq), so
    no transition cycles; every reachable nonterminal state has an enabled transition
    for D>=2, every maximal run reaches terminal success.
- Induction for N=83: host processes calls in program order. For reduction seq k,
  acquire is reached after publishing done(k−1), so ring credit `k−D+1 ≤ k−1` holds for
  D>=2; GPU `ready(k)` implies all prior GPU nodes including `CopyOut(k−2)` completed,
  so retire `consumed(k−D)` holds (k−D ≤ k−2); prior transport/lane completions are
  covered by v8's credit-completion gate and timeout. GPU `ready(k)` requires only
  granted acquired(k), prior released done waits, and in-order stream progress; all
  ranks reaching posted(k) lets the collective complete or publish error; then done(k)
  releases GPU copy-out. No wait cycle can form; same argument extends to all 83
  projections and both 2-step token boundaries.
- **Unproved progress assumptions stated explicitly (not silently assumed):**
  (P1) each rank's enabled GPU stream node and host scheduler step eventually executes
  (no scheduler starvation); (P2) each collective either completes or returns an error
  within v8's bounded credit/collective timeout (`engine.cpp:1323`, 1 s; acquire returns
  `HM_TRANSPORT_E_CREDIT_TIMEOUT`); (P3) a GPU guard/error observed locally is
  communicated globally (or peers time out). Without P2/P3 a silently hung NIC or
  unreachable peer cannot be made live by any schedule, because GPU memop waits have no
  timeout on CUDA/HIP (`exllamav3 .../moe_handoff.cu:69`); failure publication is the
  mitigation, not a timeout in the GPU wait.
- Graph-launch ordering requirement: host worker must be live before replay
  (`cp_graph.cpp:169-171` notifies worker before `graphs[shape].replay`) and the graph
  should be pre-uploaded; otherwise a first replay can block behind its own stream WAIT
  before host release (FreeToken `graph.py:105`), a deadlock outside the state model.

## End-to-end exposure and falsifiable 3x threshold (no unmeasured fractions assumed)
- Let `T` = baseline per-token decode time, `H` = per-projection host wait/launch
  serialization removed, `C` = added per-projection ordering/copy/fence cost,
  `S = 83*(H-C)` saved per token. Speedup bound `T/(T-S)`; **3x requires
  `S >= 2T/3`, i.e. `H-C >= 2T/249`** (equivalently per-projection saved fraction ≥2/3
  of remaining compute+transport). If measured host overhead is smaller, this lever
  cannot reach 3x; it is only a serialization/CPU-wait cleanup and must be combined with
  other lossless levers. Do not assume any unmeasured phase fraction: no hardware timing,
  transport cost, or compute cost is claimed here.
- Counterargument / strongest known option comparison: sequential layer dependency means
  compute and transport still serialize; 83 residual ready observations remain; the
  existing captured execution adds 166 copy kernels and 2.38–38.0 MB/rank/token copy
  traffic versus the active zero-copy path (default path writes directly into mapped
  slots). Splitting ready/done adds 83 nodes/edges. Unless a static per-slot/offset graph
  variant removes the copies or hardware prober shows memop release semantics, net cost
  could exceed the removed host waits. The strongest upstream comparison is device-side
  collective graphs (DeepInfer captures NCCL/DeepEP forward in one CUDA graph) and
  CPU-offload doorbell handshakes (FreeToken/exllamav3), summarized below; v8's
  host-driven libibverbs transport is the limiting difference.
- Assumptions that break: HIP memop write without explicit release fence (visibility
  fault control fails exactness); 32-bit unsigned flags could wrap early on HIP (exllama
  uses 64-bit flags, `moe_handoff.h:43-45`); graph launch before worker/upload
  (FreeToken `graph.py:105`); result copy moved off the ordered stream without retire
  edge (premature retirement counterexample); ring depth 1 (deadlock); non-replicated
  decode / rows >16 / context >512 fall off the captured path; dual-lane/prefill and
  multi-token concurrent use need additional per-stream fence ownership (D01
  `fence_stream`); silent transport hang without timeout/error propagation.

## Upstream execution-design comparison (read-only local snapshots; no network)
Snapshots read from `cycle/upstream/<name>` with revision SHAs in `REVISION`:
- **FreeToken** `36ef113b9733b5b7464d7fdcf4b01a43e7b22fd6`:
  `kernel/csrc/cpu_moe/gpu_sync_hip.cpp:1-8, 139-156, 247-276` — GPU↔CPU two-word
  handshake (`done`, `ready`) using HIP signal memory, `hipEventReleaseToSystem` +
  `hipEventRecordExternal` publication, separate ordered write/wait batch-memop nodes;
  ROCm versions differ on recording native memops, so it adds explicit batch nodes and
  probes capture/replay. `gpu_sync.h:10-16` — one task in flight, acquire/release
  contracts. `cpu_moe_ext.cpp:154, 490-580` — coordinator busy-poll + doze, `cpu_done`
  after worker stores; avoids ~2×30–50 µs host-func round trips/layer. `engine/graph.py:96-112`
  — `cuGraphUpload` required or first replay can block behind stream WAIT/deadlock.
  Relevance: validates separate ordered nodes, release publication cost, residual host
  observation, and launch-order requirement; FreeToken's one-task handshake is simpler
  than our ring schedule but not multi-token pipelined.
- **exllamav3** `a7c9ade2940f58281d77a556699ccb3c1bfe8454`:
  `ext/cpu/moe_handoff.h:26-47` — per-slot `data_ready/done/consumed` flags; slot reuse
  waits on `consumed` written after readback (line 26-28), not `done`; CUDA 32-bit wait
  compares cyclically while HIP compares plain unsigned ≥, so ROCm uses 64-bit flags
  (lines 43-45). `moe_handoff.cu:66-76, 289-314` — stream memops (front-end executed,
  no SM occupancy/launch) with kernel fallback; memop wait has no timeout → host
  watchdog; consumed flag published after readback on same stream; issue/collect fused
  split. Relevance: direct evidence for explicit consumed/retire edge, 64-bit failure
  sentinel/unsigned GTE semantics, and timeout/watchdog requirement.
- **gufo** `cc8a9bf5b535a0092a792d7c1238849bcbdcc888`:
  `src/runtime/hip/transfer_pool.cpp:50, 364` — shared lanes use
  `hipEventReleaseToSystem`; each lease drains its fence before slot release. Relevance:
  system-release event cost per slot and drain-before-reuse discipline; our schedule's
  ready release fence charge mirrors this.
- **Strata** `464a7bde8c67caf98a65a971fa8bc9856720941c`:
  `engine/src/split/src/prefill.cu:690-694, 758-830, 832-840` — cross-stream/card pieces
  use `cuStreamWriteValue32`/`cuStreamWaitValue32` flags with sequence numbers and CUDA
  events joining pieces; sequence reset requires every card idle first. Relevance: static
  per-piece stream-flag dependencies work, but crossing streams/cards requires explicit
  event joins and quiescent sequence reset — why our single-stream retire/step-boundary
  rules are load-bearing.
- **DeepInfer** `cdd32f0ce5827ccdb817745d961d27c5353ec61e`:
  `deepinfer/worker/cuda_graph_runner.py:116-142, 154` — whole model captured on a
  dedicated graph stream with `wait_stream` edges and replay; collectives ride PyTorch
  dist/DeepEP buffers (`parallel_utils/userbuffer.py`, `communication_op.py`), and
  `csrc/graph_timer/graph_timer_cuda.cpp:20-21` uses `cudaEventRecordExternal` for
  graph-retained events. Relevance: device-driven NCCL/DeepEP graphs avoid host
  per-projection waits; v8's CPU-driven transport needs the doorbell schedule here.

## Verification commands, results, checksums
All runs from `work/d93/` on CPU 11, one job, `ulimit -f 16384`, `ulimit -v 460800`
(450 MiB), no network/HIP:
```sh
./build.sh
taskset -c 11 bash -c 'ulimit -f 16384; ulimit -v 460800; ./d93_schedule' > full.log 2>&1
taskset -c 11 bash -c 'ulimit -f 16384; ulimit -v 460800; ./d93_schedule --emit schedule_cp_r8.txt --rows 1 --ring 8'
taskset -c 11 bash -c 'ulimit -f 16384; python3 verify_source_facts.py' > source_facts.txt
```
Observed results (final source):
- `schedule_verify`: 6/6 PASS (rows 1/4/16, D=2/8): DAG acyclic, exact node/edge/count
  identities, split-node phase ordering, retire edges present.
- Deadlock BFS: 48 cases N=1..8 × D=1..8: D=1 deadlocks (expected), D>=2 all success,
  no deadlock, no overflow.
- Valid simulation: 19/19 PASS (rows 1,2,4,8,16; D=8 policies 0/1/2; D=2/3/4 for
  rows 1,2; 2 token steps; 498 outputs/run; 3,081 ms wall for full suite).
- Controls: order_swap, bf16_trunc, wire_flip, drop_fence, transport_fail_seq3,
  gpu_guard_fail_seq0, D1_ring_gate_deadlock, transport_fail_all **83/83**,
  gpu_guard_fail_all **83/83**, transport_fail_step1 — all PASS.
- Premature retirement counterexamples: result and tx buffers both detected PASS.
- Source facts: `checked_files=27 failures=0`.

Artifacts and SHA-256 (relative to `work/d93/` unless noted):
| artifact | sha256 |
|---|---|
| `d93_schedule.cpp` | `19b712fb5edb94b871643fdbb2a71c98c7c7a26a770b9df229a02761b53ed598` |
| `build.sh` | `59114c121fe9d9ebfc09304c787a2fafbadb6af6a044a6bf09f4ed37b17abef2` |
| `verify_source_facts.py` | `f1252727e2b2fd90bb0768449cdcef93a3e8f7f268f291754fb86449e92ef2fc` |
| `schedule_cp_r8.txt` (emitted IR) | `1c294b145777002bf37badd218ab93ab09ef1a731730b80b5eb80f161a2acc36` |
| `source_facts.txt` | `8f62c3e942ac401c5aff6bc03c60f7b0493c236a4200074d907e1ab71afafa22` |

Input checksums for reference-v8 source files read are listed in `source_facts.txt`
(27 files, including `runtime_internal.hpp`, `cp_graph.cpp`, `collectives.cpp`,
`forward.cpp`, `runtime_ops.hip`, `rdma_fabric.cpp`, `reduce3.hpp`,
`halomesh_transport.h`, `PERF_LEDGER.md`, D01/D03 and upstream files).

## Limitations / open findings
- Host-only L3 prototype: no HIP compile/test, no graph capture probe, no device timing,
  no RDMA behavior; does not qualify decode/prefill, 100 tok/s, 8-session fairness, or
  parity. No engine patch applied; only source/spec facts and host model verified.
- Residual per-projection host ready observation remains (83/token); transport wire/
  collective protocol is abstracted as a credit-checked barrier (D03 covers wire detail;
  our simulator does not re-simulate individual WR/CQE rounds).
- Cross-rank failure propagation is modeled as global abort; real patch must provide it
  (transport timeout/health or shared abort) or wait release on peers is not immediate.
- Single in-order GPU stream only; dual-lane prefill/pipe (D01 `fence_stream`), multi-run
  FFN graphs, long-context graph path, and non-replicated decode need separate
  ownership/retire proof. Step-boundary quiescence must precede signal-bank reset.
- Copy traffic (2.38–38.0 MB/rank/token) and 166 guard-copy kernels are inherited from
  the existing captured execution and may dominate; static per-ring-offset binding could
  remove them but is not implemented or verified. Explicit ready release fence cost
  (83/token) is charged; it can be elided only if the runtime probe proves memop write
  release-to-system ordering.
- Prototype development bug preserved concisely: an early version of the new step-1
  failure control reused a 1-step reference digest table for 2 steps and segfaulted
  (out-of-bounds); fixed by building 2-step reference digests; no input files or engine
  sources touched. All final runs above passed after the fix.
- No self-approval; independent independent reviewer review and any future isolated target protocol
  (probe `CanUseStreamWaitValue`, batch-memop graph recording/order, pre-upload,
  bit-exact greedy/sampled parity, failure injection, interleaved A/B timing) remain open.
