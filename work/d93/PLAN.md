# D93 PLAN — compiled GPU doorbell schedule replacing per-projection producer waits

## Scope / safety
- Writes only `work/d93/` in this worktree. Read-only inputs: cycle `d01/`, `d03/`,
  `upstream/`, `../reference-v8/kernels/`, `frontier.md`, `brief.md`.
- Host-only C++/Python prototype. No hardware, HIP/Cargo builds, services, network,
  installs, deployment, or global config edits. Run one job at a time pinned to CPU 11
  with `ulimit -f 16384` and bounded memory.

## Current full path and cost (source-grounded)
Reference-v8 defaults: `hip_graphs=true`, `cp_graph=false`, `gpu_spin_sync=true`,
`rdma_zero_copy=true`, `pingpong=true` (`engine.cpp:1139-1215`, `runtime_internal.hpp:1530`).
On the active decode path for one slot ending within 512 tokens, 80 stage graphs are
replayed (`PERF_LEDGER.md:12`), and every projection runs a host-blocking
`OutputReduction::finish` (`collectives.cpp:432-470`) / `reduce` (`collectives.cpp:472-533`):

- 1 wait: `embed_rows` (`forward.cpp:2062-2092`).
- 80 waits: 40 layers × 2 stages (`target_stage`, `forward.cpp:1839-2008`; graph branch
  at ~1938-1984, `finish` at 1982).
- 2 waits: Engram layers `{1,14}` (`apply_engram`, `forward.cpp:368-505`; lane 471
  `allreduce_f32_to_bf16`).
- Total per token: **83 per-projection producer waits** (38 normal layers ×2, 2 Engram
  layers ×3, embed ×1). A separate step-end head argmax readback wait (`forward.cpp:2322`
  → `readback_args` `forward.cpp:508-516`) and inline pick exchanges are not projection
  reductions.

Each wait: GPU producer writes mapped slot/scratch → `k_signal_seq` kernel
(`runtime_ops.hip:925-934`: `__threadfence_system()` + system-scope release store) →
host spins on coherent flag up to 20 ms, fallback `hipStreamSynchronize` (`collectives.cpp:122-153`)
→ synchronous `hm_rdma_engine_allreduce` → next host graph launch. D01
(`d01_drop_consumer_fence.patch`) already deleted the consumer event fences
(`record_consumed`/`retire_*`) because a producer fence on the in-order stream drains
prior reads; the remaining waits are these producer waits. Step thread is serialized
with GPU and transport per projection.

Existing captured execution (`HALOMESH_CP_GRAPH=1`, `CpProgram`, `cp_graph.cpp`):
- 85 calls: 83 reduce calls + 2 Engram wait-only calls (`cp_graph.cpp:12-25`,
  `runtime_internal.hpp:1240`). Reduce call shapes: embed `5120` bf16-in, per normal
  layer attn `5120` bf16-in + ffn `5120` fp32-in, plus two Engram `25600` fp32-in.
- 251 HSA signals = 3×83 + 2 (`cp_graph.cpp:57`, `PERF_LEDGER.md:97`).
- Host `CpProgram::progress` (`cp_graph.cpp:117-156`) sequentially acquires a slot,
  sets `acquired=1`, **host `wait_ready(ready)` per projection (83 waits)**, runs
  synchronous `hm_rdma_allreduce_signal` and publishes `done`, plus 2 host
  `prefetch->wait` waits. GPU nodes per reduce: `wait acquired` batch-memop; guarded
  `cp_transfer` input→tx; combined `{write ready, wait done}` batch-memop node
  (`cp_graph.cpp:58-74`, count=2 ops); guarded `cp_transfer` result→output. Copies are
  required because transport slot pointers in `slots[i]` are filled per replay.

## Work to remove / replace
- Replace the host-blocking per-projection producer wait (`sync_producer` spin on active
  path; `wait_ready(ready)` in the captured transport loop) with a **compiled schedule**
  of GPU doorbell/event dependency nodes for the existing captured execution
  (85-call CpProgram; same 83 projection points apply to active path):
  per projection GPU nodes `wait acquired (credit)` → `guard-copy input→tx` →
  `publish ready (system-scope release doorbell)` → `wait done (GTE, error-releasing)` →
  `guard-copy result→out`; transport scheduler entries `acquire/credit` →
  `grant acquired` → `observe ready` → `reduce (rank-major)` → `publish done`.
- Split the combined `{write ready, wait done}` batch node into two stream-ordered nodes.
  Upstream FreeToken (`gpu_sync_hip.cpp:142`) states batch-node ops run in parallel and
  issues writes in separate nodes so ordering holds; charge +1 node/projection.
- Make buffer-retirement / credit ordering an explicit compiled edge, keep D01's
  zero-consumer-event result, but prove the edge (single stream: producer doorbell for
  `i+1` is after result copy for `i`; slot `i-D` retirement only after that edge) and
  supply a negative control where retirement is premature.
- Preserve exact rank-major reduction `((p0+p1)+p2)` with first-NaN priority and
  BF16 RNE (`reduce3.hpp:14-37`, `rdma_fabric.cpp:1839-1848`), failure publication
  (`HM_RDMA_SIGNAL_ERROR = UINT64_MAX`, `halomesh_transport.h:486`; GTE wait releases,
  exact-1 guard rejects, abort sets all future signals to error), and transport slot
  credit ownership (`hm_rdma_ring_slot_reusable`, `rdma_fabric.cpp:1767-1779`; default
  ring depth 8 `HM_RDMA_RING_DEPTH`, `halomesh_transport.h:66`).

## Assumptions
- Geometry/modes from reference-v8 (`kHidden=5120`, `kLayers=40`,
  `kEngramLayers={1,14}`; `bf16_mode` `runtime_internal.hpp:144-149`).
- In-order GPU stream; system-visible mapped signals with acquire/release; batch-memop
  GTE wait releases on `UINT64_MAX`; `cp_transfer` guard exact-equality check
  (`runtime_ops.hip:941-958`); transport ring depth D>=2.
- **Residual**: with CPU-driven libibverbs transport, one GPU→host ready observation per
  collective remains on the transport scheduler unless the NIC/hardware consumes the GPU
  doorbell directly. The prototype removes the transport API's host-blocking wait and
  per-projection host launch coupling, not all synchronization; counts are reported as
  "host blocking waits removed" vs "GPU dependency nodes / ordering edges added."
- No hardware latency is assumed. Cost accounting is structural (node/edge/fence counts)
  plus symbolic break-even; any synthetic sweep is labeled as hypothesis, not measurement.

## Conditional end-to-end opportunity and counterargument
- Let T = compute + transport + host overhead per token; removing host overhead H_total
  caps speedup at T/(T-H_total). For 3x decode from this lever alone, H_total/T >= 2/3.
  Without target measurements H_total is unknown; if host overhead is much smaller, this
  is a latency/CPU-pinning cleanup, not a 3x lever. Falsifiable measurement protocol is
  listed below.
- Counterargument: sequential layer dependency means compute and transport still
  serialize; 83 ready observations remain; added doorbell/wait/fence nodes and (in the
  existing captured path) 166 guarded copy kernels may cost more than saved host waits.
  In-graph waits can also block graph launch before the host worker releases them
  (FreeToken `graph.py:105` warns `cuGraphLaunch` can block behind a graph stream WAIT
  and deadlock if release happens only after launch returns); memop waits have no
  timeout on CUDA/HIP (exllamav3 `moe_handoff.cu:69`), so failure sentinel/abort
  publication is mandatory.

## Minimal disproof
- Any valid-schedule run that diverges bitwise from reference, deadlocks, violates
  credit ownership/retirement, or fails to publish failure to all ranks falsifies the
  design. Any reduction that still performs a host-blocking wait per projection or
  cannot run with ring depth D>=2 falsifies the claim. Each negative control below must
  be detected; a valid run must pass all checks.

## Exactness
- Independent reference reduction: rank-major `rank_add(rank_add(p0,p1),p2)` where
  `rank_add(a,b)= a!=a ? a+a : a+b`; BF16 widening by high-half shift and RNE rule with
  NaN quieting matching `rdma_fabric.cpp:1832-1848`; prototype compiled with
  `-O2 -std=c++20 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror`.
- Special operands: ±0, ±inf, subnormal, distinct-rank NaN payloads, BF16 ties,
  inf−inf, overflow; all 4 mode classes exercised at rows {1,2,4,8,16}. Guard semantics
  and failure publication checked across all ranks and every projection.

## Independent validation
- Bounded exhaustive state-space checker (no timestamps, all interleavings) over small
  N and ring depth D=1..4: no reachable deadlock for D>=2, failure paths terminate,
  D=1 deadlock, premature-retire fault reaches corruption. Inductive argument for N=83,
  D>=2 (per-projection edge index strictly decreases; explicit weak-fairness/transport
  completion-or-error assumption stated, not silently assumed).
- Blind reviewer test: host binary/schedule dump + REPORT can be checked independently;
  source fact script rechecks read-only reference-v8 counts/lines/checksums.

## Future isolated hardware protocol (not run here)
- On a dev/build target (not compute nodes): prober for
  `hipDeviceAttributeCanUseStreamWaitValue`, batch-memop ordering/graph record behavior,
  graph upload; 3-rank short-context decode rows 1..16 with exact greedy parity and
  sampled-seed parity vs baseline, failure injection at every projection; interleaved
  ≥5 A/B runs frozen clocks/power measuring per-token decode latency (p50/p99, slowest
  stream), host CPU, and timestamps decomposing H_total (host wait/launch) vs transport
[Local workflow details omitted.]

## Retention / fallback experiment
- Keep baseline path behind flag; schedule is retained only if prober supports required
  memops/graph upload, bit-exact parity holds for every shape/failure case, and A/B gate
  shows no regression. Fail closed to baseline for unsupported capture/runtime; never
  silently fall back from RDMA. Prototype emits baseline/candidate node/dependency diffs.

## Artifacts
- `work/d93/PLAN.md` (this file)
- `work/d93/d93_schedule.cpp` — host-only compiler + simulator + bounded checker + controls
- `work/d93/build.sh` — pinned compile command (outputs binary in `work/d93/`)
- `work/d93/verify_source_facts.py` — read-only source line/count verification
- `work/d93/schedule_cp_r*.txt` / `schedule_stats.txt` — emitted compiled schedule + metrics
- `work/d93/REPORT.md` — results, commands, checksums, limitations, upstream comparison
