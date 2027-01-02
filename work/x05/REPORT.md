# x05 — captured decode reduction path: verdict, patch and evidence

Assignment: map one actual reduction chain from reference-v8 to an executable
implementation suitable for later offline cross-compilation, removing per-projection
host submission waits while preserving per-reduction transport readiness checks,
retire order, rank-major numerical order and fail-fast behaviour.

## 1. Verdict

**The per-projection host submission wait cannot be removed.** Every candidate that removes it
is either unsound against the real source or costs more than it saves. I proved this with a
source-bound, executable model of one reduction chain that reproduces the real captured graph
exactly (334 CP nodes, 251 signal words, 1,443,840 wire bytes per token) and then injects each
candidate.

The first specific blocker is the transport contract, in four parts:

1. `hm_rdma_engine_acquire_ex` rejects a second acquire while `engine->in_flight`
   (`transport/src/rdma_fabric.cpp:3623`); `hm_rdma_engine_allreduce` requires `in_flight`
   (`:3797`) and clears it only on success (`:3919`, `:4251`). The public header documents
   the handle as single-threaded with serialized acquire/allreduce
   (`transport/include/halomesh_transport.h:10-12`). **At most one collective can be in flight,
   and the host must drive each one.**
2. `hm_rdma_engine_allreduce` is synchronous and host-posted: it posts the WQEs itself, waits
   for both peers' `data_done`, runs the host CPU `reduce3` (`transport/src/reduce3.hpp`)
   and returns. There is no submit-without-waiting entry point and no GPU-side trigger for the
   post. **The readiness check must precede the post, on the same host thread.**
3. The transport reads `tx` by NIC DMA from registered host memory; the GPU's `cp_transfer`
   copy-in is what makes those bytes valid. Posting earlier reads stale bytes. The shim's
   `drop_ready_check` control detects exactly this (output bytes differ from the reference).
4. The grant for projection k+1 is only known at acquire time. Removing the per-projection grant
   signal requires either delaying the GPU's release until after the next acquire, or predicting
   the grant. The model measures the first as **+86 modelled turns per token (+11.4 %)** and
   proves the second reaches an **ungranted dereference**, which weakens a check.

**Shipped smaller piece:** `x05_split_batch_node.patch` — split the `{write ready; wait done}`
batch-memop node into two ordered nodes. It is the one sound, bounded change on this path: it
removes the graph's reliance on the ops of one batch node executing in array order, which is the
entanglement that D93 flagged. Cost: **+83 graph nodes per token, 0 modelled turns, 0 bytes.**
It is a robustness change, **not** a speed change, and I do not claim one.

## 2. Artifacts (all under `work/x05/`)

| File | What it is |
|---|---|
| `PLAN.md` | written before implementation |
| `x05_shim.hpp` | CPU shim implementing the **real public transport ABI** (`halomesh_transport.h`) plus 7 verbatim source extracts, each verified byte-for-byte against reference-v8 |
| `x05_model.hpp` | source-bound model of the chain: program order, captured GPU node list, host phases, guards, signals, fail-fast |
| `x05_tests.cpp` | interleaving executor, bounded schedule search, negative controls, manifest |
| `x05_split_batch_node.patch` | the isolated patch (applies cleanly to the read-only input) |
| `verify_x05_facts.py` | re-reads only the two allowed inputs and checks every fact, count and verbatim extract |
| `run.sh` | rebuild and re-run everything on core 11 |
| `run.log` | recorded output of the run in this report |

[Local workflow details omitted.]
The tracked worktree source is unchanged.

## 3. The real chain, mapped

Program (`runtime/src/cp_graph.cpp:12-25`): 1 embed reduce + 40 layers x (attn, ffn) + 2 engram
(wait, reduce) = **85 calls, 83 reductions, 2 wait-only** (`kCpOps`, `runtime_internal.hpp:1240`).

Per reduction the host worker does (`CpProgram::progress`, `cp_graph.cpp:117-158`):
acquire -> validate -> `slots[i]={tx,result}` -> publish `acquired` -> **wait `ready`** ->
`hm_rdma_allreduce_signal` -> validate `done`.

Per reduction the captured GPU stream does (`CpProgram::reduce`, `cp_graph.cpp:102-115`):
`wait(acquired)` [1-op node] -> `cp_transfer` copy-in (guard `acquired`) ->
`{write ready; wait done}` [2-op node] -> `cp_transfer` copy-out (guard `done`).

### Exact comparison, baseline vs candidates

| | baseline | split_batch | drop_acq_wait | repoint_defer | predict_grant |
|---|---|---|---|---|---|
| CP graph nodes / token | 334 | **417** | 251 | 252 | 251 |
| signal words (bytes) | 251 (2,008) | 251 (2,008) | 251 (2,008) | **169 (1,352)** | 169 (1,352) |
| host signal publications / token | 168 | 168 | 168 | **86** | 85 + 1 step grant |
| GPU signal publications / token | 83 | 83 | 83 | 83 | 83 |
| copy kernels / token | 83 + 83 | 83 + 83 | 83 + 83 | 83 + 83 | 83 + 83 |
| wire bytes / token (rows=1) | 1,443,840 | same | same | same | same |
| result bytes / token (rows=1) | 931,840 | same | same | same | same |
| copy-in guard | `acquired[k]` | `acquired[k]` | `acquired[k]` | `done[k-1]` | step grant |
| per-projection GPU wait node | yes | yes | **no** | **no** (k>=1) | **no** |
| readiness check before post | yes | yes | yes | yes | yes |
| modelled makespan (turns, both threads) | **752** | 752 | 668 | **838** | 668 |
| GPU-blocked turns | 250 | 250 | 249 | **418** | 249 |
| verdict | sound | sound | **unsound** | sound but slower | **unsound** |

Byte cost is identical in every variant: the patch changes graph structure, never payload,
wire or result bytes. `cp_transfer` requires `bytes % 16 == 0`
(`runtime/src/runtime_ops.hip:5182`); `kHidden=5120` and `5*kHidden=25600` keep every CP
payload a multiple of 16 at every row count 1..16, so no tail path exists or is needed.

The 334/251/2,008 baseline figures are not my derivation alone: they match
`runtime/src/workspace.cpp:160` and `runtime/PERF_LEDGER.md` ("Hardware CP adds 2,008 bytes in
251 signal allocations"), and 417 matches D93's candidate node count.

## 4. Why each removal fails, with the executable evidence

**drop_acq_wait** (delete the `wait(acquired)` node, keep the guard). The GPU can reach copy-in
before the host publishes the grant. The bounded search reaches a **device error** (a spurious
guard rejection) for every ring depth tested; with no producer slack the run also loses byte
exactness. Correctness would depend on the producer kernels always outlasting the host's acquire
latency, which is unmeasured. That is a new unvalidated assumption, not a saving.

**predict_grant** (publish all grants before the graph runs). The bounded search reaches a
**copy-in into a slot the transport never granted**. The bytes still come out right, so this
control is only caught by the grant invariant — exactly the check the baseline provides and this
variant removes. Rejected: it weakens a check.

**repoint_defer** (copy-in guard = previous reduction's `done`; publish `done(k)` only after
`acquire(k+1)`). Sound: the bounded search finds no deadlock, no device error, no ungranted or
unproduced dereference, and bytes stay exact. But the deferral puts the next acquire on the GPU's
release path, and the model measures **+86 turns per token (752 -> 838, +11.4 %)** and **+168
GPU-blocked turns**. The +86 is one extra host step per projection and is independent of producer
duration (the same +86 appears with producer_turns = 40). Rejected: net negative.

Note the failure semantics this variant needs and the model implements: on any host failure the
*unpublished* pending `done` must be poisoned with `HM_RDMA_SIGNAL_ERROR`, or the GPU would be
released into a slot that was never granted. That is a real correctness obligation, not a detail.

**split_batch** (the shipped patch). Sound, 0 modelled turns, +83 nodes. It removes the graph's
dependence on the ops of one batch node running in array order. If they do not, the `wait(done)`
in the same node can block the `write ready` that precedes it, the host waits for a doorbell the
GPU never reaches, and the step dies on `wait_ready`'s 30-second deadline
(`runtime/src/collectives.cpp:66-80`). The model's `batch_ops_unordered` hazard probe deadlocks
the baseline and passes the split graph. **I could not verify HIP's actual batch-node op ordering
here** (no device, no HIP build, no network); the upstream statement that the ops of one batch node
run in parallel is quoted second-hand inside `cycle/d93/verify_source_facts.py`, which is an
allowed input. Treat the hazard as credible and unconfirmed, not as proven.

## 5. Falsifiable conditions for 3x

A change confined to this chain can give 3x decode only if

    83 * delta >= (2/3) * T_token     i.e.  delta >= 2 * T_token / 249

where `delta` is the per-projection time removed and `T_token` is the token time. A necessary
condition is that the **whole** per-projection chain (copy-in, ready write, host detect, post, NIC
round trip, host poll, CPU `reduce3`, done publish, copy-out) already costs at least
`(2/3) * T_token / 83`. This is directly measurable on target: instrument one projection of one
replay and read the chain time.

Two independent reasons the condition fails on the evidence I have:

- **Structural (baseline-independent).** The only sound removal of the per-projection submission
  signal *adds* one host step per projection to the GPU's release path. No schedule can turn a
  cost into a 3x gain.
- **Order of magnitude.** Using the archived B8-era solo prose rate (39.37 tok/s, ~25.4 ms/token)
  purely as an order-of-magnitude anchor — it is a different baseline and must not be used as a
  v8 measurement — the condition needs `delta >= 204 us` per projection, i.e. a per-projection
  chain larger than the entire producer budget of a layer. In the model the most any candidate
  removes is one GPU node per projection (84 of 752 turns, 11.2 %), and that candidate is the
  unsound one. 11.2 % of a chain that is itself a small fraction of a token is not 3x of a token.

## 6. Quantitative smaller contribution

The shipped patch is a robustness contribution with a measured structural cost and no measured
speed:

- removed: the graph's reliance on undocumented intra-node op ordering for the host-visible
  doorbell (a 30-second-timeout failure mode, if the ordering does not hold)
- added: 83 graph nodes per token (334 -> 417), 0 bytes, 0 signal words, 0 modelled turns
- unchanged: readiness check, retire order, rank-major order, fail-fast, timeouts, security

I am **not** claiming any tok/s change. No device was touched; every number above is a count of
graph structure or a count of modelled scheduler turns, and the report labels them as such.

## 7. Exactness and floating point

- The shim implements the real public ABI and reuses the source math verbatim: `rank_add`
  (first-NaN priority), `scalar_reduce`, `f32_to_bf16_rne`, `bf16_to_f32`,
  `ring_slot_reusable`, `credit_ok`, `shard_bounds`. `verify_x05_facts.py` checks all seven
  extracts byte-for-byte against reference-v8.
- The test's reference reduction is an **independent** implementation (tie rule derived from the
  BF16 rounding definition, NaN rule expressed as "quiet the first NaN operand"), so bit equality
  means two independent implementations agree. Comparison is exact, no tolerance.
- Special operands are covered: +-0, +-inf, subnormals, rank-distinct NaN payloads, both BF16 tie
  parities, inf-inf, overflow.
- The two-round modes are modelled shard by shard. Each element is reduced exactly once in
  rank-major order with a single BF16 rounding, so the result is bit-identical to the one-round
  reduce of the same dtypes; the model asserts this by construction and the full-program run
  exercises mode 3 on both engram calls.
- `-fno-fast-math -ffp-contract=off`; release FP semantics, no reassociation anywhere.

## 8. Negative controls and failure behaviour (all detected, all in `run.log`)

| Control | Detected how |
|---|---|
| `split_batch_unordered` (positive control) | must **not** fail: split graph completes, 31 nodes, bytes exact |
| `drop_ready_check` (post without observing `ready`) | output bytes differ from the reference |
| `assume_base_zero` (ignore the granted pointers) | output bytes differ |
| `batch_ops_unordered` (hazard probe) | baseline deadlocks; the split graph does not |
| `swap_rank_order` (`(p1+p0)+p2`) | output bytes differ (NaN payload priority) |
| `bf16_trunc` (truncate instead of RNE) | output bytes differ (odd tie) |
| `ready_error` (device writes `HM_RDMA_SIGNAL_ERROR`) | host fails fast, no deadlock |

Delayed failure at every position class (acquire at reduction 0 / middle / last, allreduce at
0 / middle / last, engram prefetch): the host fails fast, poisons every remaining signal, the GPU
terminates without hanging, and no ungranted or unproduced dereference occurs.

Ring wrap (`slots=2`, 83 reductions, 2 steps, 166 result copies), mixed pool offsets (0, 64,
4112) and asynchronous completion (9 combinations of peer-arrival and own-TX-completion delay,
up to 18 modelled poll turns) all keep byte-exact output with no deadlock.

Bounded schedule search over all interleavings with atomic host phases, 3 reductions, ring depth
2/3/4: baseline, split_batch and repoint_defer are sound (48/48/34 states); drop_acq_wait and
predict_grant are unsound (96/57 states reach the violation). Ring depth does not change the
reachable control states for D >= 2.

Boundary note: at `seq = UINT64_MAX` the ring credit need exceeds any `int64` peer value, so
`hm_rdma_ring_slot_reusable` can never return reusable. At 83 collectives per token that is
~2^63 collectives away and not a practical concern, but it is a hard ceiling, not a wrap.

## 9. What the model does not show

- **No device timing.** Turns are scheduler steps, not microseconds. 752 vs 838 turns is a
  structural ratio in the model, not a measured speed.
- **No HIP semantics.** `hipBatchMemOpNodeParams` op ordering, `hipStreamMemOpWaitValue64`
  release/acquire behaviour and graph replay cost are all unverified here.
- **The model's GPU stream is a node list, not kernels.** Producer duration is a parameter
  (`producer_turns`), not a measurement.
- The two-round transport path is modelled for final-byte equivalence, not for its internal
  striping, lane signalling or completion handling.

## 10. Assumptions and their status

| | Assumption | Status |
|---|---|---|
| A1 | the host publishes `acquired(k+1)` before the GPU needs it | plausible (producer >> acquire) but **unmeasured**; the wait node is what makes the design independent of it |
| A2 | the ops of one batch node execute in array order | **unverified**; the shipped patch removes the dependence |
| A3 | ring credit for the next collective is always satisfied (D >= 2, serial) | holds in the model for D >= 2; `replay` already rejects `fabric_slots < 2` |
| A4 | no collective other than the 83 reductions touches the fabric during a CP step | source-consistent: the engram allgather readiness predicate returns false while capturing (`engram_allgather.hpp:55`, called from `forward.cpp:399`); not exhaustively proven |

[Local workflow details omitted.]

The finding is not gfx1151-specific. The blocker is a transport API contract (one in-flight
collective, host-posted, host-reduced) plus a graph-capture guard structure. Any engine with the
same shape — host-driven collectives, a per-collective GPU grant signal, and a batched doorbell
node — has the same four blockers. Engines that post from the device (GPU-triggered doorbell,
device-side reduce) can remove the middleman, but that is a hardware/driver unlock and needs
owner approval, not a patch.

## 12. Smallest next implementation

Measure, on target, the per-projection chain time and the acquire latency for one replay. Two
numbers decide everything above:

1. If the chain time is far below `(2/3) * T_token / 83`, no change confined to this chain can
   reach 3x, and the decode budget belongs to the producer kernels.
2. If `acquire(k+1)` is cheap and never spins, the deferral cost collapses and `repoint_defer`
   becomes worth re-testing — with the pending-`done` poisoning obligation kept.

Second, if the CPU `reduce3` shows up in that measurement, the next bounded lever on this path
is moving the reduction to the GPU behind a new transport mode that publishes "peers arrived"
instead of "reduced". That needs a new kernel and a new mode constant; it is **not** attempted
here because it cannot be validated without a device.

## 13. Reproduction

```sh
cd work/x05 && sh run.sh
```

which is: `g++ -std=c++20 -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra
-I<reference-v8>/transport/include x05_tests.cpp -o x05_tests`, then
`taskset -c 11 ./x05_tests`, then `python3 verify_x05_facts.py`. One job, `ulimit -f 16384`,
no network, no device. `verify_x05_facts.py` prints the SHA-256 of every input and artefact it
checks, and the verbatim-extract comparison. It reads only the two allowed inputs; the D93
verifier reads `cycle/d01`, `cycle/d03` and `cycle/upstream`, so it is deliberately not run.

Result of the recorded run: `PASS (0 failing checks)`, 171 lines in `run.log`; verifier
`checked_files=20 failures=0` in `verify.log`.

## 14. Dependencies and dissent

- I do not adopt D93's accounting that 83 host waits are "removed". The host must still observe
  `ready` once per projection, because the post is a host call inside a synchronous, single-in-flight
  API. D93's own `residual_ready_observations` counter is one per projection per rank, which is
  the same observation.
- D93's candidate node count (417) does map exactly to the real source, and I adopted the split it
  implies — but as a robustness change, not as a wait removal.
- Nothing here is merged, approved or deployed, and no cluster node was touched.
