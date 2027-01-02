# x05 — captured decode reduction path: remove the per-projection host submission wait?

Assignment: map **one actual reduction chain** from the reference-v8 runtime to an
executable implementation suitable for later offline cross-compilation, removing
per-projection host submission waits while preserving per-reduction transport
readiness checks, retire order, rank-major numerical order and fail-fast behaviour.
D93 supplied a host-only compiled schedule; this cycle must bind it to real source calls
or refute it. Read-only inputs: `reference-v8/kernels`, `cycle/d93`. Output: `work/x05`.

## 1. Current full path and cost (measured from source, not assumed)

Captured decode path = `CpProgram` (`runtime/src/cp_graph.cpp`), enabled by `e.cp_graph`
(`runtime_internal.hpp:1523`, default **false**; `engine.cpp:1207`), used at
`forward.cpp:2161` for `shape >= 0` (rows 1..16, `kDecodeRows`).

Program (`cp_graph.cpp:12-25`): 1 embed reduce + 40 layers x (attn reduce, ffn reduce)
+ 2 engram (wait, reduce) = **85 calls: 83 reductions, 2 wait-only** = `kCpOps`.

Per reduction the **host** worker (`CpProgram::progress`, `cp_graph.cpp:117-158`) does:
`acquire_ex` -> validate -> `slots[i]={tx,result}` -> `store acquired=1` ->
`wait_ready(ready)` + `valid_signal` -> `hm_rdma_allreduce_signal` -> `valid_signal(done)`.

Per reduction the **GPU** captured stream (`CpProgram::reduce`, `cp_graph.cpp:102-115`) is:
`wait(acquired)` [1-op batch node] -> `cp_transfer` copy-in (guard=`acquired`) ->
`{write ready; wait(done)}` [2-op batch node] -> `cp_transfer` copy-out (guard=`done`).
Node count = 4*83 + 2 = **334**; signals = 3*83 + 2 = **251** (2,008 B, matches
`workspace.cpp:160` and `PERF_LEDGER.md`).

Byte cost per token, rows=1 (`bf16_mode`, `runtime_internal.hpp:144-149`):
embed/attn = 5,120 elems BF16 in -> 10,240 B wire, 10,240 B out (mode 5);
ffn = 5,120 elems FP32 in -> 20,480 B wire, 10,240 B out (mode 6);
engram = 25,600 elems FP32 in -> 102,400 B wire, 51,200 B out (mode 3, two-round).
Rows >= 7 flips ffn/attn to the two-round prefill modes.

Transport contract (`transport/include/halomesh_transport.h:10-12`, `rdma_fabric.cpp`):
handle is single-threaded, **caller serializes acquire/allreduce**; `acquire_ex` rejects a
second acquire while `in_flight` (`:3623`); `allreduce` requires `in_flight` (`:3797`),
posts, waits both peers' `data_done`, runs the **host CPU** `reduce3`
(`reduce3.hpp`), publishes `done`, clears `in_flight` (`:3919` / `:4251`).

## 2. Work I intend to remove

Target: the per-projection host<->GPU submission handshake. Candidates, in order:
(a) drop the GPU `wait(acquired)` node and its host store; (b) re-point the copy-in guard
at the previous reduction's `done`; (c) defer `done(k)` until after `acquire(k+1)`;
(d) pre-publish grants at step start; (e) split the `{write ready; wait done}` batch node.

## 3. Assumptions I am testing, not assuming

A1 the host publishes `acquired(k+1)` before the GPU reaches it (producer time >> acquire
latency) — this is what makes the wait node "free" today.
A2 HIP executes the ops of one `hipBatchMemOpNodeParams` node in array order.
A3 ring credit for the next collective is always satisfied (D >= 2, one in flight, serial).
A4 no collective other than the 83 reductions touches the fabric during a CP step.

## 4. Conditional end-to-end opportunity and counterargument

If the removed handshake were on the critical path, 83 removals/token would matter.
Counterargument to test: in steady state the GPU is busy in the producer kernels while the
host acquires, so `acquired` is already satisfied; the only host work *on* the critical
path is ready-detect + post + NIC + poll + CPU `reduce3` + done-publish, none of which is
a wait I can delete. 3x needs 83*delta >= (2/3)*T_token; the necessary condition is that the
whole per-projection chain exceeds (2/3)*T_token/83.

## 5. Minimal disproof

A CPU shim of the real contract, driven by an interleaving executor, that (i) reproduces the
baseline graph and bytes exactly, (ii) injects each candidate removal and shows the specific
failure it causes, (iii) enumerates interleavings for small N to show no deadlock and that
the grant invariant holds. If a candidate passes all of that, it is a real patch candidate.

## 6. Exactness

Reuse the verbatim source math (`rank_add` first-NaN priority, `scalar_reduce`,
`f32_to_bf16_rne`, `shard_bounds`, `ring_slot_reusable`). Compare against an independent
rank-major reference on special operands (+-0, +-inf, subnormals, distinct NaN payloads,
RNE ties, inf-inf, overflow). No tolerance: bit equality.

## 7. Independent validation

`verify_x05_facts.py` re-reads the read-only inputs and checks every source fact, count and
verbatim extract this work relies on. It must not read outside the two allowed inputs.

## 8. Future isolated hardware protocol (no device here)

On target: measure per-projection chain time and the acquire latency; run a canary replay that
detects a spurious guard rejection; compare baseline vs candidate with >= 5 interleaved runs.

## 9. Retention and fallback experiment

No fallback is added anywhere. If a candidate only works by weakening a check or by delaying
the GPU, it is rejected and the counterexample is kept.
