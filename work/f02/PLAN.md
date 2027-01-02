# F02 blind review plan (cycle/d62 speculative telemetry vs ../reference-v8)

Role: independent read-only reviewer. Scope: does the optional speculative telemetry in
cycle/d62 (delta_vs_v8.patch, SHA256 30c9841f242098bcfb035e23fb8029d2dbdf6d84f7a21f696760f602555be417)
directly and completely count proposed / accepted / committed / verification / costs /
survival / rejection / waste / rollback / channel loss / terminal health, and what does it cost
on the critical path and when disabled.

## Current full path / cost under review
rank-0 `run_step` -> `forward_execute` -> per-run verify/rollback/emit -> `finalize_step_queued`
-> `maybe_emit_periodic_queued`; drain + `stop_output` in `engine_release_fabric`.
Telemetry state is one heap `SpecState` created only by `configure(true, ...)`; output is one
inherited unnamed AF_UNIX SOCK_SEQPACKET fd, one non-blocking `send` per record, no writer thread.

## Work to remove (what a defect would be)
Any counter that is not derived from an observed engine fact, any counter that is clamped or
dropped without an external marker, any per-step cost that is not bounded and disclosed, and any
claim in the header comment that the emitted stream cannot support.

## Assumptions
Engine facts taken from ../reference-v8 sources read directly (runs grouping, row flag bit1 =
"emit logits", TokenSink::emit, kMaxDraftBlock = 8, HM_STEP_MAX_SLOTS = 256, plan validation).
No engine build is possible here (HIP/RDMA absent); the header is self-contained, so it is
exercised directly with synthetic engine-order drivers.

## Conditional end-to-end opportunity / counterargument
If every count is observable and cheap, the patch gives the first per-stream acceptance,
survival, waste and rollback evidence for the speculative path. Counterargument: if records are
built and sent on the step thread, or if failed/clamped streams vanish from the aggregates, the
numbers would be both expensive and biased, and no L2/L3 evidence should be promoted from them.

## Minimal disproof
Drive SpecTelemetry in exact engine call order over depths 0..8, all-accepted / rejected at every
depth / truncated / EOS / plain / cancel / failed / generation reuse, and assert independent
identities (per-position sums, slot sums, by_S sums, outcome sums, waste, loss ledger). Then
force backpressure and a dead peer on an anonymous socketpair and check what stays observable.

## Exactness
No token values may leave the process (header claims counts only); no weight, precision or
sampling semantics are touched by this patch, so parity is out of scope except that telemetry
must not alter the emitted token sequence (it is read-only w.r.t. engine state; verified by
inspection of the call sites).

## Independent validation
Own tests only, work/f02/src, g++ -std=c++20 -O2 on taskset core 14, one job, no network,
no listeners, anonymous socketpair only, alarm-bounded.

## Future isolated hardware protocol
Not applicable to a review role; if the patch is accepted, the enabled-path cost measured here
must be re-measured on a dev build of the real runtime with the four-dimensional contract
(TTFT, decode tok/s, cold prefill, parity) before any cluster use.

## Retention / fallback
Findings only; no source change outside work/f02. Negative findings are preserved.
