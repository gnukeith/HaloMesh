# ma9 PLAN — minimal repair of the y15 greedy DSpine2 tail gather

Assignment: repair the pinned y15 candidate (cycle/pinned/y15), incremental patch + host tests
that a real caller can run. Inputs: pinned/y15, compare-v1/{a123,d134}, V=../reference-v8/kernels.
[Local workflow details omitted.]

## 1. Decision and defect
y15 replaces the greedy tail's dense FP32 score allreduce with a one-round gather of
rank-owned shortlist scores to rank 0. Two blind reviews (a123, d134) both BLOCK it:
(a) two host compile failures, (b) the host reads the sharded score kernel's pinned output
before that kernel has completed, so a draft can be chosen from unfinished or previous-step
bytes. (b) is the defect I repair; (a) is required to make anything buildable.

## 2. Current full path and cost (per tail step j, greedy, 3 ranks, zero-copy)
launch sharded score kernel on the stream ops::set_ctx() bound
-> [y15: NO producer wait] -> host count/offset scan (replicated state)
-> host pack of owned scores -> RDMA byte-slice gather -> rank 0 reconstruct
-> rank 0 selects -> inline agreement -> peers adopt.
Stock path instead: launch -> F32HostReduction::finish -> sync_producer (host wait)
-> dense allreduce -> memcpy result to the pinned slab -> every rank selects.
So y15 deleted exactly one host wait per step and with it the only producer->consumer edge.

## 3. Work to remove / add
Add (repair): one explicit producer barrier per step, on the stream the kernel actually ran
on, before the first read or overwrite of the pinned score slab, on every rank, with the
stock status (HM_ENGINE_E_HIP) on failure and no read on failure.
Remove: nothing in y15's wire or math. Two compile blockers only.
Deliberately NOT in this patch (documented, coordinator decision): protocol/version bump for
the 68->72 byte StepAgree, TLS scratch scrubbing at teardown, capability-cache comparison,
digest completeness, hipHostMallocMapped question, pending-count-before-validation.

## 4. Assumptions
A1 ops::set_ctx binds the score kernel's stream; dspine2_draft_batch re-binds it to e.stream
   at entry (dspine2.cpp:1524), so today producer == e.stream, but that is implicit.
A2 The host is the only consumer of the pinned slab in the greedy path (pack + reconstruct),
   so a host-side wait on the producer stream is the complete dependency.
A3 Transport returning OK means every advertised slice was delivered.

## 5. Conditional end-to-end opportunity (no measurement claimed)
Speed is not measurable here (no device, no link). Conditional form only: for exposed
fraction f, phase speed s and added normalised overhead h at fixed overlap, total ratio is
1/(1-f+f/s+h). The repair adds h = 0 syncs relative to stock (stock already waits once per
step) and h = +1 sync relative to the broken y15 candidate. That one wait is the price of
correctness, not a speed trade.

## 6. Counterargument
"The wait is redundant because g_stream == e.stream." Refuted by construction: the wait must
be expressed on the producer stream, not on e.stream, or the gpu-spin flag inside
sync_producer (queued on e.stream) can fire before a producer on another stream finishes.
forward.cpp:2034 binds lane.stream, so the two are not guaranteed equal by the type system.

## 7. Minimal disproof (what would make this repair wrong)
D1 A run where the producer is still in flight and the repaired path still consumes the slab.
D2 A run where the producer stream differs from e.stream and the repaired path waits on the
   wrong stream (parity loss).
D3 A barrier failure that does not surface HM_ENGINE_E_HIP.
D4 A rejected call (bad shape / ineligible / oversized) that syncs anyway or reads anyway.

## 8. Exactness
No arithmetic change: dspine2_greedy_canonical, pack, reconstruct, select and agreement are
untouched. The barrier is a pure ordering edge, so greedy and sampled outputs are bit-identical
to the pre-repair candidate whenever the pre-repair candidate was correct.

## 9. Independent validation (host, core 8, one job)
- host syntax gate of the real repaired dspine2.cpp / collectives.cpp / runtime_internal.hpp
  with declaration-only accelerator stand-ins (not a HIP build): base OK, candidate fails
  twice, repaired OK.
- real-caller host tests compiling the real repaired headers plus verbatim-extracted
  select/agreement, driving the real dspine2_greedy_gather_step through the tail call
  sequence, with controls: ordering fault, every depth, cancellation, single-stream,
  streams-differ parity, E_HIP propagation, rejected-call no-sync, sampled regression.
- negative control: the same harness against the unrepaired candidate must fail.

## 10. Future isolated hardware protocol (not authorized here)
Matched A/B on the same pin with a real producer wait, native weights, guard active,
identical histories, greedy and sampled parity, four-dimensional contract. Needs a
separately authorized run; nothing here may be read as a measured speed.

## 11. Retention and fallback
Fallback is a homogeneous revert to pinned y15 base (dense allreduce), which is the stock
path and already bit-exact. The repair is a small additive patch on top of the candidate, so
rollback is "drop repair.patch and re-pin base".
