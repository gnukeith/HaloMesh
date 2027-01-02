# F05 review plan (read-only reviewer, CPU 7)

## Lane
Independent review of `review/cycle/combined_delta_vs_v8.patch`
(sha256 4702d5449d4f8950ce1be18bd3aeae80ee96f7306e4518b279c836d799720a9c)
against a fresh `../reference-v8`. Scope: interaction of the new per-step
profiler (`step_profile.hpp`, `HALOMESH_STEP_PROFILE`) with the new
speculative counters (`spec_telemetry.hpp`, `HALOMESH_SPEC_TELEMETRY`) inside
the composed engine/forward/collectives/dspine2 changes. The standalone
telemetry implementation is owned by another reviewer and is only read here to
the extent needed to judge the composition.

## Current full path / cost being examined
`hm_engine_step` (rank 0) -> `step_plan_build` -> `step_plan_broadcast` ->
`execute_and_clear_images` -> `forward_execute` -> `target_layers` ->
`target_stage`/`dual_prefill` -> `snapshot_publish`. New work inserted:
(a) `StepScope`/`StageScope`/`LaneScope`/`CaptureSuppressGuard` frames,
(b) `spec_telem::HostPhase` timers, (c) `add_stream`/`complete_stream`
verifier bookkeeping, (d) `seal`/`finish_publication` split,
(e) `finalize_step_queued` + `maybe_emit_periodic_queued` + `maybe_emit_step_profile`.

## Work I intend to remove / questions to settle
1. Does a profiling fault change serving outcomes? (seal -> `HM_ENGINE_E_HIP`?)
2. Is publication correct on success, failure, early exit, and worker ranks?
3. Do the two accounting systems attribute the same wall interval, or can a
   reader compare them and be misled?
4. What does the disabled path actually cost, and does it touch a clock/event/alloc?
5. Is any `StageScope` able to record a GPU event on a capturing stream?
6. Are the shared profiler's non-atomic members reachable from two threads?
7. Are `kMaxFrames`/`kMaxGpuEvents` adequate for an 8192-row step, and does
   exhaustion degrade safely?
8. Deterministic math: exclusive/union/gap/overlap; decision vs token agreement.

## Assumptions
* No HIP on this host. GPU claims are argued from source plus a fake-event
  harness; they are labelled L1/L2, never L4+.
* `forward.cpp`/`engine.cpp` cannot be compiled host-side, so the scope
  nesting is replicated verbatim in the harness rather than executed.
* `../reference-v8` and the patch are read-only inputs; all edits are in
  `work/f05/`.

## Conditional end-to-end opportunity
None claimed. This is a correctness/attribution review, not a speed proposal.

## Counterargument to my own lane
A reviewer could say the profiler is opt-in and diagnostics may fail loudly.
That is a defensible position for *startup*; it is not defensible for
converting a `hipEventSynchronize` fault into `fabric_fatal` on a live rank,
because the flag is per-step and the failure is not attributable to inference.

## Minimal disproof
A host harness that drives the real headers with a scripted clock and fake
event ops and shows, for each claim, either the expected invariant or its
violation. Anything the harness cannot reach is reported as unverified.

## Exactness
No change to weights, precision, sampling or token order is proposed or
expected; the review only checks whether the patch can alter step outcomes.

## Independent validation
Host-only, `taskset -c 7`, one job, synthetic data, no sockets opened, no
[Local workflow details omitted.]

## Future isolated hardware protocol
On a spare rank: run 1 step with `HALOMESH_STEP_PROFILE=1` and a deliberately
failing event op, and confirm whether the step status degrades. Not run here.

## Retention and fallback experiment
If the seal-failure mapping is confirmed, the fallback is to publish a
`profile_failed` counter and return `HM_ENGINE_OK`; that is a one-line change
in `finish()` and needs no other edit.

## Deliverables
`work/f05/PLAN.md`, `work/f05/tests/f05_interaction_test.cpp`,
`work/f05/tests/run.sh`, `work/f05/REPORT.md`.
