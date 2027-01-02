# D68 plan: compose d62 spec telemetry + d66 step profile on reference-v8

## Current full path / cost (reference-v8 + two patches)
- d62 (`30c9841f…`, 4 files) adds rank-0 opt-in spec telemetry: host `begin_step`/`finalize_step_queued` wall + `HostPhase` Draft/Verify/Proposal/Rollback clocks, per-stream acceptance records, 128-step periodic aggregate + drain over a dedicated AF_UNIX SEQPACKET fd. Off path: pointer check, no clock/alloc/send.
- d66 (`0f7460b8…`, 8 files) adds opt-in per-step host+GPU stage profiler: `StepScope`/`StageScope` frames, one `hipEventRecord` per stage (pool 8192), end-event `hipEventSynchronize` in `seal_step` for GPU clock, host/GPU exclusive+union/overlap/gap accounting, graph capture/replay properties, 128-step stderr summary. Off path: `step_prof()` null check, no clock/event/alloc.
- Both touch `engine.cpp` (`runtime_options`, `run_step`), `forward.cpp` (`forward_execute` sampling/rollback/proposal/emit), `runtime_internal.hpp` (includes, `Engine`, `DecodeGraph`/`SeqState` fields).

## Work to remove / reduce
- Resolve overlapping hunks by hand (runtime_options env parse, run_step lifecycle, forward_execute nested scopes), keeping each feature's conditions and cadence.
- Fix d66 inner sampling `{}` scope hiding d62's `remaining` needed by the post-rollback complete_stream block; hoist per-run `remaining` next to `decision`.
- Place profiler `finish_publication` inside each run_step branch after d62 `stamp_end` so telemetry wall timing is not extended by profile publication.
- Add in-tree `test_spec_telemetry` CMake target (test source verbatim from cycle d62) beside d66's `test_step_profile`; no source/header trimming unless proven dead.

## Assumptions
- `../reference-v8` is the only baseline; d62/d66 diffs are exact inputs with hashes above.
- Composition adds no ABI/export change: `kernels/runtime/include/halomesh_runtime.h` and `runtime.map` unchanged; new fields live in internal `Engine`/`SeqState`/`DecodeGraph`.
- Both opt-ins remain independently switchable; invalid env values reject startup as before.
- Host suites use fake clocks/events; no GPU build or target run in this task.

## Conditional end-to-end opportunity and counterargument
- Opportunity: one run yields telemetry per-stream acceptance/rejection + host phases and profiler per-stage host/GPU + gap/overlap, with independent 128-step records to socket/stderr. No new telemetry sync; off path unchanged.
- Counterargument: when profiler GPU clock is on, `seal_step` synchronizes the end GPU event inside forward_execute; telemetry's end stamp (after forward returns) absorbs that stall plus event-record overhead, and telemetry HostPhase clocks sit inside profiler frames, inflating host stage/gap numbers. Combined-on timing is diagnostic, not the performance baseline.

## Minimal disproof
- Apply combined delta to a fresh reference-v8 copy, compile/run both suites under GCC + Clang, syntax-check all 4 modified TUs under both compilers, run telemetry JSONL validator on `--dump-json`. Any missing marker/condition, compile failure, suite failure, or validator failure falsifies the composition.

## Exactness
- No target math, sampling, reduction, graph, sync or fallback semantics changed; only instrumentation wrappers/counters and test target added. Hoisting `remaining` preserves value/initialization per run. No target math changes in d66 capture guards (only profiler notes).

## Independent validation
- Reproduce from clean scratch via `combined_delta_vs_v8.patch`; test logs/checksums in REPORT. Independent independent reviewer review and later GPU parity/perf gate remain required; this report does not approve.

## Future isolated hardware protocol
- Dev build with both CMake targets + full host suites green; then three modes on gfx1151 cluster: off/off baseline, telem-only, profile-only, both-on (D68); 4 warmups + timed steps, fixed plan shapes, compare wall/stage/phase, socket vs stderr emission, and verify disabled overhead via identical token/parity; never compare GPU timings with profiler end-event sync on.

## Retention and fallback experiment
- Keep env flags independent and both headers header-only so either feature can be disabled if it perturbs timing. Fallback: standalone d62/d66 patches remain applicable to reference-v8 (both dry-run clean separately); combined patch is additive and can be dropped without ABI impact. Retain only if fresh-apply + both full suites + syntax pass and independent reviewer accepts conflict choices.
