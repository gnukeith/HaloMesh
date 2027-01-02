# d98 preliminary review plan — HeadProjection logits pointer initialization

## Scope and owned paths
[Local workflow details omitted.]
Read-only inputs: sibling `reference-v8/kernels` plus patches applied in order from v8 root (`combined_delta_vs_v8.patch`, `f08_spec_telemetry.patch`, `f10_delivery_honesty.patch`, `d90/minimal_fix.patch`, `frontier-review/init-logits.patch`). Patched scratch tree: `work/d98/tree/`.
Writable path: `work/d98/` only. No changes to actual engine, no HIP/Cargo/network/target/agents. CPU tests pinned to core 2; `ulimit -f 16384`; bounded memory.

## Current full path and cost
Last patch initializes three `const float *logits` locals to `nullptr`:
- `kernels/runtime/src/forward.cpp:2412` (`HeadProjection::prepare`, greedy chunk loop)
- `kernels/runtime/src/forward.cpp:2436` (`HeadProjection::sample`)
- `kernels/runtime/src/forward.cpp:3338` (spec-verify general multi-row window)

Root path under review: `HeadProjection::load` (`forward.cpp:2365-2382`) resolves a balanced chunk via `head_chunk` (`runtime_internal.hpp:901-911`), optionally gathers non-contiguous rows through `group_start_dev`, projects `current.count` rows with `linear_bf16_to_f32` into `e.index_logits`, and assigns `logits = e.index_logits + (row-current.first)*e.w.head_rows` on its only `HM_ENGINE_OK` return. `prepare` reads `current.count` rows through `ops::logits_local_argmax`; `sample` passes `logits` to `sample_row`; the multi-row site caps `g` by `avail = current.count - (row-current.first)` and leaves chunk switching to `load`. Work to remove: none in the engine; review artifacts stay under `work/d98/`.

## Assumptions to test
1. The `maybe-uninitialized` diagnostic is an interprocedural false positive after profiling scopes made `load` an out-of-line/out-parameter call, not a hidden success path leaving `logits` unset.
2. On every reachable `HM_ENGINE_OK` path, `logits` is non-null (given a live workspace), inside `e.index_logits`/its chunk, covers `current.count` (or `g <= avail`) rows, and never past-end.
3. `current` chunk metadata and `e.index_logits` cannot go stale between projection uses in one `forward_execute` step (no reachable writer between calls; error paths abort).
4. `nullptr` initialization only converts hypothetical future contract breaks from UB/garbage to null; check whether sites 1/2/3 detect null and whether this weakens `-Werror` protection.

## Conditional end-to-end opportunity and counterargument
A review artifact can compile a bounded CPU extraction that includes the real `head_chunk`/`HeadProjection` shape, checks chunk partition/window invariants exhaustively for all totals 1..8192 and representative widths (including shard max 43104 and kVocab 129280), injects linear/gather failures, and tests a mutated early-`OK` load. Counterargument: extracted code is not a HIP device execution; device ordering and kernel read bounds are checked only by source trace and pointer arithmetic, not on hardware. Report that limit.

## Minimal disproof
Find a reachable call sequence where `load` returns `HM_ENGINE_OK` with `logits` unset/null/past-end/stale. Otherwise produce:
- compiler warning negative control (uninitialized original) vs patched `nullptr` under `-O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`;
- exhaustive chunk/row-offset invariant check and error-injected failure-atomicity check;
- source-level path proof of the single OK return and all writer call sites.

## Exactness / floating point
No arithmetic change; all three edits are dead stores on successful paths. Release FP semantics (`-fno-fast-math -ffp-contract=off`, `-O3 -DNDEBUG`) used for compilation; no engine outputs or weights touched. Profiling enabled/disabled: `StageScope` only observes; pointer init cannot change sampled/greedy tokens unless a prior defect existed, which is tested separately.

## Independent validation
Run bounded CPU compile/test on core 2 with `ulimit -f 16384`, verify exit status and output; inspect actual callers and all `e.index_logits` writer sites; record exact commands/line anchors in `REPORT.md`. Never approve; preserve blockers/risks.

## Future isolated hardware protocol (not executed)
On assigned target only after review gate: build Release with warnings intact (`-Wall -Wextra -Werror`), run profiling disabled vs enabled parity on fixed greedy/sampled steps, check device errors after logits kernels, cover head chunk boundaries (1/16/17/256/257 rows), multi-run spec verify with chunk switch, and sharded rows 0/1/2 including 43104-row max shard. Do not run here.

## Retention and fallback experiment
Keep `work/d98/PLAN.md`, `REPORT.md`, extraction source and run script as review evidence; remove binaries/build outputs before finish to respect scratch limits. Fallback if actual-header extraction fails to compile on CPU: standalone extraction with exact copied `head_chunk`/`load`/callers and constants, clearly labeled, plus source diff checks; retain negative controls.
