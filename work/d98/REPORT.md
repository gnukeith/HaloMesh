# d98 preliminary review — HeadProjection logits pointer initialization

Verdict: **preliminary review only; NOT approved.** No current reachable uninitialized/null/past-end/stale-logits defect was found behind the three `= nullptr` edits, but the workaround hides future contract breaks from `-Werror` and `HeadProjection::load` is not failure-atomic.

## What changed (last patch)
`frontier-review/init-logits.patch` (sha256 `068c0440…059bd6a`) initializes three `const float *logits` locals to `nullptr` in `kernels/runtime/src/forward.cpp`:
- line 2412 (`HeadProjection::prepare`, greedy chunk loop)
- line 2436 (`HeadProjection::sample`)
- line 3338 (spec-verify multi-row window)

Only these three dead stores differ from the pre-init patched tree (`out/candidate/head_projection.inc` vs `out/preinit/head_projection.inc`; third site is the `HAS_INIT` macro in `repro/extract_main.cpp`).

## Findings (file:line)

### 1. No current reachable uninitialized/null/past-end/stale logits on `load` success (verified)
- `kernels/runtime/src/forward.cpp:2365-2382`: `HeadProjection::load` has exactly one `HM_ENGINE_OK` return, line 2381, immediately after line 2380 assigns `logits = e.index_logits + size_t(row-current.first)*e.w.head_rows`. Every earlier return is `st`/`HM_ENGINE_E_CAPACITY`.
- All seven `load` call sites check status before using the pointer: `forward.cpp:2413-2414`, `2437-2438`, `2526-2527`, `2647-2648`, `2745-2746`, `2787-2788`, `3339-3340`. On error every caller returns; `projection` is step-local (`forward.cpp:3228`), so the failure-atomicity defect below is not reachable by current callers.
- `kernels/runtime/src/runtime_internal.hpp:901-911`: `head_chunk` rejects `row >= total`, `!width`, `total > kMaxRows` and zero cap; `cap = min(256, 128 MiB/(width*4))`; chunk partition is balanced and within buffer. Boundary/row tests (`out/candidate_load.log`, `out/candidate_partition.log`, `out/candidate_range.log`) pass: 8192 totals × 19 widths partition check, load sequences (ascending/descending/alternating/stride) across widths including 43072/43104/129280, out-of-range/past-end rows, width 0.
- Lifetime/stale: all calls in one `forward_execute` step to `e.index_logits` writers are `load` itself (`forward.cpp:2377`) plus draft paths (`dspine2.cpp:232,1752`; `spec.cpp:540,855-918`), and those draft paths are reached only via `propose_batch` (`spec.cpp:1203`) from `finish()` (`forward.cpp:3211`) after every projection use. `prefix.cpp:576` scrub is outside the step. Within-step checks (row chunk switch, multi-run `prepare`/`site3` loops, non-contiguous `group_start_dev` gather offsets) pass.
- Compiler diagnostic: on the pre-init patched extraction with GCC 16.2.1, exact Release-style flags (`-O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`), `-Wmaybe-uninitialized` fires at all three sites (`out/preinit_warn.log`: prepare, sample, site3; `run_site3` is the site-3 mirror). The same extraction with `nullptr` passes with zero warnings (`out/run_all.log`). Clang 23 emits neither warning. The warning is an interprocedural/out-parameter visibility artifact, not a hidden success path.
- Equivalence: pre-init vs candidate binaries produce identical logs for `partition`, `range`, `prepare`, `site3`, `atomicity`, `load` (`out/preinit_*.log` vs `out/candidate_*.log`, diffed in `repro/run.sh`). `HeadProjection::load` pointer arithmetic and `g = min(want-r0, avail, kMaxBatchLogitsRows)` (`forward.cpp:3341-3344`) keep reads inside the current chunk: `avail >= 1` on success, `g <= avail`, and `gather_full_logits_batch` bounds checked in tests.

### 2. `HeadProjection::load` is not failure-atomic (latent; should fix)
`forward.cpp:2367-2378`: `current` is reassigned at line 2368 and only later is `linear_bf16_to_f32` checked at line 2378 (and line 2369 can also fail). A failed projection leaves `current` claiming the requested chunk is resident, although `e.index_logits` was not written.
Error-injected extraction (`repro/extract_main.cpp`, mode `atomicity`; `out/candidate_atomicity.log`):
```
STALE_AFTER_FAILURE: row=150 chunk_first=150 count=150 retry_status=OK linear_calls=1 tag=0x02100100 chunk0_tag=0x02100100
STALE_POISON_AFTER_FAILURE: row=0 status=OK linear_calls=0 tag=0xdeadbeef
```
After a failed load of row 150, retrying the same row on the same projection returns `HM_ENGINE_OK` without calling `linear_bf16_to_f32` and yields stale chunk-0 data; with a poisoned buffer the retry returns `0xdeadbeef`. Not currently reachable because every caller returns on non-OK and `HeadProjection` is per-step, but it violates the obvious API contract. Minimal fix: compute into a local `HeadChunk next = head_chunk(...)`; validate/project with `next`; only publish `current = next` after projection succeeds, and invalidate `current = {}` on failure.

### 3. `= nullptr` hides future early-OK breaks and is not a runtime safety net (should fix / warning-workaround risk)
Mutation test (`out/mutant/head_projection.inc` adds `if (::probe::inject_early_ok) return HM_ENGINE_OK;` to `load`): the initialized version compiles clean under `-Werror` (`out/run_all.log`), while pre-init would have warned. At runtime with the mutation:
- `prepare` enters `for (unsigned i = 0; i < head.size; i += current.count)` (`forward.cpp:2411`) with `current.count == 0` after the early OK -> unbounded loop (bounded timeout exit 124; `out/mutant_prepare.log`). It also calls `ops::logits_local_argmax(nullptr, 0, ...)`.
- `sample` (`forward.cpp:2436-2440`) passes `nullptr` into `sample_row` (`MUTANT sample ... sample_null=1`; stub returns protocol error); real greedy path would launch `k_logits_argmax` with a null pointer and surface a device error/possible fault.
- Site 3 (`forward.cpp:3339`) passes `nullptr` to `gather_full_logits_batch`, whose real guard `!local_dev` (`collectives.cpp:799-802`) returns `HM_ENGINE_E_PROTOCOL` (`batch_null=1`); this is incidental, not an explicit caller postcondition.
Do not add a warning suppression (`-Wno-maybe-uninitialized` etc.). Keep warnings intact and make the postcondition explicit: after each `if (st != HM_ENGINE_OK) return st;`, reject `!logits` (and for `prepare`, refuse `!current.count` before the loop increment) or refactor `load` to return the pointer with status in a type that cannot be unset. This is the only change needed to prevent the initialization from silently masking a future contract violation.

## Strongest counterexample and blockers
- Strongest current-path counterexample: **none found** for uninitialized/null/past-end/stale logits on a reachable success path; every `load` success path assigns a non-null in-buffer pointer and every current caller checks status.
- Strongest counterexample to the workaround: error-injected failed `load` followed by retry returns `HM_ENGINE_OK` with stale/poisoned logits (`0xdeadbeef`); and an early-OK mutation compiles warning-free then hangs `prepare` (`i += current.count == 0`) and passes null to `sample_row`/`logits_local_argmax`.
- Blockers: no reachable blocker attributable to the three `= nullptr` lines themselves. Require disposition of Finding 2 (failure atomicity) and Finding 3 (explicit postcondition / warning-workaround guard) before any merge; preliminary review does not approve.

## Repro, commands, checksums, limits
- Script: `work/d98/repro/run.sh` (from `work/d98`), pinned `taskset -c 2`; inherits 8192 KiB file limit (stricter than required 16384; script accepts only ≤16384); no HIP/Cargo/network/engine edits. It compiles `repro/stubs.cpp` + `repro/extract_main.cpp` with actual `runtime_internal.hpp` (`HeadProjection` extracted verbatim from patched/unpatched source; exact flags above), runs all modes, checks preinit 3 warnings vs candidate 0, diffs preinit/candidate logs, runs mutant timeout.
- Results: `out/run_all.log`: candidate warnings=0, preinit `-Werror` fails with 3 `maybe-uninitialized`, all six preinit/candidate parity diffs empty, atomicity counterexamples printed, mutant `sample_null=1`, `batch_null=1`, `mutant_prepare_rc=124`.
- Artifacts: `work/d98/PLAN.md`, `work/d98/repro/{run.sh,extract_main.cpp,stubs.cpp,probe_state.hpp}`, `work/d98/out/{run_all.log,preinit_warn.log,candidate_*.log,preinit_*.log,mutant_early_ok.log,checksums.txt}`; patched tree copy `work/d98/tree/` (all five patches applied cleanly with `-p1` in stated order).
- Key checksums (`out/checksums.txt`): `forward.cpp` `26f3047c…0e11`, `runtime_internal.hpp` `4444b477…7879`, `init-logits.patch` `068c0440…bd6a`, `out/preinit/head_projection.inc` `805b5e24…c9de`, `out/candidate/head_projection.inc` `caee75c0…c20`.
- Limits: CPU extraction uses synthetic projection/tag buffers and stubs for HIP/RDMA; no HIP build, no device execution, no profiling-enabled engine run, no model weights, no target hardware, no network. Device ordering/allocator behavior and real kernel null handling are source-traced, not executed. `prefix.cpp` scrub is assumed outside a live step; any future `e.index_logits` writer inside a step would invalidate the cached `current` metadata and must be audited.
