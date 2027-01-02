# D85 independent review plan: guard-boundary projection-boundary patch

## Inputs (read-only)
- Cycle `armor/` tree (base C++ Tool Armor, d1-2B resident decision model).
- `guard-boundary/projection-boundary.patch` (only `armor/src/model.cpp` changes).
- `../reference-wave8/control-plane/src/ffi.rs` (Armor FFI boundary).
- Checksums recorded by the review script in `work/d85/REPORT.md`.

## Current full path / cost
- Production FFI (`ffi.rs`) calls native `hm_armor_guard_tool_calls_ex` per chunk of
  up to 16 calls with a remaining-timeout derived from `deadline` and a live
  `ArmorCancel` flag.
- `hm_armor_guard_tool_calls_ex` prepares the consent prompt, waits for fabric
  idle and the FairMutex under one monotonic deadline, then calls
  `Model::forward_logits` on the resident d1-2B CPU text tower.
- Base `Model::forward_logits` checks the deadline only at entry, at the top of
  each non-pruned layer, at the two pruned tail-layer entries, and before the
  final head. A layer's attention/projections/FFN run to completion between
  checks; late results are discarded by callers (`eval_impl`, `eval_choice`,
  `guard_tool_calls_ex`) and fail closed as `HM_ARMOR_ERR_TIMEOUT`.

## Work under review to remove / change
- Add deadline checks before and after the fused w1+w3/SiLU/pack step inside
  `run_post_op_and_ffn`, make that lambda return `bool`, propagate a failed
  check from all four call sites as `HM_ARMOR_ERR_TIMEOUT`.
- Add a deadline check after the `conv_in` GEMM in the layer loop's Conv branch.

## Assumptions and counterargument
- Assumption: only wasted CPU after the caller-supplied deadline is reduced;
  arithmetic and successful outputs are unchanged.
- Counterargument: checkpoints are still coarse. Between the layer-top check and
  the first FFN check a full attention layer runs qkvg GEMM, attention, o_proj
  and post-op norm; after the post-SwiGLU check the w2 GEMM and final norms run
  before the next layer check. Layer 23's `conv_in` has no new post-GEMM check.
- No model files or real prompts are permitted in review, so runtime latencies
  and bitwise parity cannot be measured here; only compilation, source-level
  execution-order checks and analytical GEMM-gap accounting are possible.

## Minimal disproof / falsification
- Patch fails to apply or fails the CMake warning-as-error compile for
  `model.cpp`.
- Any `run_post_op_and_ffn` call site ignores the new bool.
- A timeout path can publish `cache.cached_rows`, `save_slot->valid`, or
  `req_slot` state before the check that guards publication.
- A caller accepts a late/non-OK forward result or checks timeout before
  cancellation.
- A retry after an early timeout reads partially written cache state or stale
  logits.

## Exactness
- Static diff must contain no arithmetic, packing, loop-bound, weight, option,
  or threshold changes; only control-flow guards.
- Runtime bitwise parity cannot be verified without model weights; report that
  limitation instead of claiming it.

## Independent validation
- Apply patch only to a private scratch copy under `work/d85/`.
- Compile patched and unpatched `src/model.cpp` with the exact CMakeLists flags
  (`-Wall -Wextra -Werror`, AVX-512/znver5) on `taskset -c 4`.
- Run a source-driven checker: validate patch scope, call-site propagation,
  cache-publication ordering, caller timeout/cancel precedence, and an
  analytical checkpoint-gap table for d1-2B geometry.
- Simulate the source cache state machine over timeout points to check no stale
  reuse is reachable.

## Future isolated hardware protocol (not run here)
- On a dev machine with the model files, instrument `Model::forward_logits`
  checkpoints with steady_clock timestamps, run short/medium/long synthetic
  tool-call prompts on `taskset`-pinned core, compare total CPU time after a
  12 ms deadline and bit-exact logits/verdicts against base. Require zero
  verdict/logit change on within-deadline calls and measurable post-deadline
  CPU reduction; reject if any blocking cache/status regression appears.
- Retention/fallback: keep only if hardware measurement shows meaningful
  post-deadline savings; otherwise retain base layer-top checks.
