# D85 independent review: guard-boundary projection-boundary patch

## Preliminary verdict

No blocking correctness defect found inside `guard-boundary/projection-boundary.patch`
for the local d1 `Model::forward_logits` path. The patch applies cleanly, compiles
with the CMake warning-as-error flags, changes only control flow, propagates
`HM_ARMOR_ERR_TIMEOUT` from all four `run_post_op_and_ffn` call sites, and does not
let a timeout publish partial cache state or a stale result.

The value claim is conditional and unproven for real user tasks. It saves some
post-deadline work by stopping inside the FFN instead of at the next layer top,
but large synchronous gaps remain unchecked, and the question/legacy path and
TP3 path still have hard-deadline gaps. Retain only after an isolated hardware
A/B run shows meaningful post-deadline CPU reduction with bit-exact logits and
verdicts. No hardware timing or bitwise parity was measured here because model
files and target runs are outside this review's allowed inputs.

## What the patch changes

Only `armor/src/model.cpp` (13 added lines, 5 removed lines):

- `run_post_op_and_ffn` now checks the deadline before and after
  `kernels::ffn_swiglu_pack_a` (lines 775, 779), returns `bool`, and ends with
  `return true;` (line 809).
- All four call sites are wrapped to return `HM_ARMOR_ERR_TIMEOUT` when the
  lambda returns false: Conv branch line 1035, Full/attention branch line 1101,
  pruned layer 22 line 1191, pruned layer 23 line 1244.
- One extra deadline check after the `conv_in` GEMM in the layer loop's Conv
  branch (line 978).

No arithmetic, weight, packing, loop-index, threshold, option, guard policy, or
test expression is changed.

## Findings

### 1. Material value gap: most of a full layer can still run after a check

This is not a correctness bug, but it limits the reduction in wasted CPU after a
12 ms deadline.

- Full attention branch: the layer-top check is at `model.cpp:970`; then
  `qkvg` GEMM (`1041` or `1061`), attention (`run_gqa4_to_ap` at `1096`),
  `o_proj` GEMM (`1100`), and the post-op norm/pack `parallel_for` all run before
  the first new check inside `run_post_op_and_ffn` (`775`). There is no check
  inside `run_gqa4_to_ap`.
- After the post-SwiGLU check (`779`), the `w2` GEMM (`780`), post-FFN norm, and
  next-op norm run before the next layer-top check.
- Pruned layer 23 runs `conv_in` at `1201` with no new post-GEMM check, then the
  conv window/`conv_out` before the wrapper's first check.
- Analytical idealized MAC accounting for d1-2B geometry (H=2048, I=7680,
  heads=16, kv_heads=4, head_dim=128; upper bound for a full layer assuming T
  keys per query, not a hardware timing number):

| T | Full layer total | Pre-FFN gap | Post-SwiGLU gap | Combined unchecked |
|---|---:|---:|---:|---:|
| 256 | 15.04 GMAC | 2.96 GMAC (19.7%) | 4.03 GMAC (26.8%) | 46.5% |
| 1024 | 63.38 GMAC | 15.07 GMAC (23.8%) | 16.11 GMAC (25.4%) | 49.2% |
| 2048 | 135.36 GMAC | 38.72 GMAC (28.6%) | 32.21 GMAC (23.8%) | 52.4% |

  Sliding layers have the same linear-check gap structure (about 45.5% of
  linear MACs unchecked); attention cost depends on the sliding window.
  Layer 23 `conv_in` upper bound with M_22=112 is 1.41 GMAC with no patched
  post-GEMM check.

Suggested improvement: add checks at every synchronous matrix boundary that
matters on the resident path (after `qkvg`, before/after attention, after
`o_proj`, after `w2`, after layer 23 `conv_in` and `conv_out`), and consider a
shared atomic stop flag for long `run_gqa4_to_ap` task loops. Measure the extra
checks against within-budget calls before keeping them.

### 2. Pre-existing question/legacy path does not have a hard deadline

`eval_impl` (`armor/src/armor.cpp:172-211`) waits on the fabric with a deadline
(`189`), then takes the lock with unbounded `a->mu.acquire()` (`191`) and
restarts `deadline = deadline_from(budget)` after acquiring the lock (`192`).
It also has no `cancel_flag` parameter. A queued `hm_armor_eval_questions` or
legacy `hm_armor_guard_tool_calls` call can therefore wait past the caller's
12 ms deadline and then receive a fresh full budget. The new checks bound
overrun inside that restarted forward budget, not total elapsed CPU after the
original deadline.

The consent path in the current Rust FFI (`hm_armor_guard_tool_calls_ex`,
`armor.cpp:679-845`) and `hm_armor_eval_choice` (`551-670`) do use one monotonic
deadline and `acquire_until` (`628`, `769`), so this does not affect the
current `ffi.rs` hook path, which calls `guard_tool_calls_ex`. Treat as blocking
only if the 12 ms hard-deadline claim is meant to cover the direct C question or
legacy guard APIs.

### 3. Cancellation propagation is boundary-only, not forward-cooperative

`Model::forward_logits` has no cancel pointer. Consent and choice paths check
`armor_is_cancelled(cancel_flag)` at entry, during prepare, while waiting for
fabric/lock, and after forward (`guard_tool_calls_ex`: `710`, `780`, `799`;
`eval_choice`: `564`, `635`, `649`). The post-forward check comes before the
model status and late-deadline checks, so cancellation wins over timeout and
errors, and `guard_tool_calls_ex` fills deny-all verdicts while restoring rail
reasons (`800-808`). However, cancellation arriving mid-forward is not observed
until forward returns or a deadline check returns `TIMEOUT` and the following
cancel check converts it to `CANCELLED`. The patch does not shorten that path
unless the deadline also expires. Plain question/legacy `eval_impl` has no
cancel flag at all.

### 4. Pre-existing FFI timeout/cancel status and boundary gaps

In `reference-wave8/control-plane/src/ffi.rs`:

- `armor_error_from_status` maps `HM_ARMOR_ERR_TIMEOUT` to `ArmorError::TimedOut`
  (`5633`) and `HM_ARMOR_ERR_CANCELLED` to `ArmorError::Cancelled` (`5635`), but
  `ArmorError::code()` maps both `TimedOut` and `Cancelled` to
  `ARMOR_FAIL_TIMEOUT = 3` (`5623`). `ARMOR_FAIL_CANCELLED = 6` (`5604`) is
  defined but unused, and the unit test asserts the shared code (`8302`).
- `inspect_with_deadline` derives `timeout_ms` as
  `remaining.as_millis().max(1)` (`5822`), so sub-millisecond remaining time
  rounds up to 1 ms and the native deadline can start later than Rust's
  deadline. After `guard_calls_ex` returns OK (`5838`, status branch `5851`),
  there is no post-call deadline or cancel recheck before returning `Allow`
  (`5878`) or a soft-deny in the same chunk.

These are pre-existing boundary issues, not introduced by this patch, but they
matter to any claim of a strict 12 ms hard deadline end to end.

### 5. TP3 model path is not covered

`Tp3Model::forward_logits` still checks the deadline only at entry, layer tops,
pruned layer tops, and the head (`tp3_model.cpp:1650`, `1870`, `1997`, `2051`,
`2093`, `2111`). Its `run_post_op_and_ffn` (`1776`) and attention/projection
blocks have no new checks. `SingleNodeReferenceModel::forward_logits` (`776`) has
no deadline parameter or checks at all. If the resident decision path can be the
TP3 guard rather than the local d1 model, this patch gives no improvement there.

### 6. Error precedence nuance

When the deadline has already expired at a new checkpoint, the patch returns
`HM_ARMOR_ERR_TIMEOUT` before later code could discover a `NUMERIC` error that
base would have returned. Both outcomes are non-OK and fail closed; caller
precedence remains cancellation, then model status, then late-deadline discard.
No blocking issue found.

## Cache publication and retry check

- Early timeout returns happen before the publication block at
  `model.cpp:1270-1277` (`cache.cached_rows`, `save_slot->tokens`/`valid`,
  `req_slot->last_use`, `request_hits`).
- Earlier writes to `cache.conv_history` (`984`, `1003`), `cache.hidden`/`qkvg`
  via `transfer` (`1058-1059`), and the victim slot invalidation/resize at
  `729-733` can happen before a timeout. Source tracing and the state-machine
  check show a timed-out call never advances `cached_rows`, and a later reuse
  only reads rows that were exact for the same token prefix/suffix; the worst
  timed-out effect is an extra cache miss/eviction, not a stale read.
- A retry after an early timeout gets a clean lock/workspace and the old cache
  state. Stale `armor->logits` is not exposed on error through
  `guard_tool_calls_ex` or legacy guard; `eval_choice` leaves its output to the
  caller on error, relying on the documented fail-closed contract.

## Executed evidence

All commands ran on the assigned CPU core 4. No inputs were modified.

1. Patch apply and checksum:

```
patch -p1 --dry-run < ../projection-boundary.patch
patch -p1 < ../projection-boundary.patch
```

Apply succeeded on only `armor/src/model.cpp`.

2. Warning-as-error compile, exact CMake flags, patched and pristine:

```
taskset -c 4 g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror \
  -fvisibility=hidden -mtune=znver5 -fno-math-errno -fno-trapping-math \
  -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512bf16 -mfma \
  -Iinclude -Isrc -c src/model.cpp -o ...
```

Both exited 0. User time 3.09 s (patched) and 3.07 s (pristine); maximum RSS
415044 KiB and 414904 KiB, below the 500 MiB build cap. Log:
`work/d85/compile.log`. Objects were deleted after the run.

3. Source-driven checker:

```
taskset -c 4 python3 work/d85/check_review.py "$CYCLE" \
  work/d85/armor work/d85/patchroot/armor
```

Result: `ALL STRUCTURAL CHECKS PASSED`. It verified:

- patch scope and added-line discipline (13 added / 5 removed control-flow lines);
- 4 of 4 `run_post_op_and_ffn` call sites wrapped, lambda checks before and after
  `ffn_swiglu_pack_a`, deadline guards at patched lines
  `[642, 775, 779, 970, 978, 1142, 1199, 1249]`;
- cache publication only after the last timeout return;
- caller precedence: consent `cancel -> status -> late deadline`,
  choice `cancel -> status -> late deadline`, plain/legacy `status -> late
  deadline` (no cancel API), post-forward fail-closed deny-all and rail restore;
- FFI status mapping facts and the dead `ARMOR_FAIL_CANCELLED` constant;
- 37884 cache-timeout state transitions with no invalid or stale cache read or
  publication;
- analytical MAC gap table above (ideal counts, not hardware speed).

Output: `work/d85/check_review.out`.

4. Checker negative control: removing the Full-branch wrapper from a scratch copy
made the checker exit 1 with `FAIL: expected 4 wrapped call sites, got calls=4
wrapped=3`. Scratch copy removed.

## Input checksums (SHA-256, relative paths)

- `guard-boundary/projection-boundary.patch`: `bee34af0003ac2435e3a74d18385bb90fe3fefba3a17becca8a1ab1817df6e2f`
- `armor/src/model.cpp` (pristine): `1049f5b38aaf2c32db775665d3b9c9c492a0d0f00ca0c51c4943a049379e0238`
- `armor/src/model.cpp` (patched scratch copy): `02e61b258313f1351ee87df65de48662fd18d157681c966a4121a1215046b041`
- `armor/src/armor.cpp`: `d2624fafd4fc767a1419a5d89ad2df1e1ab657893cbd8071f3792868736a9d8b`
- `armor/src/tp3_model.cpp`: `8b2af26b55461d094b5e1e0825c74f6b2a5259c4b8c86fb91f8ed78a00882fb5`
- `reference-wave8/control-plane/src/ffi.rs`: `f1dc4ff072cbd9303dfd8a8c9d7fe11e43bd46aa3d268cb1cec582355290985b`

## Review artifacts

- `work/d85/PLAN.md`
- `work/d85/REPORT.md`
- `work/d85/check_review.py`
- `work/d85/check_review.out`
- `work/d85/compile.log`
- `work/d85/projection-boundary.patch`
- `work/d85/armor/` (pristine copy used by checker)
- `work/d85/patchroot/armor/` (patched scratch copy)

## Limitations

- No model files, real prompts, live inference, or hardware timing were allowed,
  so this review cannot claim measured latency savings or bitwise logit parity.
  The compile check and source/state-machine checks prove structural properties
  only.
- The cycle `armor/` copy has no `tests/` directory, so the original armor test
  suite could not be run; tests that load the real model require forbidden model
  files.
- Analytical GMAC figures are ideal operation counts from the source geometry,
  not timings or hardware ceilings.
