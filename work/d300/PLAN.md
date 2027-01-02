# D300 PLAN · compose D285 ordered width16 selector onto Y22

## Decision

Whether to join the D285 ordered width16 fixed-width fast path onto pinned Y22
(`runtime/src/dspine2.cpp`) by symbols, with a cheap dispatch/reject guard that
keeps exceptional/fallback cases at or above Y22 speed while preserving exact
output words, MXCSR flags, cleanup, allocation unwinding, state and fallback.
If no guard avoids an exceptional regression on both compilers, reject D285 and
return no source delta vs Y22.

## Inputs verified (read-only, `sha256sum -c --quiet`)

- `Q/d284`, `Q/d285`, `Q/y22-recheck`, `Q/y21-recheck`, `Q/p9`: manifest OK.
- `cycle/pinned/y21/manifest.sha256`: OK.
- `cycle/pinned/y22/manifest.sha256`: OK; sha256
  `1ca0b710d72707651d4927bdb665188cf4dd3206fec4609f0625580be904ae53`.
- Pinned Y22 candidate `runtime/src/dspine2.cpp` sha256
  `062ad94755aaa1cb57e19be14059e6337021f5d6656c667272b978ea0b6b5569` (== D284
  `cand_m4.cpp`). Pinned Y21 candidate `runtime/src/dspine2.cpp` sha256
  `eb9aa841fccd49cfe7fef58ad2d3085ec77ed64d0f7531336927298a1e93cb21`.
- Pinned Y22 base `runtime/src/dspine2.cpp` sha256
  `6484628161e11b5bd3a3a088d5879bcc0aed65bb79b8f83731a9fc933b1e0cab`.
- Q is `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1`; pinned trees at
  `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/{y21,y22}`.
- Work only in `work/d300` of the isolated checkout; core 3, lock 3 only.

## Baseline / hypothesis / rival

- Y22 = Y21 + D284 unordered fallback bounding; ordered width16 still takes the
  generic TLS-vector path. `y22-recheck` GCC shows width16 ordered `1,16,8,0`
  -2.96% vs v8 (Clang -3.78%) and k=1024 sentinel/subnormal GCC -1.26%/-1.52%.
- D285 ordered16 fast path on Y21: common ordered width16 0.56..0.70 of Y21
  (faster than v8 too), but systematic exceptional patterns up to +4.53% vs
  Y21 (Clang bs1 pat2) from the one-time 48-entry scan + 384 B wipe before
  falling back to generic.
- Hypothesis: joining D285's ordered16 helper onto Y22 by symbols and gating
  dispatch with a cheap pre-scan/reject on the first live row (or equivalent)
  keeps `common` gain, eliminates first-row/systematic fallback overhead, and
  leaves Y22 unordered k=1024 and generic paths bit-exact with no gate
  regression on either compiler.
- Rival: guard cost/codegen or mid-call fallback scan+wipe still regresses an
  exceptional shape vs Y22, or help is displaced; then reject.

## Work / chosen shapes

1. Construct `cand_dspine2.cpp` from pinned Y22 candidate by symbol insertion
   of D285 `dspine2_merge_topk_ordered16_fast` and exact dispatch edit in
   `dspine2_merge_topk` (no fuzzy patch, no test/header edits, no unordered
   edits beyond dispatch branch placement). Produce minimal diff `candidate.patch`
   vs pinned Y22 `dspine2.cpp`.
2. Correctness (GCC + Clang, `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror
   -fno-fast-math -ffp-contract=off`, lock/taskset 3): differential exact live
   words + MXCSR flags vs v8 and Y22; depth 0/1..8/clamp; widths 16/1024 plus
   boundary shapes; ordered/unordered; first/middle/last and systematic
   exceptional entries; fallback handoff; untouched inactive rows; `--wrap`
   explicit_bzero/bad_alloc alloc-failure tests; protocol/staging consumer
   state; Clang ASan/UBSan poisoned-inactive calls; source negative mutation.
3. Focused equal paired gate (GCC + Clang, 48 paired blocks, warmup disclosed,
   preparation/check/cleanup charged) candidate vs Y22 at all chosen shapes:
   - ordered width16: `bs=1..8`, `rows=bs*7`, `k=16`, `depth=8`, patterns
     0 finite, 1 ties/±0, 2 systematic sentinel/NaN/Inf, 3 systematic subnormal,
     4 late fallback, plus single first/middle/last exception and systematic
     interior exception (i=8 and i=15/47);
   - Y22 recheck shapes both compilers: `{1,16,8,0}`, `{8,16,8,0}`,
     `{1,1024,1,0}`, `{1,1024,8,0}`, `{8,1024,2,0}`, `{8,1024,7,0}`,
     `{8,1024,8,0}`, `{16,1024,8,0}`, `{8,1024,8,1..4}` (k=1024 unordered).
   Include original Y22 control; gate candidate vs Y22 using
[Local workflow details omitted.]
   shape/pattern, CI, and any inexact/failed gate.

## Falsifier / rejection

Reject if any exact live word, MXCSR flag, fallback behavior, consumer state,
inactive-row guard, allocation-failure unwind, cleanup/wipe count or zero-fill
differs from Y22/v8 expectations; if any chosen gate shape shows a real
candidate vs Y22 regression (gate fail or inconclusive after rerun); or if an
extra scan/cleanup is hidden from timing. Keep minimal source delta only if both
compilers pass correctness and the paired gate.

## Deliverables

`work/d300/`: `PLAN.md`, `REPORT.md`, `cand_dspine2.cpp`, `candidate.patch`,
correctness harnesses/logs, focused gate CSVs and gate output, `SHA256SUMS`.
No pinned/tracked/global edits, no commits.
