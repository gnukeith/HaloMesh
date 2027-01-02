# D284 REPORT · Y22 alternate: bound abandoned fast merge attempts

## Decision
ACCEPT the Y22 alternate patch in `y22.patch` (minimal, applies zero-offset to
`cycle/pinned/y21/candidate/runtime/src/dspine2.cpp`; only `runtime/src/dspine2.cpp`
changes, +51 lines net). No protections, tests, consumer states, or fallbacks were
weakened. All Y21 sentinel/subnormal/mixed-NaN/alternating regressions improve;
ordinary/ties finite fast path and A162 gains are preserved.

## Inputs verified (read-only)
- `Q/y21-recheck` manifest OK; `Q/p8` manifest OK; `Q/d230` manifest OK.
- `cycle/pinned/y21/manifest.sha256` = a52b7fdd24c1ecadf0aaec499d22e0f3a5d6f1506e8d46633e5fa1af31651a17.
- Y21 candidate == d230 candidate hashes (`dspine2.cpp` eb9aa84..., `runtime_internal.hpp`
  54b3f2a..., `test_runtime.cpp` 2d764e5...).
- Patch dry-run/apply on a copy of pinned Y21 candidate: clean, no offset/fuzz;
  result sha256 `062ad94755aaa1cb57e19be14059e6337021f5d6656c667272b978ea0b6b5569`.

## Mechanism (Y22 alternate)
Root cause confirmed: Y21 `dspine2_merge_topk_unordered_fast` returns on the first
exceptional row; the generic loop re-enters it at the next row, so every exceptional
row pays a fresh full-row fast scan and a fresh 57,344-byte scratch wipe. All-sentinel/
subnormal/interior-NaN rows therefore cost Y21 more than v8 generic.

Y22 changes:
1. Integer-only entry-exceptional test (`id high bit`, nonfinite exponent, finite
   subnormal mantissa); no FP operations, so MXCSR behavior is unchanged.
2. Precheck first/last row entries before the fast helper and before each chunked
   fast scan; skip the helper entirely when an end is exceptional.
3. Chunk the fast key scan in 32-entry chunks and stop after the chunk containing the
   first exceptional entry (bounded wasted fast work per abandoned attempt).
4. Cap zero-progress abandoned fast attempts at 8 per invocation; productive runs
   (alternating, single exceptional middle/last, block-skip) reset the counter.
5. Inline the depth-aware next-row advance and fast retry into the generic loop
   (no per-row lambda calls); wrap the high-id branch in `else` to preserve its
   `continue` semantics. Generic row processing, TLS high-water wipe, FbWipeGuard,
   per-call fast WipeGuard, depth skip, ordered path and fallback rules are unchanged.

## Correctness / protection status (all PASS)
GCC 16.2.1 and clang 23.1.8, core 10 lock 10, `-std=c++20 -O3 -DNDEBUG -Wall -Wextra
-Werror -fno-fast-math -ffp-contract=off`, ulimit `-c 0 -f 16384`:
- Adapted `y21-recheck/validate.sh o3 g++` and `... clang++`: negative control fails
  as expected (`oracle.hpp:45 CHECK failed`), four complete DSpine2 CPU tests PASS,
  differential `PASS packets=492 live_rows=69012 untouched_rows=44970 MXCSR_live_checks=5412`,
  protocol `pairs=137` PASS, staging `transitions=21` PASS, scrub `PASS verified bzero
  bytes on fast completion, exceptional resume, generic shrink, high-ID, bad_alloc unwind
  and reuse` (exact Y21 wipe counts/sizes preserved).
- clang ASan guard (`guard.sh`): `PASS ASan-poisoned inactive input/output calls=2880
  k=16,64,66,1024 depth=0..8 row and entry positions=0,1,7,8`.
- Equal-packet harness `bench/verify_arms.cpp check`: `cases=780 failures=0
  EQUAL-PACKET PASS v8/Y20/Y21/Y22` on both compilers, covering slots 1/3/8, widths
  1/2/3/8/16/21-40/22-64/22-65/22-66/64/65/66/1024/1025, depths 1..8, ordered and
  unordered, finite/ties±0/all sentinel/all subnormal/sentinel at i=0/subnormal at
  i=0/single first/middle/last/alternating/mixed NaN/live high-id/dead exception/
  last-block exception/NaN-last/high-id-last. Y21/Y22 exact including dead poison;
  dead rows remain untouched by Y21/Y22.
- Extended scrub/alloc `verify_ext/ext.cpp` (both compilers): unordered high-id
  `bad_alloc` unwind, all-sentinel no-wipe, single-first one-wipe, zero-progress cap8
  (8 fast wipes), all `explicit_bzero` bytes verified zero.

## A162 48-pair host gate (adapted y21-recheck measure.sh; old v8 vs Y22)
GCC (median us, positive = better):
- ordinary bs8 k1024 d8: 1251 -> 338.4 (+72.94%, gate 0)
- ties p1: 901.4 -> 566.9 (+37.11%, gate 0)
- sentinel p2: 1244 -> 1263 (-1.51%, gate 3 inconclusive; Y21 baseline was ~-10%)
- subnormal p3: 1267 -> 1275 (-0.59%, gate 0)
- last-block exception p4: 1235 -> 452.9 (+63.34%, gate 0)
- k=16 ordered small shapes: gate 1 (-1.95% at 0.92us, -0.85% at 7.4us; tiny absolute)
CLANG:
- ordinary: 1248 -> 334.2 (+73.22%, gate 0)
- ties: 901.6 -> 561.6 (+37.71%, gate 0)
- sentinel: 1286 -> 1269 (+1.33%, gate 0)
- subnormal: 1289 -> 1266 (+1.74%, gate 0)
- last-block exception: 1315 -> 453.2 (+65.55%, gate 0)
- k=16 ordered small shapes: gate 1 (-3.02% at 1.29us, -1.05% at 10.8us)

## Balanced key-loss timings (shared output buffer, 28 paired blocks, medians us)
Full CSV in `bench/verify_arms_{gcc,clang}_time.csv`.
GCC v8 / Y21 / Y22:
- ordinary 1498 / 308 / 306; ties 731 / 552 / 548
- all sentinel 46.7 / 149.7 / 47.5; all subnormal 1080 / 1141 / 1065
- alternating 1502 / 998 / 931; last-block exc 1505 / 486 / 471
- mixed NaN 1514 / 1655 / 1515; sentinel i=0 1507 / 1672 / 1512
- subnormal i=0 1494 / 1659 / 1498; NaN last 1518 / 1690 / 1513
- single first/middle/last: 329/333/339 vs Y21 335/335/339
- dead exception d4: 1524 / 157 / 158
CLANG v8 / Y21 / Y22:
- ordinary 959 / 313 / 315; ties 769 / 554 / 560
- all sentinel 75.5 / 227 / 77.1; all subnormal 1090 / 1253 / 1107
- alternating 963 / 728 / 686; last-block exc 960 / 425 / 420
- mixed NaN 975 / 1144 / 1048; sentinel i=0 961 / 1133 / 1048
- subnormal i=0 955 / 1127 / 1020; NaN last 968 / 1132 / 1044
- single first/middle/last: 326/329/344 vs Y21 331/329/341
- dead exception d4: 961 / 159 / 158
Y22 beats Y21 on every key loss (0.88-0.99x; all sentinel 0.32x, alternating 0.93-0.94x)
and preserves ordinary/ties (0.99-1.01x vs Y21). Remaining clang shared-output
sentinel/mixed-NaN rows are ~7-9% slower than v8 while the A162 gate (separate output
buffers, official 48 pairs) shows Y22 +1.3-1.7% better than v8; this layout sensitivity
is reported as a gap, not hidden. GCC shared-output sentinel/subnormal/mixed-NaN match v8
within 0.4-1.8%.

## Costs / uncertainty / gaps
- Cap=8 zero-progress attempts means >8 consecutive interior-exception rows followed by
  ordinary rows fall back to generic for the remainder of that invocation (exact output,
  only speed tradeoff); required single/alternating/all-sentinel cases do not hit it.
- Ordered narrow k=16 tiny-call regression (~0.02-0.04us) is within sub-us noise but
  flagged by the 48-pair gate; separate owner handles ordered narrow.
- Y21 generic path uses `size_t hist[2048]`; a guarded `uint32_t` small-width histogram
  would close the remaining v8 gap on generic-only patterns but is outside this minimal
  fast-attempt patch and was not included.
- Patch adds 51 lines net before `dspine2_init_caches`; original `y21-recheck` scripts
  hardcode candidate line ranges. Coordinator must use marker-based extraction or the
  +51 shifted ranges in `verify/` (base/tests unchanged). `verify/` copies are local
  adapted harnesses; pinned inputs were not modified.

## Artifacts / repro (all under work/d284)
- `y22.patch` (fe31a8d1...) minimal zero-offset patch vs pinned Y21 candidate.
- `cand_m4.cpp` (062ad947...) patched `runtime/src/dspine2.cpp`.
- `verify/` adapted y21-recheck scripts + logs (`gcc-validate.log`, `clang-validate.log`,
  `clang-guard.log`, `gcc-measure-y22.log`, `clang-measure-y22.log`).
- `bench/verify_arms.cpp`, binaries, `verify_arms_{gcc,clang}_time.csv`, merge incs.
- `verify_ext/ext.cpp` + logs.
- `SHA256SUMS` covers final artifacts.

Repro commands (core 10 lock, TMPDIR=work/d284/verify or verify_ext):
- `(cd work/d284/verify && Y=../y22 bash validate.sh o3 g++)` / `clang++`
- `(cd work/d284/verify && Y=../y22 bash guard.sh)`
- `(cd work/d284/verify && Y=../y22 bash measure.sh g++ 48)` / `clang++ 48`
- `(cd work/d284/bench && ./verify_arms_gcc check && ./verify_arms_clang check)`
- `(cd work/d284/verify_ext && ./ext_gcc && ./ext_clang)`

## Next named test for coordinator
Apply `y22.patch` to pinned Y21 candidate, run full `test_runtime` + adapted
`y21-recheck` (marker extraction) under GCC/clang, then measure actual
`dspine2_draft_batch` wall time with real count distribution and overlap, including a
layout-controlled clang sentinel/mixed-NaN A/B against v8 to resolve the shared-output
sensitivity above.
