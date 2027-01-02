# D284 PLAN · Y22 alternate: bound abandoned fast merge attempts

## Inputs verified (read-only)
- Q = /tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1
- Q/y21-recheck manifest OK; Q/p8 manifest OK; Q/d230 manifest OK
- cycle/pinned/y21 manifest sha256 a52b7fdd... OK; base/candidate trees verified
- Y21 candidate = d230 candidate (dspine2.cpp eb9aa84..., runtime_internal.hpp
  54b3f2a..., test_runtime.cpp 2d764e5...)
- lock/core 10, work/d284 only, no edits to pinned inputs/tracked files.

## Baseline (L3 host, GCC 16.2.1, y21-recheck measure 48 pairs, core 10)
Reproduced A162 gate (median us, old v8 generic -> Y21):
- ordinary bs8 k1024 d8 p0: 1245 -> 339 (+72.8%)
- ties p1: 894.2 -> 552.4 (+38.2%)
- all-sentinel p2: 1220 -> 1350 (-10.6% regression)
- all-subnormal p3: 1218 -> 1351 (-11.0% regression)
- last-row-per-block exception p4: 1213 -> 457.4 (+62.3%)

## Root cause hypothesis
`dspine2_merge_topk_unordered_fast` owns a 57,344-byte call-scoped scratch
array plus a WipeGuard. On any exceptional row it returns to the generic row
loop. The loop then calls the fast helper again at the next row, constructing
and wiping a fresh 57KB scratch each time. All-sentinel/subnormal rows abandon
one attempt per row (64 wipes/call), plus double-scan the row. This explains
the ~130us regression over v8 on p2/p3 and scales with live rows.

## Alternate mechanism (to test)
Bound the scratch lifetime and abandoned attempts without weakening erasure:
1. Hoist/construct the 57KB fast scratch and its WipeGuard once per
   `dspine2_merge_topk` invocation that actually uses the unordered fast path
   (still full 57,344-byte wipe on normal return and unwind), and pass it to
   the helper. Repeated abandoned attempts then cost no extra wipe.
2. Keep exact exceptional detection (id high bit, nonfinite exponent, finite
   subnormal mantissa) and let the generic path handle every exceptional row
   with the same operations/flags. Optionally early-exit the bit scan on the
   first exceptional entry (integer-only, no FP flags) so abandoned attempts
   do not scan the rest of an exceptional row twice.
3. Preserve finite fast path arithmetic/selection/order, depth block skip,
   ordered path unchanged, high-water TLS wipe, allocation-failure unwind,
   and every existing test.

## Falsifier / rejection
Reject the alternate if any equal-packet output, consumer state, MXCSR flag
parity, ASan dead-row guard, scrubbing/wipe coverage, bad_alloc unwind, or
existing pinned test fails under GCC and clang, or if balanced timing shows a
real loss on ordinary/ties/last-row patterns beyond noise, or if sentinel /
subnormal / alternating worst cases are not improved over Y21. Candid stop if
gains are displaced.

## Tests / timings (all L3 host, GCC + clang, core 10 lock)
- Equal packets v8/Y20/Y21/alternate for 1/3/8 slots, K=1,2,3,8 (widths
  k_per_rank/k_out) and mixed widths; ordered unchanged.
- Single exceptional first/middle/last/live/dead, alternating, all sentinel,
  all subnormal, signed zero, mixed NaN, unsorted ties, allocation failure.
- Existing pinned test_runtime functions (merge sequence, y20 skip depth,
  runtime/lossless, early stop/resolve compact) plus y21-recheck protocol,
  staging, scrub, guard ASan, differential MXCSR/flag checks.
- Balanced 48-pair timings for ordinary, ties, sentinel, subnormal, last-row
  exception, alternating, single exceptional positions, mixed NaN, high-id.

## Deliverable
Minimal zero-offset patch vs pinned Y21 candidate (source only unless a test
is strictly required), REPORT.md with exact commands, hashes, observed vs
expected, costs/uncertainty, negative controls, gaps, and named next test for
coordinator A.
