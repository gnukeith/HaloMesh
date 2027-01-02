# D285 PLAN · ordered width16 fixed-shape merge specialization

## Decision

Whether to keep an ordered-only fixed-shape fast path for
`k_per_rank == 16, k_out == 16, ordered == true` in `dspine2_merge_topk`, while
leaving the Y21 unordered path and the generic ordered path unchanged except
for dispatch into the specialization.

## Starting point (inputs checked)

- `y21-recheck`, `p8`, `d230` and `pinned/y21` manifests verified with
  `sha256sum -c --quiet`; pinned `manifest.sha256` hash is
  `a52b7fdd24c1ecadf0aaec499d22e0f3a5d6f1506e8d46633e5fa1af31651a17`.
- Y21 ordered width16 K8 spine hop (`rows=bs*7, k_per_rank=k_out=16,
  ordered=true`, default depth 8) regressed vs v8:
  one slot GCC `0.9223 -> 0.9420 us`, Clang `0.8375 -> 0.8867 us`.
- Cause under test: Y21 ordered path still runs the generic TLS-vector path
  (`push_back`, `nth_element`, `assign`, `sort`, `TlsWipeGuard` note/resize/wipes)
  for every width16 row. The unordered fast path does not cover ordered calls.

## Target and rival hypothesis

- Target: stack-only fixed-width ordered merge for all-valid low-ID finite
  normal/zero rows, with one branchless exceptional-value/ID test per entry and
  one fallback branch per row; bounded stack scratch (48 packed keys, 384 B);
  `explicit_bzero` of the entire stack scratch on every exit (normal, fallback,
  unwind); no TLS touch on the fast path; fallback to the exact Y21 generic
  ordered path on sentinel/high-ID/nonfinite/subnormal entries or other shapes.
- Rival: generic Y21 path is already close enough; specialize only selection by
  avoiding TLS vectors/wipe overhead, or a shape-independent ordered cleanup.
- Falsifier: candidate does not beat Y21 on the paired fixed-shape gate for both
  GCC and Clang, or changes any live word, score bit, MXCSR status, protocol
  status, consumer output, cleanup count/zero-fill, allocation-error behavior,
  stack bound, or unordered parity. Any of these rejects the candidate.

## Work

1. Implement ordered fast helper + dispatch in an isolated local copy of Y21
   candidate `runtime/src/dspine2.cpp`. No header/API/flag change; no unordered
   edits.
2. Build/tests on assigned core 11 only under
   `flock -x .../limits/11 taskset -c 11`, C++20 `-O3 -DNDEBUG -Wall -Wextra
   -Werror -fno-fast-math -ffp-contract=off`, bounded generators, RSS/scratch
   caps, `ulimit -c 0 -f 16384`, `TMPDIR=work/d285`.
3. Differential oracle vs v8 (pinned/y21/base) and Y21 (pinned/y21/candidate):
   slots 1..8, rows 1/7/8 and spine rows bs*7, ordered/nonordered, ties,
   duplicates, invalid/duplicate/out-of-range IDs, NaN/Inf/subnormal and
   fallback, depth 0..8/over-range clamp, partial-block padding, dead-row
   untouched checks, score-bit and MXCSR status checks.
4. Cleanup/allocation witness with `--wrap=explicit_bzero` and bad_alloc
   injection; protocol/gather-to-pack/staging harness adapted from
   `y21-recheck`; consumer/status checks; `-fstack-usage` bound check.
5. Reproducible paired gate (GCC and Clang) vs v8 and Y21 including preparing
   inputs, data checks, cleanup and unfavorable patterns; report stack, erase
   and branch costs; run negative mutation proving oracle/cleanup catches a
   broken candidate.
6. Write REPORT.md with hashes, commands, observed values, limits, next named
   test.

## Acceptance

Keep only if all differential/cleanup/protocol checks pass and the paired gate
shows no regression and a real improvement at the one-slot and all slot counts,
with bounded stack and no live word/status/scrub mismatch. Otherwise report the
negative result and leave the isolated candidate unselected.
