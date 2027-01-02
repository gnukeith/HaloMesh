# d166 plan — lead production fix against y16 candidate (dspine2_merge_topk)

## Scope and pins
- Inputs (read-only): `cycle/pinned/y16` (manifest `f5fa3508…`; candidate patch `0a006bcc…`;
  candidate `runtime/src/dspine2.cpp` `b4258035…`), `compare-v1/{a138,d158}` reviews,
[Local workflow details omitted.]
- Writable destination only: `work/d166` in this worktree. No checkout/pinned/global/test edits.
- Assigned core 6 (`flock -x .../limits/6 taskset -c 6`), one job, CPU only, no HIP build beyond native
  C++ harness, no network/services/delegation. Limits: `ulimit -c 0 -f 16384`, RSS <=650 MiB, scratch <=64 MiB.
- Deliverable: minimal incremental patch against y16 candidate production file `runtime/src/dspine2.cpp`
  only (other engineer owns tests), isolated executable CPU proof, negative controls, checksums, REPORT.md.
  No commit, no deployment, no hardware claim; coordinator owns measured replay.

## Current path / cost (L1+L3 evidence from reviews)
- `dspine2_allgather_topk` copies gathered rank IDs/vals into Engine-owned `dspine2_rank_ids/rank_vals`
  (pre-reserved at cache preflight, scrubbed across full capacity by `scrub_host_staging`).
- y16 adds `dspine2_merge_topk_unordered_fast`, with a new `thread_local std::vector<uint64_t> scratch(7*cap)`
  holding reversible keys (57,344 bytes: K 3*cap + KEEP cap + BND 3*cap; BND can hold up to n_valid=3*cap
  boundary keys, so 7*cap is required). It is allocated lazily on first eligible unordered K=1024 merge,
  outside preflight, and never wiped by revocation scrub (a138 L3 residue: 7,168/7,168 keys live after
  `scrub_host_staging`). Generic ordered/fallback path inherits V's four `thread_local` vectors (65,536 bytes
  requested on first generic call), also never wiped by scrub and used on exceptional/high-ID/ordered rows.
- Fast scan uses integer exponent mask for `isfinite`; base generic path calls `std::isfinite(v)`. On x86 GCC
  finite subnormals set the MXCSR denormal-operand status bit in generic but not fast (a138: 72 deltas/992 calls
  on GCC; 0 on Clang). Valid-ID sNaN/sentinel standard flags already match via generic fallback.
- Production call shape: unordered pass-1 `rows<=128, k_per_rank=k_out=1024`; ordered spine hops default
  `ordered=true, K=16, rows<=112`. Fast path eligible iff `ordered=false`, `65<=k_out<=1024`,
  `k_out < 3*k_per_rank <= 3072`. No packet/wire/interface change.

## Change (minimal, production file only)
1. Remove the new persistent TLS selection vector. Use a bounded, call-scoped stack workspace
   `uint64_t scratch[7 * kDspine2Pass1TopK]` (57,344 B; K/KEEP/BND layout; BND=3*cap) with an RAII `WipeGuard`
   calling `explicit_bzero` on the full bounded size on every exit, including success, early returns
   (`exceptional`, invariant guards, ineligible calls), and C++ unwind. Matches V's scoped `WipeGuard`
   ownership/lifetime style; introduces no new persistent cache or heap allocation.
2. For the inherited generic path used by ordered rows and early/exceptional fallback, keep V's existing
   `thread_local` vector allocations/ownership/lifetime but add a scoped RAII guard (`TlsWipeGuard`) that
   tracks the high-water size actually written in each vector (noted at each row start and on exit) and
   wipes every written key slot with `explicit_bzero` on normal return and exception unwind; bytes beyond
   the high-water mark were never written by this or prior wiped calls. Also add `FbWipeGuard` to wipe the
   local high-ID fallback `Entry` vector before its allocation is freed. This covers success, ordered calls,
   high-ID/sentinel/nonfinite/subnormal fallback and injected allocation/exception unwinds.
3. Route rows containing finite subnormals (`exp==0, mantissa!=0`) through the existing generic slow path by
   OR-ing them into `exceptional`. The actual `std::isfinite` slow path then runs in the same order as V,
   preserving host FP status bits exactly on each toolchain instead of emulating/forcing flags in fast code.
4. No change to key encoding, narrowed selection, tie order, caller signature, packet layout, tolerances,
   or error propagation. No new heap allocation, lock, sync, or persistent data.

## Hypothesis vs rival, conditions, counterargument, disproof
- Hypothesis: bounded stack scratch + all-return wipe + high-water TLS/fb cleanup + subnormal slow-path
  routing preserves every observable output and FP state of base V and y16 on identical packets while
  eliminating new persistent selection keys and leaving old ones only in zeroed V-owned TLS capacities.
- Rival: stack/heap overhead or cleanup on unwind is incomplete, or another FP status difference remains.
- Condition for total improvement: exact differential parity (IDs, raw score bits, unordered sequence, ordered
  set/ties, sentinel fill, high/invalid IDs, signed zeros, subnormals, NaN/Inf, FP flags/MXCSR), zero matching
  keys in live allocations after success/ordered/fallback/exception/other-thread revoke, no fast-path heap
  allocation, unchanged packet/caller, and measured cost small relative to merge on CPU. No end-to-end speed claim.
- Counterargument: 57,344 B stack wipe per fast call, high-water TLS wipes per generic call, stack growth
  (~88.5 KiB max call chain), and forced slow path on subnormal rows (rare; matches base semantics). Measure/report.
- Minimal disproof: any output/raw-bit/FE/MXCSR mismatch vs base/y16 on a bounded synthetic differential case;
  any key residue after merge/exception/revoke; any fast-path allocation; any compile/UB failure.

## Exactness / bounds
- Fast key map remains bijection for finite low IDs (<2^31); any id>=2^31, sentinel, nonfinite, or finite
  subnormal returns row index `r` before hist/output; generic resumes at `r+1`, no row skipped/duplicated.
- KEEP/BND/K slices disjoint in 7*cap. A 5*cap stack reduction was tried first and crashed on all-tied rows:
  BND writes up to n_valid=3*cap boundary keys; caught by the harness before retention. Selection invariants
  in bnd/hist/narrowing are otherwise unchanged from a138/d158.
- Wipes use non-elidable `explicit_bzero`; guards are declared after owned buffers and before any throwing
  operation so destructors run on normal and exceptional exits. Fast guard wipes full 7*cap; TLS guard wipes
  high-water written slots; fb guard wipes constructed entries.
- Subnormal routing uses raw bits only; no FP operation/flag introduced in fast scan.

## Verification (CPU only, core 6)
- Extract base, y16 candidate, and patched functions verbatim; independent differential vs base and y16
  across a138/d158-style matrices plus modes for subnormal rows, sentinel-sNaN short circuit, alternating
  exceptional rows, dense normal-float narrowing, high/invalid IDs, signed-zero duplicate-ID boundary ties
  (including unmasked-threshold sensitivity), widths around eligibility, ordered/unordered, rows 0..128;
  exact raw order/score bits, independent sorted oracle (4,127 rows) and unordered boundary oracle (2,658 rows).
- FP flags: clear FE_ALL_EXCEPT + MXCSR status before each call, sticky FE_DIVBYZERO sentinel, compare standard
  FE flags and full MXCSR status (bits 0..5) pairwise base vs d166 and y16 vs base on GCC 16.2.1 and Clang 23.1.8.
  Expect d166 exact status/flags parity; expect y16 denormal bit deltas on GCC (61 cases in current matrix),
  zero on Clang; mutant removing subnormal route must be caught on GCC.
- Cleanup/memory/failure: wrapped `operator new` reports requested bytes/allocations (fast call allocates 0,
  no 57,344 B allocation; generic first call retains V's 65,536 B TLS capacity); scan live allocations for
  matching encoded keys after success, ordered generic (narrow and wide radix), subnormal/high-ID fallback,
  injected `bad_alloc` at generic reserve, populated-key throw unwind, and worker-thread merge followed by
  another-thread `scrub_host_staging` while worker TLS remains live (0 matches); wrapped `explicit_bzero`
  confirms bounded wipes on fast success, early return, fallback and exception unwind; wrapped delete checks
  `fb` entries are zero before free. Negative controls: unpatched y16 residue after actual scrub (7,168 keys
  in 57,344 B block), mutants with fast/TLS/fb wipe removed, subnormal/order/sign/tie/rank/high-ID/threshold/
  narrowing mutants; all must be detected (compiler-status subnormal mutant is GCC-specific; note Clang).
- Sanitizers: clang `-fsanitize=undefined,bounds -fno-sanitize-recover=all -D_GLIBCXX_ASSERTIONS` under
  production-like flags, plus clang ASan+UBSan+bounds run (RSS monitored <650 MiB; ASan needed virtual limit
  raised for shadow, resident RSS ~154 MiB) to catch stack/vector OOB. `-fstack-usage`, peak RSS, exact
  allocation/write counts; timing on production shapes vs base/y16 for overhead only (L3 CPU, noisy).
- All generated files under `work/d166`; clean scratch binaries/generated includes after final checks; checksums
  and reproducible command in REPORT.md.

## Evidence level / next consumer
- Expected L1 key/bounds proof + L3 host CPU differential/memory/FP/cleanup/timing; no HIP, device, model,
  packet/transport change or end-to-end token-rate evidence. Next named consumer: lead/coordinator (A) for
  re-pin, independent paired review and any separately authorized measured replay; tests owned by other engineer.
- Future isolated hardware protocol (not run here): after review/re-pin and test addition, coordinator runs
  matched baseline/candidate target instances with identical frozen packets, guard active, native weights,
  all four dimensions (TTFT cold/warm/queued, solo/concurrent decode slowest stream/p99, cold prefill, exact
  greedy/sampled parity), recording complete elapsed work and failures; no local claim.

## Retention / fallback experiment
- Retain patch only if all differential/FP/cleanup/UB checks pass and measured CPU overhead is acceptable.
  If subnormal-rate production data shows measurable slow-path cost or stack/wipe overhead is unacceptable,
  fallback is to keep exact FP status by narrower routing or Engine-owned preallocated wiped scratch after
  separate design/review; no silent tolerance or cleanup relaxation.
