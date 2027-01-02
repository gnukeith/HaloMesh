# d166 REPORT — production fix against y16 candidate (`dspine2_merge_topk`)

## Decision / disposition
Implemented a minimal incremental production patch against the y16 candidate
`runtime/src/dspine2.cpp` only, staged as `work/d166/d166.patch`; no commit, no test edit, no
checkout/pinned edit, no hardware/model/network/service action. CPU verification, independent
oracles, FP/MXCSR checks, cleanup/revocation checks, failure controls, sanitizers, memory/stack
measurement and L3 timing all pass. This is a development handoff to the coordinator for re-pin,
mandatory fresh paired independent review, and any separately authorized measured replay. It is
not an approval or deployment clearance.

## Inputs / references / checksums
- Pinned y16 (read-only): manifest `f5fa3508e4e0adf921e03919ccaebe478432db94393268a4490575993b49c1db`;
  candidate.patch `0a006bcc34e71ec1e141ff96fcd4ce4c1dff4c830ac2e42324cc8a146fcb6282`;
  base V `runtime/src/dspine2.cpp` `6484628161e11b5bd3a3a088d5879bcc0aed65bb79b8f83731a9fc933b1e0cab`;
  y16 candidate `runtime/src/dspine2.cpp` `b4258035c1c0ad36772edf84c32331d3175b50c80098d16c2366fa5b98d8eb0f`.
  `verify.py` checks all 253 manifest entries, 126 files per tree, only `runtime/src/dspine2.cpp`
  changed between base/candidate, and exact forward/reverse `git apply --whitespace=error` of
  `d166.patch` against a fresh candidate copy.
- Delivered patch: `d166.patch` sha256 `4c3c90ed32ea953c57ca880b4c37cbd04ed21d4312316347a1a645a8051c12a1`
  (4,572 B; +51/-3 lines, net +48; candidate 2,223 -> patched 2,271 lines).
  Patched production file: `runtime/src/dspine2.cpp` sha256
  `0e3ab731c2068a2ded34a4f269112b2e18fb527aca2fae4786fd73b9cfbbfa66`.
- Original/strongest references: V=`reference-v8/kernels` base is the direct comparator; y16
  candidate is the immediate pin. a138 (`hold this pin`, request changes: blocking TLS residue,
  regression gap, denormal FP scope) and d158 (`PASS` review of y16 with non-blocking notes) are the
  completed reviews. No stronger qualified measured run or phase fraction is supplied.

## What changed (production file only)
1. **Remove the new persistent selection-key cache.** In `dspine2_merge_topk_unordered_fast`,
   replace `thread_local std::vector<uint64_t> scratch(7u * cap)` with a call-scoped stack array
   `uint64_t scratch[7u * cap]` (57,344 B = 7,168 keys) and an RAII `WipeGuard` destructor calling
   `explicit_bzero` on the full bounded array on every exit (normal success, early exceptional row
   return, invariant return, eligibility return, and C++ unwind). No heap allocation or persistent
   key storage is introduced. The 7*cap layout is required: K=3*cap inputs, KEEP=cap winners,
   BND=3*cap boundary keys (all `n_valid=3*k_per_rank` keys can land in the boundary bucket).
2. **Cover generic/fallback cleanup with V-compatible lifetime.** Existing V `thread_local` vectors
   (`keys`, `keep_buf`, `tmp_buf`, `bnd_buf`) keep V's allocation ownership/capacity reuse, but a
   scoped `TlsWipeGuard` tracks each vector's high-water written size (`note()` at each row start and
   on exit) and calls `explicit_bzero` on all written key slots on normal return and exception
   unwind, then clears sizes. Bytes above high-water were never written by this or prior wiped
   calls. The local high-ID fallback `std::vector<Entry> fb` gets `FbWipeGuard` wiping constructed
   entries before its allocation is freed. This covers success, ordered hops, high-ID/sentinel/
   nonfinite/subnormal fallback, injected allocation failure and populated-key throw unwind without
   introducing a new persistent cache or changing V's ownership/lifetime model.
3. **Denormal FP status through the actual slow path.** Fast scan now routes rows containing finite
   subnormals (`(raw & 0x7f800000)==0 && (raw & 0x7fffff)!=0`) into the existing generic path via
   `exceptional`, so the real V `std::isfinite` slow path runs in the same order as base. No FP
   operation or emulated status flag is added to fast code; on GCC x86 the generic `isfinite`
   denormal-operand status bit matches base exactly, and Clang remains exact (where base also does
   not set it). High IDs/sentinel/nonfinite short-circuit behavior is unchanged.
4. No change to key encoding, narrowed selection math, tie ordering, caller signature, packet
   layout, tolerance, error propagation, locks, syncs, launches or persistent engine state.

## Hypothesis vs rival, conditions, disproof, negative results
- Hypothesis: bounded stack scratch + all-return wipe + high-water TLS/fb cleanup + subnormal
  slow-path routing preserves every observable ID/score/order/FP state of V and y16 on identical
  packets, removes the new persistent selection keys (and zeroes inherited written keys after every
  call), while keeping the production fast path's advantage over base and avoiding new allocations.
- Rival: stack/wipe overhead is unacceptable, cleanup misses an early/exceptional/unwind path, or
  another FP status difference remains. Disproof: any output/raw-bit/FE/MXCSR mismatch vs base/y16,
  any matching key residue after success/fallback/exception/revoke, any fast-path allocation, any
  compile/UB failure. All falsification attempts below passed.
- Negative result (retained as evidence): first draft used `uint64_t scratch[5 * cap]` (40,960 B)
  trusting d158's "7*cap over-allocated vs 5*cap" note. It crashed with SIGSEGV on all-tied rows
  because `BND` writes up to `n_valid = 3*cap` keys; caught before retention and restored to
  7*cap. The d158 over-allocation claim was incorrect.
- Negative result (perf): first cleanup design scrubbed full 65,536 B generic TLS capacity on every
  generic call; L3 timing showed ordered rows=1 580 ns vs base 95 ns (6.1x) / y16 105 ns. Replaced
  with high-water written-slot wipe; ordered rows=1 is 183 ns vs base 170 ns (+13 ns), rows=112
  20,553 vs base 20,506 ns (+0.2%, within noise). Full-capacity removal is not claimed.
- Conditional 3x / measured-replay condition: no end-to-end speed claim here. With fixed overlap,
  exposed share f, local speed s, normalized added cost h, 3x needs f(1 - 1/s) >= 2/3 + h; with
  changed commits per step baseline/candidate b,c and step ratio r use c/(b*r). f,s,h,r are
  unmeasured locally; only coordinator matched replay can test them with frozen packets, guard
  active, native weights, complete elapsed work and exact parity.

## Verification evidence (L1 bounds + L3 host CPU; core 6, one job)
Artifacts reproduce via `cd work/d166 && ./run.sh` (script takes `flock -x .../limits/6 taskset -c 6`;
sets soft limits, `TMPDIR=$PWD`, `PYTHONDONTWRITEBYTECODE=1`; exits non-zero on any failure; removes
binaries/generated includes via trap). Logs: `results_*.txt`, `verify_final.log`.

- **Pin/patch closure** (`verify.py`, `verify_final.log`): 4 key digests, 253 manifest entries, 126
  files/tree, only dspine2.cpp changed, forward/reverse patch exact. PASS.
- **Differential + independent oracle** (`diff.cpp` extracting base/y16/d166 units verbatim):
  621 cases × 3 implementations = 1,863 function calls, 4,127 row-cases (oracle checked each row;
  2,658 exact-order unordered boundary checks with raw score bits/ID sequence; all 4,127 sorted-set
  checks). Cases cover modes 0–28: quantized values, duplicate-ID ±0 ties, extremes/subnormals,
  NaN/±Inf/sNaN valid vs sentinel short-circuit, high IDs, sentinel fill, alternating exceptional
  rows, dense finite-normal narrowing buckets, and targeted ±0 boundary with unmasked-threshold
  sensitivity; widths around fast eligibility (`k`/`w` 0..2048, `k_out=64/65`, `k_pr=64/65/1024`);
  rows 0..128; ordered/unordered. Results:
  - GCC 16.2.1 `-O3 -DNDEBUG -fno-fast-math -ffp-contract=off` (`results_diff_gcc.txt`):
    `d166_fields_delta=0 d166_flags_delta=0 d166_status_delta=0`; y16 candidate had
    `y16_status_delta=61` (only MXCSR denormal bit differences on subnormal rows), confirming the
    control condition and the fix.
  - Clang 23.1.8 same flags (`results_diff_clang.txt`): `d166_fields_delta=0 d166_flags_delta=0
    d166_status_delta=0`, `y16_status_delta=0` (base Clang `isfinite` does not set that bit; exact
    parity still holds).
  - Retained order, raw score bits, invalid/high IDs, sentinel padding, signed zeros, duplicate-ID
    ties, k_out/k_pr boundaries, ordered set/ties and unordered sequence all exact vs base and y16.
- **Negative controls / mutation sensitivity** (`results_controls_gcc.txt`,
  `results_controls_clang.txt`): mutants generated from patched source: `no_subnormal`, `order`,
  `sign`, `tie`, `rank`, `highid`, `thresh_nomask`, `narrow_shift` — all 8 caught on GCC; on Clang 7
  caught and `no_subnormal` survives only because base Clang itself does not set the MXCSR denormal
  bit (documented compiler-status-only control). Cleanup controls (`results_cleanup_gcc.txt`):
  unpatched y16 after actual `scrub_host_staging` leaves 7,168 matching keys in the 57,344 B block
  (7,232 total across blocks); mutant removing TLS wipe leaves 8,192 matches in 4 blocks; mutant
  removing fast wipe records 0 `explicit_bzero` bytes; mutant removing `fb` wipe leaves nonzero
  bytes in the freed 24,576 B block. All controls detected.
- **Cleanup / revocation / exception unwind / failure control** (`cleanup.cpp`, wrapped
  `operator new/delete`, wrapped `explicit_bzero`, actual extracted V `scrub_host_staging`):
  - Fast unordered call: `alloc_calls=0 alloc_bytes=0`, `bz_calls=1 bz_bytes=57344`; live allocation
    scan matching keys=0 (4 live blocks are test input/output only).
  - Ordered `k=16`: first call allocations 4/65,536 B (V TLS capacity only; no 57,344 B block),
    `bz_calls=2 bz_bytes=512` (keys 48 + keep 16 high-water); second call 0 allocations; scan 0.
  - Ordered wide radix `k=1024`: high-water wipes all four vectors `bz_calls=4 bz_bytes=65536`;
    scan 0.
  - Unordered fallback (row 1 all subnormals): fast early return + generic; `bz_calls=4
    bz_bytes=114688` (stack fast wipe + generic keys/keep/bnd); scan 0.
  - High-ID fallback: freed `fb` block `free_checked=1 free_nonzero=0`; `bz_bytes=90152`; scan 0.
  - Actual `scrub_host_staging(e,true)` after fallback zeroes Engine rank IDs/vals (scans before/
    after are 0; `bz_bytes=49156` including `spec_drafts`).
  - Another-thread revoke: worker thread performs fallback merge, returns and stays alive holding
    its TLS allocations; main thread scans (19 live blocks, 294,968 B) matches=0, runs
    `scrub_host_staging` (Engine arrays zero), scans again matches=0; worker joined.
  - Injected `bad_alloc` on generic `reserve` (size 16,384): exception propagates (`caught=1
    hits=1`); guard leaves scan matches=0 (no keys written before throw).
  - Populated-key unwind (mutant throws after 3,072 keys pushed): `caught=1 bz_calls=1
    bz_bytes=24576`; scan matches=0.
- **Sanitizers**: clang 23.1.8 `-fsanitize=undefined,bounds -fno-sanitize-recover=all
  -D_GLIBCXX_ASSERTIONS` over the full differential matrix: 0 warnings, exact parity
  (`results_diff_ubsan.txt`). Clang `-fsanitize=address,undefined,bounds -fno-sanitize-recover=all
  -D_GLIBCXX_ASSERTIONS` (`-O1`, `ASAN_OPTIONS=detect_leaks=0:quarantine_size_mb=64`, virtual limit
  raised only for ASan shadow before process start): 0 errors, exact parity, RSS 153,580 KiB
  (`results_diff_asan.txt`). `run.sh` skips ASan only when the enclosing shell's hard address-space
  limit prevents shadow mapping; the recorded ASan run used the same patched file
  (`ulimit -S -v unlimited` in a top-level shell) and the documented command below.
- **Actual memory / stack / limits**: GCC `-fstack-usage` (`results_stack_usage.txt`):
  d166 fast helper frame 65,760 B (y16 8,448 B), d166 wrapper 24,912 B dynamic,bounded (y16 16,688
  B; base 8,512 B). Worst call chain fast helper inside wrapper ~90.7 KiB stack, well below 8 MiB
  thread stack; no heap growth from fast path; TLS capacities remain V's 65,536 B/thread (zeroed
  after generic calls). Peak compile RSS 369,452 KiB; test/bench process RSS 8.5–11.6 MiB; ASan
  153,580 KiB; work scratch 268 KiB. All under 650 MiB RSS / 64 MiB scratch; no core dumps/files
  over limit. No launch/sync/coord/transport rounds added or changed.
- **Overhead (L3 single-core, noisy, relative only; `results_bench_gcc.txt`)**: unordered
  rows 1/8/64/128 k=1024: d166/base 0.698/0.630/0.576/0.580, d166/y16 1.096/1.028/1.033/1.024.
  Ordered k=16 rows 1/8/16/112: d166/base 1.077/1.033/1.019/1.002, d166/y16 1.071/1.023/1.013/1.027
  (absolute +13/+31/+37/+38 ns, rows=112 within noise). Synthetic all-subnormal rows=8:
  d166/base 1.248, d166/y16 1.480 (forced generic slow path plus per-row fast pre-scan/wipe; rare
  input class, semantics preserved). These are host-merge timings only, not tok/s or complete-step
  measurements.

## Properties / limits / remaining risks
- Fast eligibility, key bijection, invalid/high-ID/sentinel filtering, signed-zero duplicate-ID
  boundary ordering, narrowing rank invariants, sentinel padding and output layout are unchanged
  from a138/d158; added checks only route subnormal rows to generic and wipe scratch. 7*cap stack
  bound is fixed compile-time; no variable allocation/overflow on valid fast eligibility.
- Verified x86_64 GCC 16.2.1 / Clang 23.1.8 standard FE_ALL_EXCEPT + MXCSR status bits 0..5; no
  unmasked trap tests, no non-x86 toolchain, no full HIP/runtime build (prohibited here), no real
  packets/transport/device/model. Extracted verbatim units are not the whole shared library.
- In-flight concurrent revocation during an active merge still relies on the existing Engine
  cancel/drain precondition (V); after return, no new stack/heap selection keys persist and
  another-thread revocation sees zero. V's generic TLS vector allocations remain reusable per
  thread (zeroed contents), and base V's other temporary allocations are outside this patch.
- Other engineer owns permanent tests; none were modified here. The differential covers the
  previously missing raw-sequence, finite/exceptional/finite transition, equal-ID ±0 cutoff,
  narrowing and fallback cases; a permanent raw-sequence/memory-cleanup test belongs in the repo
  test change before merge. No tolerance, caller, packet or test was changed.

## Reproduce
```
cd work/d166
./run.sh                 # verify pins/patch, build/run GCC+Clang diff, controls, cleanup, UBSan, bench; ALL PASS
# manual ASan run (needs soft virtual unlimited for shadow mapping; same patched source):
python3 gen.py /tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y16 runtime/src/dspine2.cpp funcs.inc scrub.inc
( ulimit -S -c 0 -f 16384; ulimit -S -v unlimited
  export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD" ASAN_OPTIONS=detect_leaks=0:quarantine_size_mb=64
  clang++ -std=c++20 -O1 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
    -fsanitize=address,undefined,bounds -fno-sanitize-recover=all -D_GLIBCXX_ASSERTIONS \
    diff.cpp -o diff_asan && /usr/bin/time -f 'ASan run RSS %M KiB' ./diff_asan
  rm -f diff_asan funcs.inc scrub.inc )
```
Inputs are read-only; no network, services, hardware, HIP build, source checkout edits, commits or
delegation. `d166.patch` is the only production deliverable; apply to a clean candidate copy for
re-pin/review.

## Evidence level / next consumer
L1 bounds proof + L3 host CPU differential/FP/cleanup/memory/timing. Not L4-L7; no model weights,
device, transport, or end-to-end task/speed evidence. Next named consumer: coordinator/lead A for
re-pin, fresh paired independent review, permanent test integration by test owner, and only then a
separately authorized matched target replay under the future protocol in PLAN.md. No merge,
deployment, hardware, cluster or service action taken or approved.
