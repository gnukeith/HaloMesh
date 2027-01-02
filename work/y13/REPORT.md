# REPORT — y13: P1 CPU merge at maximum depth 8, exact native order

**Evidence level: L3 (host prototype).** Everything below is a CPU measurement of one
function on this dev machine. No HIP, no cluster node, no model, no service, no network.
No inference-speed number is claimed or extrapolated from these timings.

## 1. Result

`dspine2_merge_topk(..., ordered=false)` with `k_per_rank = k_out = 1024` can be made
**1.45x to 3.45x faster** with a **bit-identical output sequence** (not just an equal set),
measured at rows 1 and rows 8 on random-finite, concentrated, adversarial-tie and
sorted-group inputs. No measured configuration regressed.

The change is a new gated fast path plus a 4-line gate in `dspine2_merge_topk`; the
original body is untouched. Patch: `work/y13/patch/dspine2_merge_topk.patch` (229 lines).

## 2. What was pinned and what was measured

Input source, read-only:
`review/reference-v8/kernels/runtime/src/dspine2.cpp`
sha256 `6484628161e11b5bd3a3a088d5879bcc0aed65bb79b8f83731a9fc933b1e0cab`.
`dspine2_merge_topk` is lines 624-813; extracted verbatim to
`work/y13/extracted/merge_topk_pinned.inc`
sha256 `52570f947634c883648fadf08f994e22dff953b72c318a5e072f0d85f5c1763f`.

Hot call site: `dspine2_allgather_topk` -> `dspine2_merge_topk(..., ordered=false)` with
`k_cand = kDspine2Pass1TopK = 1024`. Depth bound `kDspine2Block = 8`. The other call site
(`kDspine2TopM`, `ordered=true`) is untouched and covered by tests.

Build flags used for every measurement, matching `runtime/CMakeLists.txt`:
`-std=c++20 -O3 -DNDEBUG -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror`.
No `-march`, no intrinsics, no new dependency, no CPU-feature assumption.
Compiler: g++ 16.2.1. CPU: AMD Ryzen 7 9800X3D, core 7 via `taskset`, one job,
`ulimit -v 819200` (800 MiB), `ulimit -f 16384`.

## 3. The order contract that had to be preserved

With `ordered=false` and `n_valid > k_out`, the pinned output is exactly

    out = [keys with b < cut_b, input order]
       ++ [keys with b == cut_b and (k & ~1) < T, input order]
       ++ [keys with b == cut_b and (k & ~1) == T, input order, truncated to keep]

where `b = k >> 53` is the top 11 bits of the descending-mapped score, `T` is the masked
value of the keep-th smallest key, and input order is rank-major then index. This is a
**sequence**: `dspine2_pass1_prefix_lengths` and `dspine2_select_token` consume positions,
so a reordered-but-equal set changes stopping lengths and sampled draws.

Two order traps found and handled:

1. `std::nth_element` **reorders** the range it is given. The pinned code selects on
   `bnd_buf` and then rescans the untouched `keys` array. My first candidate selected in
   place and rescanned the scrambled buffer; the differential test caught it immediately
   (13 of 28 cases mismatched). The fix is to select on a scratch copy and keep the
   boundary array in input order.
2. The pinned order groups by the **top-level bucket first**, then input order inside the
   boundary bucket. A second-level radix split that emits block-by-block would therefore
   change the order even though it selects the same keys. That is why the narrowing below
   is used only to find the threshold, never to emit.

## 4. What the patch does

1. **Gate**: `if (!ordered && k_out > 64u && fast(...)) return;`. Under `k_out > 64` the
   pinned `n_valid <= 64` branch (whose output order is introselect-dependent) is
   unreachable, so that branch is never re-implemented. Everything else — `ordered=true`,
   the TopM call site, high-id fallback — runs the original code byte for byte.
2. **Vectorizable key build**: keys are stored at fixed input positions with no
   data-dependent store address, so GCC auto-vectorizes the loop (reported: "loop
   vectorized using 16 byte vectors and unroll factor 4", baseline SSE2 only).
3. **Fused validity**: `id != UINT32_MAX` and finiteness are computed on the raw bit
   pattern, so no FP compare and no `std::isfinite` call is in the loop.
4. **One branch-free split pass** replaces the pinned split plus its two later full-key
   rescans: `b < cut_b` goes straight to the keep buffer, `b == cut_b` to the boundary
   buffer, both with unconditional stores and conditional index bumps.
5. **Cache-local radix cut instead of quickselect** for large boundary buckets: an
   in-place 11-bit narrowing (8 KiB table, already resident) reduces the bucket before
   any comparison-based selection, and stops at the first digit that fails to split it.
6. **Branch-free append** of the strictly-below group, then a bounded append of the
   equality group.

Memory: 56 KiB thread-local scratch plus an 8 KiB stack histogram, against the pinned
64 KiB of thread-local vectors plus the same histogram. One allocation instead of four.

## 5. Cost explanation (measured, not assumed)

Phase replica `work/y13/phases.cpp`, per row, ns (rows=8):

| shape | build | hist | split | select | append | emit | sum |
|---|---|---|---|---|---|---|---|
| random_finite | 1320 | 953 | 1830 | 87 | 57 | 343 | 4590 |
| concentrated | 1473 | 1132 | 2103 | 13764 | 7926 | 398 | 26795 |
| adversarial_ties | 1462 | 1113 | 2053 | 1930 | 1188 | 395 | 8140 |
| sorted_groups | 1329 | 875 | 1846 | 743 | 505 | 345 | 5643 |

The pinned function makes five passes over the 3072-key array (build, histogram, split,
two boundary rescans); the patch makes two. For random data the boundary bucket is ~85
keys, so the selection is noise and the win is the pass count. For concentrated data the
whole cost is the boundary bucket, and the pinned `std::nth_element` over 3072 keys
dominates.

Isolated selection micro-benchmark (`work/y13/nth_micro.cpp`), m=3072, need=1024:

| input repetition | memcpy | nth_element |
|---|---|---|
| same array every call | 101-128 ns | 1.37-2.97 us |
| 8 arrays rotating | 142-160 ns | 22.1-28.8 us |
| 32 arrays rotating | 190-226 ns | 32.0-37.7 us |

Quickselect's partition loops mispredict badly when the input is not repeated, which is the
production case. This is why the patch narrows with counting instead of comparing. The
same repetition effect inflates every rows=1 number in this report, for both
implementations; rows=8 and the rotating-input runs are the honest ones.

**Depth behaviour** (`work/y13/results/rowsweep.txt`, per-row ns):

| rows | random pinned | random cand4 | concentrated pinned | concentrated cand4 |
|---|---|---|---|---|
| 1 | 8574 | 4448 | 12592 | 8420 |
| 4 | 7741 | 4517 | 13001 | 8230 |
| 8 | 15486 | 4517 | 28795 | 8355 |

The candidate's per-row cost is flat in depth. The pinned per-row cost roughly doubles
from rows 1 to rows 8 on bucket-heavy data. The likely mechanism is L1 set aliasing: at
rows 8 the three rank blocks are 32 KiB apart (`stride = rows * k_per_rank`), so the six
input streams compete for the same 8-way sets, and the pinned scalar `push_back` loop is
latency-bound while the vectorized build is not. This is a hypothesis consistent with the
data, not a measured cache-miss count.

## 6. Correctness evidence

- **Differential, fixed shapes**: 28 cases (rows 1 and 8; random, concentrated, adversarial
  ties, sorted groups, sentinel/NaN/inf/signed-zero mix, ids >= 2^31, overlapping ids,
  sparse validity, `ordered=true`, k_out 16 and 32). Compared with `memcmp` on `out_ids`
  and on the raw bits of `out_vals`. **0 mismatches** (`results/selftest.txt`).
- **Differential, randomized**: 60,000 cases over 3 seeds, random rows/k_per_rank/k_out/
  ordered/value-mode/id-mode/validity patterns. **0 mismatches**, 20,713 of them with the
  fast-path gate open (`results/fuzz_seed1.txt`, seed2, seed3).
- **Negative controls** (`results/negctl.txt`), 18 cases, all detected:
  reversed output, sorted output (same set, different order), a threshold off-by-one
  mutant, and a mutant that emits the equality group interleaved instead of appended. The
  mutants are real code mutants generated from the candidate by `build.sh`, not
  post-hoc shuffles. Where the mutated branch is unreachable (high-id fallback,
  `keep == n_valid`) the control is reported as not-reached rather than counted as a pass.
- **Signed zero, sentinels, invalids, boundary bucket**: all covered by the fixed shapes;
  the overlapping-id shape deliberately violates the three-disjoint-range property and is
  bit-identical, so **the patch assumes nothing about id disjointness**.

Floating point: the patch adds no floating-point arithmetic. It only reads the raw bit
pattern with `std::memcpy` and does integer work, so `-ffp-contract=off` and
`-fno-fast-math` cannot change any result. The key packing and unpacking are the pinned
expressions (the packing is rewritten branch-free but verified identical, including the
`-0.0` fixup that maps `-0.0` and `+0.0` to the same descending field with the
neg-zero bit as tiebreak).

## 7. Paired timings (median of 7 reps x 2000 interleaved calls)

Rotating inputs, 32 buffers (`results/bench_rot32.txt`):

| shape | rows | pinned ns | cand4 ns | ratio |
|---|---|---|---|---|
| random_finite | 1 | 8920.9 | 4465.6 | **2.00** |
| random_finite | 8 | 101926.5 | 38686.9 | **2.64** |
| concentrated | 1 | 13369.6 | 8700.9 | **1.54** |
| concentrated | 8 | 229950.8 | 69650.0 | **3.30** |
| adversarial_ties | 1 | 12872.5 | 8716.2 | **1.48** |
| adversarial_ties | 8 | 107850.0 | 73027.4 | **1.48** |
| sorted_groups | 1 | 9729.2 | 6203.5 | **1.57** |
| sorted_groups | 8 | 82974.4 | 49712.8 | **1.67** |

Single hot input (`results/bench_hot.txt`) agrees within noise on every row
(random rows 8: 96005.2 vs 36534.8 = 2.63; concentrated rows 8: 238741.6 vs 69572.3 = 3.43).

Cold first call in a fresh process, setup charged (`results/cold.txt`):
rows 8 pinned 193426 ns vs cand4 46367 ns; rows 1 pinned 29115 ns vs cand4 12483 ns.

## 8. Ablation (all bit-identical, all in the same harness)

| variant | idea | worst case | best case |
|---|---|---|---|
| cand1 | fused build+histogram, boundary-only rescans | 0.91x (all-ties rows 1) | 2.15x |
| cand2 | vectorizable build + separate histogram | 1.19x | 3.08x |
| cand3 | + radix narrowing, no guard | 1.18x | 3.43x |
| **cand4** | + no-spread guard, floor 256 | **1.45x** | **3.45x** |
| cand5 | + varying-bit prefilter | 1.43x | 3.17x |

cand5 was rejected: the extra OR/AND reduction costs more than the one wasted histogram
pass it removes.

## 9. Falsifiable conditions for 3x or better on this function

3x or better is reached when **both** hold: (a) rows >= 7, and (b) the boundary bucket is
either small (<= 256 keys, so the pinned rescan passes dominate) or large and
non-degenerate (> 256 keys with more than one distinct score in the bucket, so the pinned
quickselect dominates). It is **not** reached for all-ties data at any depth (1.48x), where
the pinned `nth_element` happens to be cheap and the narrowing costs one wasted pass.
Falsifier: rerun `harness bench2 4 2000 7 32` with a distribution that has one distinct
score and rows 8; if the ratio exceeds 3x there, this analysis is wrong.

## 10. Limitations and what is not claimed

- **The patch is not compiled in situ.** `dspine2.cpp` needs HIP headers, which this task
  forbids. The extracted function plus the gate compile clean under
  `-Wall -Wextra -Werror`; the surrounding file was not rebuilt.
- **No engine-level measurement.** I did not measure what fraction of a decode step the
  merge is, so I make no claim about tok/s, TTFT or prefill. The brief forbids assuming an
  unmeasured phase fraction.
[Local workflow details omitted.]
  would be L7).
- **Reviewer gate not satisfied.** Nothing here is approved, merged or deployable. The
  paired independent review required by `review policy` has not been requested or
[Local workflow details omitted.]
- The two defensive `return false` guards (cut bucket out of range, empty boundary
  bucket) are provably unreachable and therefore untested; they exist so that an
  unexpected state falls back to the original body instead of reading out of bounds.
- Benchmark caveat: every rows=1 number repeats one input, so branch-predictor memorization
  flatters both implementations there.

## 11. Smallest next implementation

Apply `patch/dspine2_merge_topk.patch` to a private copy on the build machine, build
`halomesh_runtime` with the pinned flags, run `runtime_tests`, then time the P1 merge in
isolation inside a real step with fresh (non-repeating) candidate data. That is the first
step that could move this from L3 to L4/L5; it is out of scope here.

## 12. Reproduction

    cd work/y13 && ./build.sh
    ( ulimit -v 819200; ulimit -f 16384; taskset -c 7 ./harness selftest )
    ( ulimit -v 819200; ulimit -f 16384; taskset -c 7 ./harness negctl )
    ( ulimit -v 819200; ulimit -f 16384; taskset -c 7 ./harness fuzz 20000 20251230 )
    ( ulimit -v 819200; ulimit -f 16384; taskset -c 7 ./harness bench2 4 2000 7 32 )
    ( ulimit -v 819200; ulimit -f 16384; taskset -c 7 ./harness rowsweep concentrated 500 )

Artifact checksums (sha256):

    extracted/merge_topk_pinned.inc   52570f947634c883648fadf08f994e22dff953b72c318a5e072f0d85f5c1763f
    candidate4_unordered_fast.inc     1ed5db520b3d3d4e153cd53609a52e1a25be0985d7d95be6f955cdf94dad3702
    patch/dspine2_merge_topk.patch    7248af36b4802c0e178ed6878b3bafe0d20c3f63466d498b47ff66094c369c54

`patch/dspine2_merge_topk.patch` was verified to apply to the pinned source and to
reproduce `patch/dspine2.cpp.new` byte for byte.
