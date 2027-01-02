# Candidate B v2 Report: DSpine2 Hybrid Fusion Rebased on Candidate A v2 + LH-A06 Hardening

## Artifacts and SHA-256 Digests

| Artifact | Lines | SHA-256 |
|---|---:|---|
| `cand_b_v2_delta_vs_cand_a_v2.patch` | 1,081 | `215da6ffde33d94ae3089cd7b033f1c9c0b8e464fbc98ad02707b09c17218f9a` |
| `cand_b_v2_overlay_vs_b8.patch` | 14,520 | `77af797a0a10d1e296024532beb7757848a056bee5fe087bc592a7f59bfc9295` |
| `test_cand_b_v2_host.cpp` | 1,305 | `9e5baa7c9d3a451127b842c8a19520a95f2091ff537f4fa7ef1baeac15ec227a` |

Pinned inputs used (read-only):

| Input | Ref / SHA-256 |
|---|---|
| Base repository commit (`b8`) | `db0143abed1c91c5c69f984f0cd69f7df934949d` |
| `cand_a_v2_overlay_vs_b8.patch` | `3fd287f12ba95630f7809ae304c1d7761888a71e80c0b2bbe0285eef551508ac` |
| `cand_b_delta_vs_cand_a.patch` (v1) | `26c13d7422e5b6188f3ed553d01bb7c8856d40977a26ea4baaf26a3682aef332` |
| `test_cand_b_host.cpp` (v1) | `6d6e0f5869783113f7ba9ad4bd0fb0731817f131cf954151f86f682a944d4bec` |
| `lh-a06-verified/REPORT.md` | `d361a1741b91654a2682601f66a72477c4178ea0f4f2dcf47071ab70d43a0d95` |

## Summary

Candidate B v2 rebases Candidate B v1 (DSpine2 + Suffix/Edit Hybrid Fusion, stream-scaled Dinkelbach stopping, `ordered = false` Pass-1 merge, and the single 3,080,192-byte page-aligned coherent host staging slab) cleanly onto **Candidate A v2** with zero conflicts. On top of that rebase, it folds in `LH-A06` Fix 1 (zero-extra-VRAM balanced `index_queries` chunking) and `LH-A06` Fix 2 (`kDecodeMetaOff = 8192` defense-in-depth plus expanded regression tests in `test_runtime.cpp` and `test_cand_b_v2_host.cpp`).

Zero edits were made to `control-plane/`, `kernels/hip/index.hip`, `kernels/runtime/src/runtime_ops.hip`, `CMakeLists.txt`, `runtime.map`, or RDMA wire formats. Native published weights, precision, and exact greedy/sampled distributions are untouched.

## Diff Stats

Delta vs Candidate A v2 (`cand_b_v2_delta_vs_cand_a_v2.patch`):

```text
 kernels/runtime/src/dspine2.cpp          | 270 ++++++++++++++++++++++++-------
 kernels/runtime/src/engine.cpp           |  20 ++-
 kernels/runtime/src/forward.cpp          |  10 +-
 kernels/runtime/src/prefix.cpp           |   6 +-
 kernels/runtime/src/runtime_internal.hpp |  50 +++++-
 kernels/runtime/src/spec.cpp             | 195 +++++++++++++++++++---
 kernels/runtime/tests/test_runtime.cpp   | 186 ++++++++++++++++++++-
 7 files changed, 636 insertions(+), 101 deletions(-)
```

Full overlay vs `b8` (`cand_b_v2_overlay_vs_b8.patch`):

```text
 32 files changed, 10771 insertions(+), 892 deletions(-)
```

## Candidate A v2 Invariants Preserved

Verified directly on the patched post-merge tree before generating both patches:

1. `eng_hist_rollback` reads `plan.rows[run.row0 + r]` into stack arrays `rb_tok`/`rb_valid` (`forward.cpp:2803-2810`), never `e.arg_host_buf`.
2. `k_signal_seq` unconditionally stores `err` (including `0`) into `device_error_mirror` when `device_error && device_error_mirror` (`runtime_ops.hip:890-898`).
3. `wipe_seq_state` scrubs `s.suffix_stats` with `explicit_bzero` (`engine.cpp:141`).
4. `s->suffix_stats.observe` stays guarded by `!emitted_tokens.empty()` (`forward.cpp:2825-2827`).
5. `test_cand_a_v2_regressions()` (`test_runtime.cpp:7744-7972`) is kept and expanded rather than replaced.

## LH-A06 Fix 1: Balanced `index_queries` Chunking (Zero Extra VRAM)

Added `index_chunk_step(unsigned count, unsigned cap)` in `runtime_internal.hpp:282-286`:

```cpp
inline unsigned index_chunk_step(unsigned count, unsigned cap) {
    if (!count || !cap) return 0;
    const unsigned n_chunks = 1u + (count - 1u) / cap;
    return 1u + (count - 1u) / n_chunks;
}
```

Updated `index_queries` (`forward.cpp:604-610`) to guard `if (!count) return HM_ENGINE_OK;` and step by `step = index_chunk_step(count, cap)` instead of greedy `cap`. Using `1u + (x - 1u) / y` avoids unsigned overflow. Chunk count `n_chunks` is identical to greedy chunking (zero extra VRAM), every chunk stays in `[1, cap]`, and query rows remain independent and deterministic across ranks.

### Launch Savings at `409,600` and `524,288`

Verified against `selection.hpp` (`tile = 1024`), `index_chunk_rows`, and `select_scores` (`index.hip:627-631`): with `HM_TARGET_WGPS = 20`, streaming `select_local<512, 0, false, true>` (1 launch) runs at any context length when `m >= 10` (`2 * m >= 20`), whereas `m <= 9` past `131,584` falls back to two tiled `select_pass` calls (`11 + 11 = 22` launches because `maxima` skips `block_maxima`).

| Context / Layer | `n` | `cr` | `compact` | `cap` | Rows (`T`) | Greedy chunks | Balanced chunks | `select_scores` launches | Delta |
|---|---:|---:|---|---:|---:|---|---|---|---:|
| `409,600` L20 | 409,609 | 1 | false | 81 | 96 | `[81, 15]` | `[48, 48]` | `2 -> 2` | `0` (balanced WGP load) |
| `409,600` L20 | 409,609 | 1 | false | 81 | 128 | `[81, 47]` | `[64, 64]` | `2 -> 2` | `0` (balanced WGP load) |
| `409,600` `cr=2` (L2,8,14) | 204,805 | 2 | false | 163 | 64..128 | 1 chunk | 1 chunk | unchanged | `0` |
| `409,600` compact (L24..36) | 409,609 | 1 | true | 163 | 64..128 | 1 chunk | 1 chunk | unchanged | `0` |
| `524,288` L20 (`R=4 M=16`, `R=8 M=8`) | 524,297 | 1 | false | 63 | 64 | `[63, 1]` | `[32, 32]` | `23 -> 2` | **-21** |
| `524,288` L20 (`R=8 M=9`) | 524,297 | 1 | false | 63 | 72 | `[63, 9]` | `[36, 36]` | `23 -> 2` | **-21** |
| `524,288` L20 (`R=8 M=16`) | 524,297 | 1 | false | 63 | 128 | `[63, 63, 2]` | `[43, 43, 42]` | `24 -> 3` | **-21** |
| `524,288` `cr=2` (L2,8,14, `R=8 M=16`) | 262,152 | 2 | false | 127 | 128 | `[127, 1]` | `[64, 64]` | `23 -> 2` each (`69 -> 6`) | **-63** |
| `524,288` compact (L24..36, `R=8 M=16`) | 524,297 | 1 | true | 127 | 128 | `[127, 1]` | `[64, 64]` | avoids `1:q1:reg512` tail | `0` |

### Audit of `kernels/hip/index.hip` Streaming Threshold

`select_scores` (`index.hip:627-631`) keeps non-cooperative execution and gates streaming `select_local<512, 0, false, true>` on `p.n <= 40960`, `p.n <= 66048 && 5*m >= HM_TARGET_WGPS`, `p.n <= 131584 && 10*m >= 3*HM_TARGET_WGPS`, or `2*m >= HM_TARGET_WGPS`. Per instructions, `index.hip` was left unmodified: widening the `131,584` heuristic for `m <= 9` without a target GPU A/B benchmark could regress solo long-context decode (repeated logits reads across `2 * m` workgroups).

## LH-A06 Fix 2: `kDecodeMetaOff = 8192` Byte-Budget Proof and Hardening

Moved `kDecodeMetaOff` from `64` to `8192u` in `runtime_internal.hpp:115-121` and reused it in `forward.cpp:2444-2452` (removing the duplicate local formula and adding `static_assert(sizeof(DecodeState) <= kDecodeMetaOff)`).

### Exact `arg_host_buf` Byte Budget

`engine.cpp:773` allocates `arg_host_buf` as `kMaxRows * 2 * sizeof(uint32_t) = 8192 * 2 * 4 = 65,536` bytes.

| Byte Range | Size (B) | Owner / Phase | Overlap Check |
|---|---:|---|---|
| `[0, sizeof(DecodeState))` | `<= 128` | `DecodeState` H2D staging (`forward.cpp:1713`) | `128 <= 8,192` |
| `[0, 8 * kSpecBatchRows)` | `4,608` | Greedy head readback (`forward.cpp:445, 1875`) | `4,608 <= 8,192` (`3,584` B headroom) |
| `[8,192, 16,256)` | `8,064` | Pinned row meta at `rows = kSpecBatchRows (576)` (`14 B/row`) | Disjoint from `[0, 4,608)` and `[32,768, 65,536)` |
| `[8,192, 32,762)` | `24,570` | Pinned row meta at `rows = 1,755` (`14 B/row`) | Max row count disjoint from `h_in` at `32,768` |
| `[8,192, 65,536)` | `57,344` | Pinned row meta at `rows = kAttnBatchRows (4,096)` (`14 B/row`) | **Exact fit**: `8,192 + 4,096 * 14 = 65,536` |
| `[32,768, 49,152)` | `16,384` | `h_in` = `arg_host_buf + kMaxRows` (post-sync sharded verify / dspark) | Disjoint for `rows <= 1,755`; post-sync otherwise |
| `[49,152, 65,536)` | `16,384` | `h_out` = `arg_host_buf + kMaxRows + 4096` (post-sync sharded verify) | Disjoint for `rows <= 1,755`; post-sync otherwise |

**Important size note:** `8192 + kMaxRows * 14 = 8192 + 8192 * 14 = 122,880` bytes, which exceeds the existing `65,536`-byte `arg_host_buf`. Because `forward.cpp:2448` gates `pinned_meta` strictly on `rows <= kAttnBatchRows` (`4,096`), `kMaxRows` rows never use `arg_host_buf` metadata staging (rows `4,097..8,192` use stack arrays). Therefore `arg_host_buf` stays at `65,536` bytes with zero extra pinned coherent RAM, and `static_assert(kDecodeMetaOff + size_t(kAttnBatchRows) * 14u <= size_t(kMaxRows) * 2u * sizeof(uint32_t))` enforces the exact bound. For `rows in [1756, 4096]`, metadata remains temporally disjoint from `h_in`/`h_out` and `readback_args` because `target_layers` and `check_device_error` synchronize before `HeadProjection::prepare` or `verify_sharded_unfiltered_batch`.

`test_runtime.cpp:7744-7972` (`test_cand_a_v2_regressions()`) now tests:
- Decode shape / sparse width across `M=1..16` and `131K/400K/524K`.
- Balanced `index_queries` chunking at `count in {64, 72, 128}` with `cap in {63, 127}` plus boundaries (`0, 1, 63, 96, 127, 129`) and live `index_chunk_rows` at `409609`, `524297`, `262152`, and compact `524297`.
- `kDecodeMetaOff` compile-time bounds plus a live buffer test checking zero overlap between `[0, 8 * kSpecBatchRows)`, `[8192, 16256)`, and `h_in` at `32768`.
- Rollback aliasing across `rows in {17, 18, 64, 2409}`: actually stages metadata at `kDecodeMetaOff`, poisons `[0, 8 * rows)` and `[32768, 65536)`, checks `rows <= kSpecBatchRows` stays uncorrupted, then poisons the entire `65,536`-byte buffer and confirms `eng_hist_rollback` from `plan.rows` matches `eng_hist_step`.
- Candidate B hybrid fusion: `ngram_draft_extended` (tail hit, disagreeing draft rejected, `minimum=6` rejects 4-gram and accepts 6-gram, scrubbed history returns 0), one-hot sparse residual `TV <= 1.4e-16` across interior and boundary probabilities, exact greedy parity across all split points `r = 0..8`, and `dspine2_stream_min_cum_prob` edge cases, monotonicity over `s=1..16`, and `k = {4, 3, 2, 2}` for `s = {1, 2, 4, 8}`.
- `SuffixStats` observe / trim / scrub checks.

## Verification Commands and Results

All host compilation and tests ran pinned to CPU 7 (`nice -n 19 ionice -c 3 taskset -c 7`), with `ulimit -v 1048576` on every non-ASan run. No `ssh`, `scp`, `hipcc`, `cargo`, or `hw-runs/` commands were run.

1. **Zero-fuzz forward + reverse patch checks (`-C3 --whitespace=error`):**
   - `git apply --check -C3 --whitespace=error cand_b_v2_delta_vs_cand_a_v2.patch` + reverse `-R` on `b8 + cand_a_v2_overlay_vs_b8.patch`: **`DELTA_FWD_REV_C3=OK`**.
   - `git apply --check -C3 --whitespace=error cand_b_v2_overlay_vs_b8.patch` + reverse `-R` on `db0143ab`: **`OVERLAY_FWD_REV_C3=OK`**.

2. **Host compile of patched runtime sources (temporary `<hip/hip_runtime.h>` shim, `-std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -DHM_TIER1_EAGER_FUSIONS=1 -fsyntax-only`):**
   - `g++` (GCC 16.2.1): `dspine2.cpp`, `spec.cpp`, `engine.cpp`, `prefix.cpp`, `math.cpp`, `forward.cpp`, and verbatim extracted `test_cand_a_v2_regressions()` all **`OK`** (0 warnings).
   - `clang++` (Clang 23.1.8): `dspine2.cpp`, `spec.cpp`, `engine.cpp`, `prefix.cpp`, `math.cpp`, `forward.cpp`, and verbatim extracted `test_cand_a_v2_regressions()` all **`OK`** (0 warnings).

3. **Standalone host verification suite (`test_cand_b_v2_host.cpp`):**
   - GCC 16.2.1 (`-std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`, `ulimit -v 1048576`):
     - `SUMMARY checks=28872 fails=0`
     - `TV_CHECK dspine2_prefix cond_tv=6.70e-01 total_tv=2.60e-17 chi2=8.4234 max_bin_err=0.00148`
     - `TV_CHECK suffix_boundary_onehot cond_tv=8.15e-17 total_tv=8.15e-17 chi2=10.2784 max_bin_err=0.00114`
     - `TV_CHECK suffix_rare_onehot cond_tv=1.39e-16 total_tv=1.39e-16 chi2=3.0754 max_bin_err=0.00085`
     - `DINKELBACH s=1 th=0.300000 k=4 M_total=5`, `s=2 th=0.397672 k=3 M_total=8`, `s=4 th=0.463908 k=2 M_total=12`, `s=8 th=0.480802 k=2 M_total=24`
     - `SLAB_BYTES=3080192`
     - `CHUNK_SAVINGS 524K_L20_64=23->2 524K_L20_72=23->2 524K_L20_128=24->3 524K_cr2_128=69->6`
     - `ARG_HOST_BYTES=65536 META_OFF=8192 ATTN_END=65536 MAX_END=122880`
     - `TEST_SIGNAL_MIRROR PASS`
   - Clang 23.1.8 (`-std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`, `ulimit -v 1048576`): **`GCC_CLANG_BYTE_IDENTICAL=OK`**.
   - Clang 23.1.8 ASan/UBSan (`-std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer`, `ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`, no `ulimit -v` because ASan shadow mapping exceeds 1 GiB): **`ASAN_UBSAN_BYTE_IDENTICAL=OK`**.

4. **Mutation checks (temp copies, CPU 7, `ulimit -v 1048576`):**
   - `MUT1_GREEDY_CHUNK=CAUGHT` (reverting `index_chunk_step` to greedy `cap` fails).
   - `MUT2_META_OFF_64=CAUGHT_BY_STATIC_ASSERT` (reverting `kDecodeMetaOff` to `64` fails compilation).
   - `MUT3_COND_MIRROR=CAUGHT` (re-introducing `if (*dev_err)` in the `k_signal_seq` model fails).
   - `MUT4_RESIDUAL_CLAMP=CAUGHT` (dropping `max(0, ...)` clamp in `exact_verify_marginal` fails).

## Red-Flag and Privacy Scans

`perf_redflag_scan.py --files work/cand-b-v2/cand_b_v2_delta_vs_cand_a_v2.patch`: 4 hits (1 HIGH, 3 CHECK):

- `patch:522` `HOST_SYNC` (`prefix.cpp:604` `hipStreamSynchronize`): **False positive** (pre-existing context line in `hm_engine_revoke_scope`).
- `patch:475` `ALLOC_IN_PATH` (`engine.cpp:558` `hipFree(e.kv_pages)`): **False positive** (pre-existing teardown context line).
- `patch:233` `ALLOC_IN_PATH` (`dspine2.cpp:917` `hipHostMalloc`): **Justified** (one-time load-time slab allocation in `dspine2_init_caches`, never per-step).
- `patch:233` `SLOW_MEMORY_TYPE` (`dspine2.cpp:917` `hipHostMallocCoherent`): **Justified** (matches existing `e.arg_host_buf` coherent staging on unified memory; benchmark vs `hipHostMallocDefault` on target GPU before deploy).

Regex scan across `cand_b_v2_delta_vs_cand_a_v2.patch`, `test_cand_b_v2_host.cpp`, and added lines of `cand_b_v2_overlay_vs_b8.patch` for `/home/<user>/` paths, em-dashes, en-dashes, private IPs, cluster hostnames, owner handles, and debug/TODO markers: **0 hits (`CLEAN`)**.

## Still Pending (Not Verified Here)

- Real `hipcc --offload-arch=gfx1151` cross-build, full `test_runtime` execution, and `audit_isa.py`.
- Live GPU tests covering `k_signal_seq` mirror store execution, end-to-end `forward_execute` forced-rejection rollback, and `index_queries` balanced chunk dispatch.
- Cluster A/B benchmark gate across all four dimensions: TTFT (cold, warm-prefix, queued), decode tok/s (solo, concurrent aggregate, slowest-stream floor, ITL p99), cold prefill tok/s, and exact greedy + `temp > 0` sampled parity (including `HybridAgree` inline RTT cost and `hipHostMallocCoherent` staging latency at `409,600` and `524,288`).
- Independent pre-deploy review before any cluster push.

## Action Queue (In Exact Order)

1. **Run independent review** on `work/cand-b-v2/cand_b_v2_delta_vs_cand_a_v2.patch` and `work/cand-b-v2/REPORT.md` (and confirm Candidate A v2's `control-plane/` + `runtime_ops.hip` hunks in `cand_b_v2_overlay_vs_b8.patch`). Blocked on nothing; can start now.
2. **Cross-compile with `hipcc --offload-arch=gfx1151`**, run the full `runtime_tests` binary (including the upgraded `test_cand_a_v2_regressions()`), and run `audit_isa.py` on the dev/build machine. Blocked on step 1 sign-off.
3. **Run paired A/B GPU parity and 4D performance benchmark** comparing `cand-a-v2` vs `cand-b-v2` at `409,600` (with `HALOMESH_MAX_CONTEXT_TOKENS=524288` or `1048576`) and `524,288` across `R in {1, 2, 4, 8}`, `M in {1, 4, 8, 9, 16}`, plus live `k_signal_seq` and forced-rejection rollback tests. Blocked on step 2.
