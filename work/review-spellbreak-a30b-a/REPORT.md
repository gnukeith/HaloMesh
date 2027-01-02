# Stage 4 Independent Pre-Deploy Review: `spellbreak-a30b` (`LH-DEC22`)

[Local workflow details omitted.]
- **Target:** `spellbreak-a30b` (`-49` net LOC in `kernels/runtime/` on top of approved `spellbreak-a30`)
- **Base commit:** `fb57e40b4e04c64790212a190717879d1accedd8`
- **Verdict:** **APPROVE**

## What this change does

`spellbreak-a30b` makes two surgical fixes inside `kernels/runtime/` (net `+30 / -79 = -49` LOC across 5 files):

1. Fixes the live-reproduced `HM_ENGINE_E_PROTOCOL` (`status 9`) failure on `temperature > 0` sharded speculative decoding by replacing host `double(logit) * double(inv_t)` scaling in `spec.cpp` and `forward.cpp` with a shared helper `sharded_softmax_prob` that performs `const float scaled = logit * inv_t;` first (under `-fno-fast-math -ffp-contract=off`), matching the GPU `k_logits_softmax_stats` and `k_logits_verify_stats` `v_mul_f32_e32` scaling bit-for-bit.
2. Removes `SuffixStats` and `SeqState::verify_drafts` completely (eliminating the `-21.7%` short file-edit regression and `409,647` token-163 divergence), restoring direct `s->available_drafts()` calls while preserving A19 concurrent `draft_cap` backoff and DFly2 (`kDflyRows = 6`, `shortlist = 4096`).

## Changes and why

| Area / file | Delta | What changed | Why |
|---|---|---|---|
| `kernels/runtime/src/runtime_internal.hpp` | `+8 / -41` (`-33`) | Added `sharded_softmax_prob(float logit, float inv_t, float max_v, double sum_v)`; deleted `SuffixStats` struct, `SeqState::suffix_stats`, and `SeqState::verify_drafts` | Aligns host softmax scaling with GPU float32 `v_mul_f32_e32`; removes regressive suffix trimming |
| `kernels/runtime/src/spec.cpp` | `+2 / -5` (`-3`) | Replaced inline `std::exp(double(out_logits[k]) * double(inv_t[k]) - double(globals[k].max_v)) / globals[k].sum_v` with `sharded_softmax_prob(...)`; kept `if (!(qd > 0.0 && qd <= 1.0)) return HM_ENGINE_E_PROTOCOL;` unchanged | Prevents sharp-peak `qd > 1.0` overshoot on non-power-of-two temperatures (e.g. `T=0.6`) without clamping or loosening fail-closed checks |
| `kernels/runtime/src/forward.cpp` | `+1 / -9` (`-8`) | Replaced inline `p_d` formula in `verify_sharded_unfiltered_batch` with `sharded_softmax_prob(...)`; removed `s->suffix_stats.observe(...)` call | Keeps target `p_d` exact with `k_logits_verify_stats` and removes dead `SuffixStats` observation |
| `kernels/runtime/src/engine.cpp` | `+2 / -8` (`-6`) | Removed `explicit_bzero(&s.suffix_stats, ...)`, removed `trim` lambda in `batch_draft_counts`, replaced `s->verify_drafts(...)` with `s->available_drafts()` in `batch_draft_counts` and `step_plan_build` | Complete removal of `SuffixStats` callers |
| `kernels/runtime/tests/test_runtime.cpp` | `+17 / -16` (`+1`) | Added sharp-peak and non-finite/zero-sum tests for `sharded_softmax_prob`; updated `test_suffix_backoff` to check `available_drafts()` and `draft_cap(...)` without `SuffixStats` | Covers the exact `T=0.6` sharp-peak failure mode and non-finite fail-closed behavior |

## Checklist Verification

### 1. Artifact Integrity, Source Tree Parity & C ABI Compatibility

All 5 pinned read-only artifacts were hashed and stat-checked at both review start and review end. Start == End == Pinned on all 5:

| Artifact | Mode | Size | SHA-256 (Start == End == Pinned) |
|---|---|---|---|
| `spellbreak_a30b_delta_vs_a30.patch` | `0644` | 11,172 | `7600bc3c32303a6303253e33fe18d13e7e184fd40e0d9f9809680b614e50395c` |
| `spellbreak_a30b_overlay_vs_fb57e40b.patch` | `0644` | 63,464 | `c01e67ad25c4949e754dba20942b20fa47b80afbfbfc3f9e108ce229ec330a6a` |
| `libhalomesh_runtime.so` | `0555` | 12,456,384 | `dbbd4ad842175d0d62ad0e5b9219c6991a4c390147f5dd9734feaef4184ab6bb` |
| `libhalomesh_kernels.so` | `0555` | 10,701,048 | `c007e58042856d3df97349c59cfd16d836d82644d2afa1440c0afbf8c5ad3da5` |
| `test_spellbreak_a30b_host.cpp` | `0644` | 13,690 | `04531f00dddf3926a26230cedfb9154f96d63c653f147c1e8aa6392c935e5485` |

- **Overlay parity (`fb57e40b + overlay` vs `spellbreak-a30b-cross/src/`):** Byte-for-byte identical across the entire tree (only untracked `kernels/build/libhalomesh_kernels.a` build input exists in `spellbreak-a30b-cross/src/kernels/build/`).
- **Delta parity (`spellbreak-a30-cross/src + delta` vs `spellbreak-a30b-cross/src/`):** Byte-for-byte identical across all source files (excluding `control-plane/target` and `kernels/build`).
- **Zero drift vs `spellbreak-a30`:** Verified `diff -rq` returns zero differences in `control-plane/` (excluding `target/`), `kernels/hip/`, and `kernels/include/`.
- **Kernel library identity:** `cmp` confirms `spellbreak-a30b-cross/build-kernels/libhalomesh_kernels.so` is byte-identical (`c007e580...`) to `spellbreak-a30-cross/build-kernels/libhalomesh_kernels.so`.
- **C ABI compatibility (`nm -D --defined-only`):** Identical 20 `T hm_engine_*` dynamic exports between `spellbreak-a30` and `spellbreak-a30b` (`diff -u` empty), and identical `NEEDED` shared libraries. Safe for direct pairing with approved `halomesh-control-plane-spellbreak-a30` (which resolves `hm_engine_*` via `dlopen`).

### 2. Softmax Math Audit, Lossless Integrity & `SuffixStats` Removal

- **Root cause & exact GPU match:** Both `k_logits_softmax_stats` (`runtime_ops.hip:1653-1692`) and `k_logits_verify_stats` (`runtime_ops.hip:1694-1737`) compute `float v = row[c] * p.inv_t;` in binary32, compiled with `-fno-fast-math -ffp-contract=off` (`CMakeLists.txt:63-66`). Direct disassembly of `image.0.hipv4-amdgcn-amd-amdhsa--gfx1151` from `libhalomesh_runtime.so` confirms `v_mul_f32_e32` with zero FMA contraction in both kernels. Host sources (`spec.cpp`, `forward.cpp`, `runtime_internal.hpp`) are likewise compiled with `-fno-fast-math -ffp-contract=off` (`CMakeLists.txt:89-90`).
- **Why the crash occurred and why the fix is exact:** On sharp peaks with non-power-of-two temperatures (for example `peak = 20.0f`, `T = 0.6f`, `inv_t = 1.6666666f`), float32 `peak * inv_t` rounds down to `33.333332061767578125f`, whereas the old `double(peak) * double(inv_t)` evaluated to `33.333332538604736328125`, yielding `exp(+4.768e-7) / 1.0 > 1.0` and tripping `if (!(qd > 0.0 && qd <= 1.0)) return HM_ENGINE_E_PROTOCOL;` (`status 9`). Computing `const float scaled = logit * inv_t;` first makes `double(scaled) - double(max_v) == 0.0` exactly at the maximum element (`exp(0.0) / 1.0 == 1.0`) and `<= 0.0` everywhere else (with `sum_v >= 1.0` guaranteed by `combine_sharded_softmax_stats` since the rank owning `global_max` has `expf(0.f) == 1.f` in its `local_sum`).
- **Fail-closed & zero clamping / tolerance loosening:**
  - `sharded_softmax_prob` returns `0.0` on `!std::isfinite(logit)`, `!std::isfinite(max_v)`, `!(sum_v > 0.0)`, or `!std::isfinite(scaled)` (catching `logit * inv_t` float32 overflow to `+-Inf` or `NaN`).
  - `spec.cpp:172` retains the strict `if (!(qd > 0.0 && qd <= 1.0)) return HM_ENGINE_E_PROTOCOL;` check unchanged with zero clamping.
  - `exchange_softmax_stats` (`collectives.cpp:699-747`) rejects `NaN`, `+Inf`, negative/non-finite `local_sum`, and non-positive/non-finite global `total` before `sharded_softmax_prob` is called.
  - Zero sampling distribution distortion: `k_logits_sample_shard`, `k_logits_residual_sum`, and `k_logits_sample_residual` all already compute `row[c] * inv_t` in float32; bringing `spec.cpp` and `forward.cpp` into line eliminates the sole host/GPU discrepancy.
- **Complete `SuffixStats` / `verify_drafts` removal & DFly2 preservation:**
  - Full-tree `grep` across `spellbreak-a30b-cross/src/` returns zero occurrences of `SuffixStats`, `suffix_stats`, or `verify_drafts`.
  - DFly2 invariants confirmed intact: `kDflyRows = 6` (`runtime_internal.hpp:64`, `static_assert` at line 638) and default `uint32_t shortlist = 4096` (`runtime_internal.hpp:1214`).
  - A19 concurrent backoff (`SeqState::observe`, `SeqState::backed_off`, `SeqState::draft_cap`) confirmed intact.

### 3. ISA Audit, `ldd` / Strings / PII Hygiene & Build / CTest Verification

- **ISA audit (`audit_isa.py -v gfx1151` on `/tmp` copy of `libhalomesh_runtime.so`, pinned to CPU 2 via `taskset -c 2`):**
  - Exit code `0`: `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 912, 'images': 7, 'wmma': 2104, 'bpermute': 4371, 'bfi': 2069}`.
  - `k_logits_softmax_stats`: 14 VGPR, 25 SGPR, 64 B LDS.
  - `k_logits_verify_stats`: 14 VGPR, 30 SGPR, 64 B LDS.
  - `k_logits_sample_shard`: 30 VGPR, 39 SGPR, 96 B LDS.
  - `k_logits_residual_sum`: 12 VGPR, 27 SGPR, 32 B LDS.
  - `k_logits_sample_residual`: 30 VGPR, 46 SGPR, 96 B LDS.
- **Build flags (`CMakeCache.txt`):** `CMAKE_BUILD_TYPE=Release`, `CMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG`, `TARGET_GPU_ARCH=gfx1151`, `HALOMESH_TIER1_EAGER_FUSIONS=OFF`.
- **Dynamic dependencies (`ldd` & `readelf -d`):** Clean standard libs only (`libamdhip64.so.7`, `libibverbs.so.1`, `libcrypto.so.4`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`, `ld-linux-x86-64.so.2`); zero `RPATH`/`RUNPATH`; SONAME `libhalomesh_runtime.so`.
- **PII / secrets / cooperative-launch / hot-path slowdown scans:**
  - `0` PII/home-path/private-IP hits in `libhalomesh_runtime.so`, `libhalomesh_kernels.so`, `spellbreak_a30b_delta_vs_a30.patch`, and `spellbreak_a30b_overlay_vs_fb57e40b.patch`.
  - `0` `hipLaunchCooperativeKernel` calls in delta or overlay.
  - `0` hot-path slowdown red flags (syncs, copies, allocations, locks, logs, clamping) added in delta.
- **Cross-build & CTest logs:** Both `spellbreak-a30b-cross.log` and `build-runtime/Testing/Temporary/LastTest.log` confirm clean GCC 16.2.1 build and `10/10` CTest pass (`100% tests passed, 0 tests failed out of 10`, `SPELLBREAK_A30B_CROSS=PASS`).

### 4. Host Test Execution on CPU 2 (GCC 16 & Clang 23 + Negative Repro)

Compiled `test_spellbreak_a30b_host.cpp` (`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -ffunction-sections -fdata-sections -Wl,--gc-sections -D__HIP_PLATFORM_AMD__ -DEXPECT_A30B`) with `collectives.cpp` and `math.cpp` into `/tmp` scratch and executed under `taskset -c 2`:

- **GCC 16.2.1 (`g++ (GCC) 16.2.1 20261029 (Red Hat 16.2.1-3)`):**
  - `peak=20.0, 25.0, 40.0` at `T=0.6` -> `status=0 qd=1.000000000000 pick=43881`
  - Sweep across `T in {0.1, 0.3, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2}` x 64 peaks + `sharded_softmax_prob` NaN/Inf/overflow/zero-sum + `SuffixStats` static_asserts -> `ALL spellbreak-a30b host checks PASSED` (exit 0).
- **Clang 23.1.8 (`clang version 23.1.8 (Fedora 23.1.8-2.fc45)`):**
  - Identical output -> `ALL spellbreak-a30b host checks PASSED` (exit 0).
- **Two-edit negative verification on `spellbreak-a30` (without `-DEXPECT_A30B`, GCC 16.2.1, CPU 2):**
  - Immediately reproduced the exact live bug: `peak=20.0 T=0.6 -> status=9 qd=0.000000000000 pick=0` (`FAIL line 276: draft_sample_sharded_depth must succeed on sharp T=0.6 peak`, exit 1).

## Findings

- **Blocking:** None.
- **Should fix:** None.
- **Nits:** None.

## Verdict

**APPROVE.** `spellbreak-a30b` cleanly resolves both the `HM_ENGINE_E_PROTOCOL` (`status 9`) sharp-peak float32 scaling bug and the `SuffixStats::trim` regression with `-49` net LOC, identical C ABI and kernel binaries, clean `gfx1151` ISA audit (`912` wave32 kernels, 0 spills/scratch/FP64), zero PII/slowdown issues, and verified host test pass under both GCC 16.2.1 and Clang 23.1.8.
