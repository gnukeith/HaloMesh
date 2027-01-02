# Stage 4 Pre-Deploy Review Report (Reviewer A): `relu2_w2_v3_bench` (`LD-DEC6`)

## Verdict

**APPROVE**

`relu2_w2_v3_bench` passes every Stage 2, Stage 3, and Stage 4 pre-deploy check for `gfx1151` with zero unresolved Critical, High, or Medium findings. All binary and source SHA-256 digests match from start to end of the audit, the embedded AMDGCN ELF is byte-for-byte identical to the standalone `.out` code object, all four kernels pass `audit_isa.py gfx1151 -v` at full 16 waves/SIMD occupancy with strict IEEE-754 FP32 settings (`denorm32=3`, `round32=0`, `ieee_mode=1`) and 16-byte `global_load_b128` vector loads, peak GPU plus host allocation is bounded at 136.01 MiB (planned budget guard 140.27 MiB < 200 MiB) at `--flush-mb 64`, and the lossless v3 permutation plus per-neuron `safe_min_exp_field` escalation is formally proved and exhaustively verified for bit-exact IEEE-754 parity (zero bit diffs, exact error flags).

## Exact Safe CLI Invocation

```bash
./relu2_w2_v3_bench --reps 10 --warmup 2 --flush-mb 64
```

Optional bounded-runtime wrapper:

```bash
timeout 60 ./relu2_w2_v3_bench --reps 10 --warmup 2 --flush-mb 64
```

## What This Artifact Does

`relu2_w2_v3_bench` is a standalone `gfx1151` (RDNA 3.5, wave32) microbenchmark and parity gate for the v3 lossless MXFP4 `squared_relu` down-projection (`W2`) kernel (`LD-DEC6`). It replaces v2's byte layout with a 16-byte aligned tile permutation of identical payload size (`1,958,400` B per rank-0/1 expert), removes v2's dense-replay slowdown cliff via offline per-neuron `safe_min_exp_field` underflow escalation in `relu2_bitmask_build_v3_kernel`, and validates CPU canonical dense vs GPU dense and GPU gated bit-exact parity before timing cold-MALL AB/BA sweeps across `M=4/U=36` and `M=1/U=10` at 7 sparsity levels (`s in {0.00, 0.50, 0.70, 0.85, 0.90, 0.95, 1.00}`).

## 1. SHA-256, Provenance & ISA Audit

### Digest Verification (Start and End of Review)

| File | Expected SHA-256 | Verified Start & End SHA-256 | Status |
|---|---|---|---|
| `relu2_w2_v3_bench` | `60823cbe9fec836fa5aaf456a9f9292d090891929ba230bb543299ddbe221e4f` | `60823cbe9fec836fa5aaf456a9f9292d090891929ba230bb543299ddbe221e4f` | MATCH |
| `relu2_w2_v3_spec.hpp` | `67ac544cf4dfd2c37a7b2543f82e056c77a1e23453fbb64e049935b1e859b1b7` | `67ac544cf4dfd2c37a7b2543f82e056c77a1e23453fbb64e049935b1e859b1b7` | MATCH |
| `relu2_w2_v3_gfx1151.hip` | `32104e1155fd40885c4af357edc9bccb27bb97396a5c84c439771007e5c898c6` | `32104e1155fd40885c4af357edc9bccb27bb97396a5c84c439771007e5c898c6` | MATCH |
| `relu2_w2_v3_bench.hip` | `c85371f7ff1eef08b7c67792e3ace1bb770cd603695e5781057c2e28c86ee805` | `c85371f7ff1eef08b7c67792e3ace1bb770cd603695e5781057c2e28c86ee805` | MATCH |
| Embedded AMDGCN ELF vs `.out` | `48f577210db6acddcce7237de95fe885b736d0660349b5455d136929c50789fb` | `48f577210db6acddcce7237de95fe885b736d0660349b5455d136929c50789fb` (`cmp` rc=0, 62,560 B) | MATCH |

### Independent `audit_isa.py gfx1151 -v` & Embedded Kernel Descriptor Verification

- `audit_isa.py gfx1151 ./relu2_w2_v3_bench -v` exited `0`: `{'kernels': 4, 'images': 1, 'wmma': 0, 'bpermute': 262, 'bfi': 0}`.
- All 4 kernels target `amdgcn-amd-amdhsa--gfx1151` (Code Object v6), wave32 (`wavefront_size: 32`, `wave32_en=1`), 0 VGPR spills, 0 SGPR spills, 0 scratch (`private_segment_fixed_size: 0`, `uses_dynamic_stack: false`), 0 FP64 instructions, 0 `v_rcp`/`v_rsq`/`v_mad_f32`/`v_fma_legacy` approximate instructions, and 0 `s_setreg` FP-mode overrides.
- Kernel descriptors (`.kd` bytes decoded directly from `.rodata` of the extracted embedded ELF and cross-checked against `.s`):

| Kernel | VGPR (`gran_vgpr` / alloc24) | SGPR | LDS (B) | Block Threads | `gfx1151` Occupancy | `rsrc1` FP Mode |
|---|---|---|---|---|---|---|
| `relu2_w2_v3_dense_kernel` | 90 (`11` / 96) | 53 | 8192 | 128 (4 waves) | **16 waves/SIMD** | `round32=0`, `denorm32=3`, `ieee=1`, `dx10_clamp=1`, `wgp=1` |
| `relu2_w2_v3_gated_kernel` | 93 (`11` / 96) | 52 | 8192 | 128 (4 waves) | **16 waves/SIMD** | `round32=0`, `denorm32=3`, `ieee=1`, `dx10_clamp=1`, `wgp=1` |
| `relu2_bitmask_build_v3_kernel` | 23 (`2` / 24) | 40 | 1028 | 256 (8 waves) | **16 waves/SIMD** | `round32=0`, `denorm32=3`, `ieee=1`, `dx10_clamp=1`, `wgp=1` |
| `relu2_flush_kernel` | 6 (`0` / 24) | 9 | 0 | 256 (8 waves) | **16 waves/SIMD** | `round32=0`, `denorm32=3`, `ieee=1`, `dx10_clamp=1`, `wgp=1` |

- Occupancy check on `gfx1151` (WGP mode, 1536 VGPRs/SIMD, 24-VGPR allocation granule in wave32, 128 KiB LDS/WGP across 4 SIMDs, max 32 WGs/WGP):
  - VGPR limit for dense (90) and gated (93): `floor(1536 / 96) = 16` waves/SIMD.
  - LDS limit for dense and gated (8192 B/WG, 4 waves/WG): `floor(131072 / 8192) = 16` WGs/WGP = `64` waves/WGP = `16` waves/SIMD.
  - SGPR limit: 53/52 SGPRs per wave (well under GFX11's 106 allocatable per wave; SGPRs do not throttle occupancy).
- 16-byte vector load/store verification from embedded ELF disassembly (`global_load_b128`: 9 total):
  - `relu2_w2_v3_dense_kernel`: 4 `global_load_b128` (`nw` cached for `C > 1`, `nw` streaming `slc dlc` for `C == 1`, `s0` cached at offset 0, `s1` cached at offset +16) plus 8 `global_store_b128` output stores.
  - `relu2_w2_v3_gated_kernel`: 4 `global_load_b128` (same 4 load forms: cached `nw` for `C > 1`, `slc dlc` `nw` for `C == 1`, cached `s0`/`s1` scales) plus 8 `global_store_b128` output stores.
  - `relu2_bitmask_build_v3_kernel`: 1 `global_load_b128` (`float4` activation load).

## 2. Safety, Memory Budget & Side-Effect Audit

### Binary Hygiene (`ldd`, `nm -uC`, `strings`, `readelf`)

- `ldd`: links only standard system and ROCm runtime libraries (`libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`, `libhsa-runtime64.so.1`, `libdrm_amdgpu.so.1`, `libelf.so.1`, `libdrm.so.2`, `libnuma.so.1`, `libz.so.1`, `libzstd.so.1`).
- `nm -uC`: strictly standard libc/libstdc++/libm/HIP runtime APIs (`hipMalloc`, `hipFree`, `hipMemcpy`, `hipMemset`, `hipEvent*`, `hipDeviceSynchronize`, `hipLaunchKernel`, `hipGetDevice*`, `hipSetDevice`, `hipGetLastError`, `printf`, `fprintf`, `fwrite`, `puts`, `fflush`, `fmaf`, `strtol`, `strcmp`, `memcpy`/`memmove`/`memset`). Zero sockets, zero file-open/write APIs, zero `system`/`popen`/`exec*`, zero `hipDeviceReset`, zero `hipLaunchCooperativeKernel`.
- `strings -a` and `readelf -p` across binary, `.rodata`, `.comment`, `.debug_str`, `.debug_line_str`, and `.out`: zero user home directories, zero PII, zero cluster hostnames, zero private IPs, zero secrets. (The small `.debug_info` / `.debug_str` sections come solely from system glibc CRT `atexit.c`.)

### Exact Memory Budget (at `--flush-mb 64`)

| Allocation Component | Exact Bytes | MiB |
|---|---|---|
| GPU `nibbles` (`36 * 768 * 2400`) | 66,355,200 | 63.2812 |
| GPU `scales` (`36 * 1536 * 75`) | 4,147,200 | 3.9551 |
| GPU `force` (`36 * 75 * 4`) | 10,800 | 0.0103 |
| GPU `safe` (`36 * 75 * 32`) | 86,400 | 0.0824 |
| GPU `mid` (`40 * 2400 * 4`) | 384,000 | 0.3662 |
| GPU `route` (`sizeof(CompactRouteTable)`) | 320 | 0.0003 |
| GPU `masks` (`40 * 75 * 4`) | 12,000 | 0.0114 |
| GPU `counts` (`40 * 32 * 2`) | 2,560 | 0.0024 |
| GPU `glists` (`40 * 32 * 75`) | 96,000 | 0.0916 |
| GPU `out_dense` + `out_gated` (`2 * 40 * 1536 * 4`) | 491,520 | 0.4688 |
| GPU `err` (`4`) | 4 | 0.0000 |
| **GPU fixed subtotal** | **71,586,004** | **68.2697** |
| GPU `flush` (`64 MiB`) | 67,108,864 | 64.0000 |
| **Total explicit GPU `hipMalloc` (`--flush-mb 64`)** | **138,694,868** | **132.2697** |
| Peak host heap (`upload_weights`, single expert staging) | 3,919,500 | 3.7379 |
| **Actual peak GPU + host heap (`--flush-mb 64`)** | **142,614,368** | **136.0077** |
| Runtime planned guard (`fixed_gpu + 64 MiB + 8 MiB reserve`) | 147,083,476 | 140.2697 |

- Peak host heap in other phases is even smaller: `run_verification` peaks at 97,160 B (0.09 MiB), and the sweep loop peaks at 890,160 B (0.85 MiB) at `reps=10` (or 922,848 B / 0.88 MiB at max `reps=4096`), well under the 8.00 MiB `kHostReserveBytes` budget.
- CLI `--flush-mb` enforcement: parsed with strict `strtol` base-10 full-string consumption, bounded to `0..256`, and further gated by `fixed_bytes + flush_bytes + kHostReserveBytes < 200 MiB`, rejecting `--flush-mb >= 124` before any GPU allocation. `--reps` and `--warmup` are bounded to `0..4096` (`reps == 0` clamped to `1`).

### Kernel Control Flow, Barriers, Reductions, Bounds & Cleanup

- **Launch & OOB guards:** All three compute kernels validate `blockDim`, `gridDim`, pointer alignments (`16B` for `nibbles`/`scales` and builder `mid`, `8B` for `route`, `4B` for `mid`/`out`/`masks`/`force`/`err_flag`, `2B` for `counts`), dimensions (`M <= 4`, `N % 64 == 0`, `K % 32 == 0`, `K <= 8192`, `top_k <= 10`, `U <= 40`), `wave32_ok_dev()`, and `route_entry_error()` before dereferencing expert or route buffers.
- **Uniform `__syncthreads()`:**
  - In `v3_kernel_impl`: all early exits before the `pass` loop are block-uniform; `tile_valid` guards partial-tile loads/LDS/stores cleanly (including `N % 128 == 64`) while every thread executes the post-LDS-write `__syncthreads()` and the inter-pass `if (pass + 1u < C) __syncthreads()` uniformly (eliminating LDS WAR races on `C > 1`).
  - In `relu2_bitmask_build_v3_kernel`: all early exits are block-uniform; all 256 threads hit all three `__syncthreads()` calls uniformly (`s_unsafe` init, post-loop escalation read, post-escalation mask broadcast). `G <= 256 = kBuildThreads`, so single-step `tid < G` indexing and `uint8_t(g)` list entries are strictly in bounds even at `K = 8192`.
- **LDS & `shfl_xor` tree reduction:** `s_partial[2][32][32]` (8192 B) indexes `lane = 0..31` linearly across 32 banks (zero bank conflicts). `chunk 1` writes `acc[j = 16 + p]`; `chunk 0` adds `acc[p] + acc[p + 16]` (exact tree step 16), then reduces via `v3_shfl_xor_f32` offsets `8, 4, 2, 1` with wave-uniform active lanes inside each 16-lane row half (`lane ^ {8,4,2,1}` never crosses bit 4). Exact operand order matches `tree_reduce32_host` (`16, 8, 4, 2, 1`).
- **Cleanup:** `DeviceBuffers::~DeviceBuffers()` calls `hipFree` on all 13 pointers (null-safe) and `EventPair::~EventPair()` destroys both HIP events via RAII on all normal and error exit paths.

## 3. Math, Signed-Zero/NaN/Special-Scale & Benchmark Honesty

### Lossless Layout & Exact Weight Decode

- v3 layout is a pure byte permutation of native MXFP4 with identical payload size (`(N/2)*K` nibble bytes + `N*(K/32)` scale bytes = `1,958,400` B for rank 0/1, `1,932,288` B for rank 2). Zero re-quantization or weight modification.
- Independent exhaustive CPU verification compiled with `-O2 -std=c++20 -ffp-contract=off -fno-fast-math`:
  - All 4096 `(sc, nib)` pairs: `v3_weight_bits` vs `weight_from_panel`: **0 bit diffs, 0 error-flag diffs**.
  - All 4032 fast-path `(sc in 1..252, nib in 0..15)` pairs: `v3_weight_fast_bits` vs `weight_from_panel`: **0 bit diffs**.
  - `v3_scale_word_bad(sw)` across all 4 byte lanes and all 65,536 adjacent-byte carry pairs: **0 errors**.

### Proof & Verification of Per-Neuron `safe_min_exp_field` Escalation

- Every non-zero finite MXFP4 weight has at most 2 significant bits (`{1.0, 1.5} * 2^ew`), and every normal FP32 input `x` with biased exponent `E` (`1 <= E <= 254`, `ex = E - 127`) has at most 24 significant bits.
- `safe_min_exp_field` sets `min_field = clamp(27 - ew, 1, 255)`. Whenever `x` is normal and `E >= min_field`, we have `ew + ex >= -100` (so `|w * x| >= 2^-100`), and the lowest nonzero bit of the exact product `w * x` is at least `2^(ew - 1 + ex - 23) = 2^(ew + ex - 24) >= 2^-124 > 2^-149`.
- Because `acc` starts at `+0.0f` and every FP32 value is an exact integer multiple of `2^-149`, whenever `unsafe == false` every finite `w * x + acc` is an exact integer multiple of `2^-149`. Under IEEE-754 RN (`round32 = 0`), exact cancellation yields `+0.0f` and any nonzero value has magnitude `>= 2^-149` (cannot underflow to `-0.0f`). Thus `acc` can never become `-0.0f`, so skipping `x = ±0.0f` on finite weights leaves `acc` bit-identical to dense FMA (`±0.0f + acc == acc` for all `acc != -0.0f`).
- Whenever any active token in a route entry has `E == 0` (subnormal), `E == 255` (`±Inf` or any `NaN`), or `E < safe_min_exp_field`, `unsafe_mask` escalates neuron `j` across all `g = 0..G-1`. Whenever any row has a non-finite weight (`sc == 255`, `sc == 254` with `|e2m1| >= 2.0`, `sc == 253` with `|e2m1| == 6.0`), `force_masks[g]` forces bit `j` active so `0 * Inf`/`0 * NaN` and `kErrScaleNaN`/`kErrNonFiniteCompute` flags are preserved identically.
- Independent CPU verification results:
  - Exhaustive `safe_min_exp_field` property check across all finite nonzero `(sc, nib)`: **0 errors**.
  - Exact simulation of `run_verification()` (`N=256, K=96, M=4, top_k=2, U=2`, scales `{0, 253, 254, 255, 1, 2, 120, 127, 252}`, inputs including `-0.0`, subnormals `0x00000001`/`0x00000002`, `+Inf`, canonical `+qNaN`): **0 bit diffs** (`canonical == packed == gated`), matching `err = 0xE` (`kErrScaleNaN | kErrNonFiniteInput | kErrNonFiniteCompute`), 686 canonical `+qNaN` (`0x7FC00000`), 0 negative NaNs (avoiding x86 vs AMDGPU indeterminate NaN sign differences), 651 `+Inf`, 0 `-Inf`.
  - Adversarial `-0.0f` final-output test (forcing underflow to `-0.0f` on all 32 lanes followed by `±0.0f` in `g=1`): **32/32 exact `-0.0f` outputs and 32/32 exact `+0.0f` outputs matched with 0 bit diffs**.
  - 200 randomized `C = 4` multi-token adversarial trials mixing all special scales and special FP32 inputs (`±0.0`, `±subnormal`, `±min_normal`, `±1.0`, `FLT_MAX`, `±Inf`, `qNaN`): **0 bit diffs, 0 error-flag diffs**.
- Disassembly verification of compiler FP lowerings under `denorm32 = 3`:
  - `is_zero_bits` lowers to `v_cmpx_neq_f32_e32 0, v` (unordered not-equal: false strictly for `+0.0`/`-0.0`, true for all subnormals, normals, `±Inf`, and `qNaN`/`sNaN`).
  - `is_nonfinite_bits` lowers to `v_cmp_nlg_f32_e64 0x7f800000, |v|` (equal or unordered: true strictly for `±Inf` and `NaN`).
  - `!is_finite_f32` lowers to `v_cmp_class_f32_e64 v, 0x207` (bits `{sNaN, qNaN, -Inf, +Inf}`).

### Benchmark Honesty & Wall-Time Estimate

- **Built-in parity gates:** `run_verification()` executes before the sweep and aborts (`return 1`) on any mismatch across `cpu_dense_diffs`, `cpu_gated_diffs`, `dense_gated_diffs`, `build_diffs`, `build_err`, or error-flag equality (`err_cpu == err_dense == err_gated`). Every sweep point (14 points total) additionally validates dense-vs-gated bit-exact parity and zero error flags before timing.
- **Cold-MALL flush, sync, and AB/BA alternation:** Every timed launch (dense, gated, and `bitmask_build`) is preceded on the serialized default stream by a 64 MiB `relu2_flush_kernel` pass (128 MiB R+W traffic, 2x the 32 MiB MALL), bracketed by `hipEventRecord(start)` and `hipEventRecord(stop)`, and followed by `hipEventSynchronize(stop)`. Dense and gated arms alternate strictly AB/BA (`dense_first = ((r & 1u) == 0u)`, 5 AB + 5 BA pairs at `reps=10`).
- **Transparent metrics:** Reports median and mean latencies alongside both logical and multi-pass traffic GB/s (`dense_gbps`, `dense_traffic_gbps`, `gated_gbps`, `gated_traffic_gbps`).
- **Realistic wall time (`--reps 10 --warmup 2 --flush-mb 64`):**
  - `run_verification`: `< 0.01 s`.
  - `upload_weights` (36 experts packed on CPU + 70.5 MB H2D): `~0.3 - 0.8 s`.
  - 14 sweep points x (30 flushes x ~0.65 ms + 20 dense/gated launches + 10 builds + warmup/parity): `~0.8 - 1.5 s`.
  - Total estimated wall time: **~1.5 - 3 s** (well under the `< 60 s` budget).

## 4. Red-Flag Scan Dispositions

- `ml_redflag_scan.py` on all 3 source files: **0 hits**.
- `perf_redflag_scan.py` on all 3 source files: 135 hits (46 HIGH, 89 CHECK), all cleanly dispositioned:
  - `DEBUG_BUILD` (3 HIGH): **False positive** (matched `-ffp-contract=off` / `FP_CONTRACT OFF` and `-DNDEBUG` comments; binary is compiled `-O3 -DNDEBUG`).
  - `WAVE64` (3 CHECK): **False positive** (matched `-mno-wavefrontsize64` and `#error` wave32 guard).
  - `BLOCKING_COPY` (36 HIGH), `HOST_SYNC` (7 HIGH), `ALLOC_IN_PATH` (26 CHECK), `FP64_IN_KERNEL` (32 CHECK), `LOGGING_IN_PATH` (21 CHECK) in `relu2_w2_v3_bench.hip`: **Justified / False positive** (host-side benchmark harness setup, parity readback, stats formatting, and per-arm event sync outside timed kernel spans; zero device FP64 verified by `audit_isa.py`).
  - `ATOMIC_OR_VOLATILE` (2 CHECK in `relu2_w2_v3_gfx1151.hip`): **Justified** (cold error-flag `atomicOr` when `local_err != 0`; LDS `atomicOr(&s_unsafe, ...)` only when `unsafe_word != 0`).
  - `BARRIER_ADDED` (5 CHECK in `relu2_w2_v3_gfx1151.hip`): **Justified** (2 block-uniform barriers for LDS partial reduction and inter-pass WAR safety; 3 block-uniform barriers in bitmask builder for `s_unsafe`/`s_masks` phases).

## 5. Non-Blocking Nits (No Action Required Before Deploy)

1. `relu2_w2_v3_spec.hpp:48`: comment mentions "below the 72-register occupancy target", while compiled VGPR counts are 90 (dense) and 93 (gated). Both round to 96 VGPRs under GFX11's 24-VGPR granule and still achieve full 16 waves/SIMD (`1536 / 96 = 16`).
2. `relu2_w2_v3_bench.hip:253`: `db.flush` is allocated without an initial `hipMemset`; safe because it is unsigned-integer cache-thrash scratch never read back, and the kernel bounds all accesses to `i < n`.
3. `relu2_w2_v3_bench.hip:854`: `gated_traffic_bytes` multiplies nibble bytes by `C` for multi-pass entries (`C = 2` on 4 of 36 experts in `M=4`), while scale bytes are counted once (`act_groups * kN`, reflecting L1/L2 cache reuse across passes). Both `gated_bytes` and `gated_traffic_bytes` are reported transparently.
