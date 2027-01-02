# Stage 2/3 Pre-Deploy Review (Reviewer A): `dsa_m4_bench`

- **Reviewer Role:** Reviewer A (Correctness, Memory Safety, Lossless Parity & ISA)
- **Artifact:** `dsa_m4_bench` (Mistral 5 Flash fused M=4 wave32 sparse MQA `DSA` + `CP3` merge, from `LA-DEC4`)
- **Artifact Path:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/dsa_m4/dsa_m4_bench`
- **Target Envelope:** Idle single-node gfx1151 desktop (~4.7 GiB `MemAvailable`, 3.0 GiB hard floor, live worker untouched)
- **Verdict:** **APPROVE**

## Summary

`dsa_m4_bench` is a standalone, read-only-filesystem, zero-network gfx1151 HIP microbenchmark that verifies bit-exact GPU vs CPU parity (`M1` baseline, `M4` fused, and 3-rank `CP3` partition + merge) across `F16` and `FP8<256>` (`FP8-row`) for `U in {2048, 2970, 5120, 8192}`, then runs 4 warmup + 12 measured AB/BA interleaved iterations with a 64 MiB GPU cache flush before each launch.

All required checks pass with zero Critical, High, or blocking findings. Peak explicit Host + GPU memory allocation is **82.43 MiB** (**82.67 MiB** with 64 KiB GPU page alignment), well under the 1.0 GiB flag limit.

---

## 1. Binary Identity, Provenance & ISA Audit

### SHA-256 Verification
- **Expected (`dsa_m4_bench`):** `021678d467abcfb0c1e140ecd8f60acd71d87b7831ed466bace76fec65d8ba35`
- **Observed (`dsa_m4_bench`):** `021678d467abcfb0c1e140ecd8f60acd71d87b7831ed466bace76fec65d8ba35` (**EXACT MATCH**)
- **Source & Log Digests (for freshness pin):**
  - `dsa_m4_spec.hpp`: `9de567929147bb78ecd6cbc5f9222aedad1c5a4a70e7f911fb4a44c74f18d8cc`
  - `dsa_m4_gfx1151.hip`: `43779482f6b0d60133308cb9fccb45dbe3115324867afcb3ea1b52f8e6ddfb97`
  - `dsa_m4_bench.hip`: `0800adf0a90b77895a603e19722d7b792ece43228e82e8b0b0bcad2129873bcc`
  - `audit.log`: `ea6827b43dc2ba84ba90736dc482f2aa33934e696eda5e98300d5b5c409cdae8`

### Independent `audit_isa.py` Run (Pinned to CPU 9)
Command:
```bash
nice -n 19 ionice -c 3 taskset -c 9 env PATH="/usr/lib64/rocm/llvm/bin:$PATH" \
  python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py -v gfx1151 \
  /workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/dsa_m4/dsa_m4_bench
```
Result: **exit 0**, byte-for-byte match with `audit.log`:

| Kernel | VGPR (used / alloc) | SGPR | LDS (B / KiB) | Wave | Spills | Scratch | Max WG | WMMA | BPERMUTE | BFI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsa::dsa_cp3_merge_kernel` | 41 / 48 | 28 | 0 (0.00 KiB) | 32 | 0 | 0 | 1024 | 0 | 0 | 1 |
| `(anon)::flush_cache` | 4 / 8 | 6 | 0 (0.00 KiB) | 32 | 0 | 0 | 1024 | 0 | 0 | 0 |
| `dsa::dsa_m1_kernel<F16>` | 45 / 104 | 38 | 39,240 (38.32 KiB) | 32 | 0 | 0 | 512 | 0 | 0 | 1 |
| `dsa::dsa_m4_fused_kernel<F16>` | 61 / 64 | 40 | 29,748 (29.05 KiB) | 32 | 0 | 0 | 1024 | 0 | 0 | 1 |
| `dsa::dsa_m1_kernel<FP8<256>>` | 45 / 104 | 38 | 39,368 (38.45 KiB) | 32 | 0 | 0 | 512 | 0 | 0 | 1 |
| `dsa::dsa_m4_fused_kernel<FP8<256>>` | 61 / 64 | 40 | 29,812 (29.11 KiB) | 32 | 0 | 0 | 1024 | 0 | 0 | 1 |

Additional direct ELF & disassembly checks on `dsa_m4_bench`:
- **AMDHSA target & code object:** Single image `amdgcn-amd-amdhsa--gfx1151`, COv6, `workgroup_processor_mode = 1` on all 6 kernels, compiled with `clang version 22.0.0.rocm` + `LLD 22.0.0`.
- **Zero FP64:** Full opcode histogram over all 8,706 lines of gfx1151 disassembly confirms 0 FP64 instructions.
- **Zero scratch / spills / flat:** `vgpr_spill_count = 0`, `sgpr_spill_count = 0`, `private_segment_fixed_size = 0`, `uses_dynamic_stack = false`, `uses_flat_scratch = 0`, 0 `scratch_*` opcodes, 0 `flat_*` opcodes.
- **Zero `hipLaunchCooperativeKernel`:** Verified via `nm -u`, `readelf -Ws`, `strings`, and source inspection; only `hipLaunchKernel` is imported.
- **VGPR register file headroom (WGP mode, 4x SIMD32, 1536 VGPRs/SIMD32):**
  - `dsa_m4_fused_kernel`: 1024 threads = 32 waves = 8 waves/SIMD32 x 64 allocated VGPRs (`gran_vgpr=7`) = 512 VGPRs/SIMD32 (33.3% of file).
  - `dsa_m1_kernel`: 512 threads = 16 waves = 4 waves/SIMD32 x 104 allocated VGPRs (`gran_vgpr=12`, actual max `v44`) = 416 VGPRs/SIMD32 (27.1% of file).
- **Dynamic imports & side-effect isolation:** Links `libamdhip64.so.7` (`hip_4.2`, `hip_6.0`), `libstdc++.so.6` (`GLIBCXX_3.4.19`), `libm.so.6` (`GLIBC_2.27`), `libgcc_s.so.1`, `libc.so.6` (`GLIBC_2.34`). Imports zero file I/O, network, IPC, `exec`, or `hipDeviceReset` symbols; pure stdout/stderr + HIP compute.
- **Optimization check:** Device ELF contains zero debug sections and full optimized codegen (`ds_load_2addr_b32`, `ds_load_b128`, `global_load_b128`, `v_dual_mov_b32`, `s_clause`). Host `.debug_info` (297 bytes) is solely the distro glibc `atexit.c` static stub; benchmark host code is compiled optimized.

---

## 2. Peak Host + GPU Memory Allocation (Unified Memory)

`main()` holds one persistent GPU buffer (`flush`, 64 MiB) and runs `benchmark<F16>` and `benchmark<FP8<256>>` sequentially over `U in {2048, 2970, 5120, 8192}`, releasing all per-call `std::vector` and RAII `Buffer` allocations (`~Buffer` calls `hipFree`) on return.

Peak simultaneous allocation occurs during `benchmark<F16>` at `U = 8192` inside `ranks.verify("ranks", local)` (`H=32, D=256, M=4, K=2048, N=128, rows=8196, sizeof(F16)=1024 B, sizeof(Entry)=8 B, sizeof(State)=1032 B`):

### Host Allocations (Peak Simultaneous, `F16`, `U = 8192`)
| Allocation | Calculation | Bytes | MiB |
|---|---|---:|---:|
| `kv` (`std::vector<F16>`) | `8196 * 1024` | 8,392,704 | 8.0039 |
| `q`, `expected`, `cp` (`3 * N * D` float) | `3 * 128 * 256 * 4` | 393,216 | 0.3750 |
| `ref`, `local`, `merged` (`5 * N` `State`) | `5 * 128 * 1032` | 660,480 | 0.6299 |
| `Buffer::verify` temp (`3 * N` `State` for `ranks`) | `3 * 128 * 1032` | 396,288 | 0.3779 |
| `lists` (`4 * 2048 * 4`), `plan` (`8192 * 8`), `singles` (`8192 * 8`) | `32768 + 65536 + 65536` | 163,840 | 0.1563 |
| **Host Peak Subtotal** | | **10,006,528** | **9.5430** |

*(Transient `make_union` `items` vector is 65,536 B and freed before `kv` and GPU buffers are allocated; `Samples` holds 768 B after `verify` returns.)*

### GPU Allocations (`hipMalloc`, Peak Simultaneous, `F16`, `U = 8192`)
| Buffer | Calculation | Exact Bytes | Exact MiB | 64 KiB Aligned MiB |
|---|---|---:|---:|---:|
| `flush` (`main`) | `16,777,216 * 4` | 67,108,864 | 64.0000 | 64.0000 |
| `cache` (`F16`) | `8196 * 1024` | 8,392,704 | 8.0039 | 8.0625 |
| `query` + `result` | `2 * 128 * 256 * 4` | 262,144 | 0.2500 | 0.2500 |
| `one` + `four` | `2 * 8192 * 8` | 131,072 | 0.1250 | 0.1250 |
| `states` + `ranks` | `4 * 128 * 1032` | 528,384 | 0.5039 | 0.6250 |
| `error` | `1 * 4` | 4 | 0.0000 | 0.0625 |
| **GPU Peak Subtotal** | | **76,423,172** | **72.8828** | **73.1250** |

### Combined Peak (Unified Memory)
- **Exact Explicit Host + GPU Peak (`F16`, `U=8192`):** **86,429,700 B = 82.43 MiB**
- **64 KiB GPU-Page-Aligned Host + GPU Peak:** **86,683,648 B = 82.67 MiB**
- **Worst-Case 2 MiB GPU-Granularity Peak (all 9 allocations rounded up to 2 MiB):** **97.54 MiB**
- **FP8-row Peak (`U=8192`):** **74.55 MiB** exact (**74.79 MiB** 64 KiB aligned). Even if the ROCm pool retains `F16` and `FP8-row` blocks simultaneously, explicit footprint remains **< 90 MiB**.
- **Threshold Check (>1.0 GiB flag):** **PASS** (82.43 MiB is 8.05% of the 1.0 GiB flag threshold). Including ~150 to 300 MiB typical ROCm/HSA process overhead, total unified-memory delta stays ~230 to 390 MiB (~0.23 to 0.38 GiB), leaving ~4.3 GiB `MemAvailable` against the 3.0 GiB hard floor.

---

## 3. Detailed Kernel, Parity, Error-Handling & Runtime Audit

### Launch Grid/Block Bounds & Runtime Traps
| Kernel | Launch Config | `shape()` / Bound Guard | Disassembly Verified |
|---|---|---|---|
| `dsa_m1_kernel<Row>` | `<<<1, 512>>>` (`threads<1>`) | `shape(1, 512)` + `__launch_bounds__(512)` | `hidden_block_count_x == 1`, `group_size_x == 512`, y/z == 1 |
| `dsa_m4_fused_kernel<Row>` | `<<<1, 1024>>>` (`threads<4>`) | `shape(1, 1024)` + `__launch_bounds__(1024)` | `hidden_block_count_x == 1`, `group_size_x == 1024`, y/z == 1 |
| `dsa_cp3_merge_kernel` | `<<<128, 32>>>` (`N=128`) | `shape(128, 32)` | `hidden_block_count_x == 128`, `group_size_x == 32`, y/z == 1 |
| `flush_cache` | `<<<65536, 256>>>` | Exact cover: `65536 * 256 = 16,777,216 = flush_words` | Max `i = 16,777,215 < INT_MAX`, zero OOB |

- `main()` validates `arch.substr(0, arch.find(':')) == "gfx1151" && props.warpSize == 32 && props.maxThreadsPerBlock >= 1024` before any `hipMalloc` or kernel launch (`dsa_m4_bench.hip:189-191`).

### LDS Size (`<= 64 KiB`) & Synchronization
- Exact LDS sizes verified against both source declarations and AMDHSA metadata:
  - `dsa_m1_kernel<F16>`: 39,240 B (38.32 KiB)
  - `dsa_m1_kernel<FP8<256>>`: 39,368 B (38.45 KiB)
  - `dsa_m4_fused_kernel<F16>`: 29,748 B (29.05 KiB)
  - `dsa_m4_fused_kernel<FP8<256>>`: 29,812 B (29.11 KiB)
  - `dsa_cp3_merge_kernel`, `flush_cache`: 0 B
- All 6 kernels are well under the 64 KiB (`65,536 B`) limit.
- Every `attention` instantiation has exactly 6 `s_barrier` instructions matching the 6 `__syncthreads()` calls, with uniform early exits (`rows < T || ...` before the first barrier, `if (failed)` after the plan-validation barrier). No divergent barrier deadlock is possible.

### OOB Guards & Input Validation
- `attention` (`dsa_m4_gfx1151.hip:44-74`): rejects `rows < T`, `p0 < 0`, `p0 > rows - T`, `n < 0`, `n > T*K`; validates every `plan[k]` for `0 <= pos < rows`, `0 < mask < (1u << T)`, strictly increasing `plan[k].pos > plan[k-1].pos`, and causal bound `pos <= p0 + (__ffs(m) - 1)`. Disassembly confirms `__ffs(m) - 1` compiles to `v_ctz_i32_b32` (`dsa_m4_fused_kernel`) and constant `0` (`dsa_m1_kernel`).
- Tile loads (`dsa_m4_gfx1151.hip:81-93`): only read `kv[plan[base+r].pos]` when `mask[r] != 0` and `failed == 0`, guaranteeing `base + r < n` and `0 <= pos < rows`.
- `FP8<256>::get`: checks `s > 0 && bits(s) < 0x7f800000u` (rejects zero, negative, NaN, and Inf scales with qNaN, caught by epilogue `nonfinite` check).
- Epilogue (`dsa_m4_gfx1151.hip:127-143`): checks `counts[i/H] > K`, `!s.sum && output`, `!isfinite(s.max)`, `!isfinite(s.sum)`, and `!isfinite(acc[d])`.
- `overlap_lists` + `make_union` verified in Python for all four `U` values: `U=2048` (`shared=2048`), `U=2970` (`shared=1740`), `U=5120` (`shared=1024`), `U=8192` (`shared=0`) all yield duplicate-free per-query lists of length `K=2048`, dense canonical union `[0, U)` of exact size `U`, causal validity, and disjoint CP3 partition slices summing to `U`.

### Exact `device_exp` & `CP3` Merge Lossless Parity Gates
- **Device `device_exp` vs glibc `__expf_fma`:**
  - Verified device `.rodata` at `0x2d80` contains the exact 32-entry 53-bit significand table for `2^(j/32)`, matching local `/lib64/libm.so.6` `__exp2f_data` (`0x54c00..0x54cff`), and constants `0x171547652b82fe`, `0x1c6af84b912394`, `0x1ebfce50fac4f3`, `0x162e42ff0c52d6` match `__exp2f_data+0x120..0x138` (upstream glibc 2.27+ Szabolcs Nagy `__expf_fma`).
  - Independent Python re-implementation of `device_exp` tested against `/lib64/libm.so.6` `expf` on **234,733** nonpositive binary32 inputs (boundaries `-0.0`, `-2^-25`, `-104.0`, subnormal transition `[-88.72, -87.33]`, `-inf`, neighborhoods of all 4,800 multiples of `ln(2)/32`, all exponent binade edges, and 200,000 random values): **0 bit mismatches**.
  - Verified `r` stays strictly below `2^53` across 6.4M `(m, frac)` pairs (`max r = 0x1fffffa231398f`), and all shift widths (`frac - 64 in [0, 31]`, `cut in [-52, 42]`, `drop in [29, 54]`) stay strictly within valid 64-bit bounds.
- **Exact FP32 arithmetic in compiled ISA:**
  - `mac` emits `v_fma_f32` (156 total), `add` emits `v_add_f32` (10 total), `v_exp_*` count is 0.
  - `1.f / s.sum` in all 5 attention/merge kernels compiles to the full IEEE-754 correctly rounded single-precision division sequence (`v_div_scale_f32`, `v_rcp_f32_e32`, Newton-Raphson `v_fma_f32`/`v_fmac_f32`, `v_div_fmas_f32`, `v_div_fixup_f32`), matching x86 `divss`.
- **Parity gates (`dsa_m4_bench.hip:111-140`):**
  - Pre-fills `states`, `result`, and `ranks` with `0xff` poison before every gate so stale bytes cannot pass.
  - Verifies **both** FNV-64 hash equality and exact `std::memcmp == 0` on both raw unnormalized `State` and normalized float outputs for:
    1. `M1` GPU (`4x dsa_m1_kernel`) vs CPU `dsa_m1_ref`
    2. `M4` GPU (`dsa_m4_fused_kernel`) vs CPU `dsa_m1_ref`
    3. 3-rank `CP3` GPU slices (`3x dsa_m4_fused_kernel` with `output=nullptr`) vs CPU `dsa_m4_fused_emu`
    4. `CP3` GPU merge (`dsa_cp3_merge_kernel`) vs CPU `cp3_merge_serial` + `normalize`
  - `dsa_cp3_merge_kernel` skips empty partitions (`!sum && max == -inf`), rejects corrupted/nonpositive/nonfinite partitions (`!(sum > 0) || !isfinite(...)`), preserves exact first-rank copy (`first ? v : combine(...)`), and catches empty union or nonfinite outputs.

### `hipError` Handling
- Every HIP API call (`hipGetDevice`, `hipGetDeviceProperties`, `hipMalloc`, `hipFree`, `hipMemcpy`, `hipMemset`, `hipDeviceSynchronize`, `hipEventCreate/Record/Synchronize/ElapsedTime/Destroy`) is wrapped in `HIP(...)` which prints the call + `hipGetErrorString(status)` and exits non-zero immediately.
- Every kernel launch (`dsa_m1_kernel`, `dsa_m4_fused_kernel`, `dsa_cp3_merge_kernel`, `flush_cache`) is immediately followed by `HIP(hipGetLastError())`, and every gate + timed run invokes `check_error()` (synchronous D2H readback of `error.ptr`, catching both sticky async faults and device error flags).

### Cache Flush (`>= 64 MiB`)
- `flush_words = (64 << 20) / sizeof(unsigned) = 16,777,216` (**64.000 MiB**).
- `flush_cache<<<65536, 256>>>` performs a read-modify-write on every 32-bit word (`128 MiB` total DRAM traffic) and synchronizes via `HIP(hipDeviceSynchronize())` before every warmup and measured launch (`dsa_m4_bench.hip:149-151`).

### Bounded Runtime (`< 60s`)
- **CPU reference work (8 `(format, U)` runs):** `2.152e9` calls to `fmaf@plt` (disassembled in `/lib64/libm.so.6` as 2-instruction `__fmaf_fma3`: `vfmadd213ss; ret`) + `4.194e6` calls to `expf@plt` -> ~3 to 9 seconds on Zen 5 (consistent with `test_gcc`/`test_clang`/`test_san` completing 12 format/U cases within ~1 minute in directory timestamps).
- **GPU work (8 runs x [parity + 16 AB/BA pairs x (baseline + fused + merge + 3x 64 MiB cache flushes)]):**
  - 384 cache flushes x 128 MiB @ ~200 GB/s = ~0.25 s total.
  - Single-CTA M1x4 + M4 + CP3 merge across 16 iterations x 8 cases = ~1.5 to 5 s (conservatively < 15 s).
- **Total estimated wall time:** **~5 to 15 seconds** (well within the `< 60s` bound).

---

## 4. Red-Flag Scan Dispositions

- **`perf_redflag_scan.py --files dsa_m4_spec.hpp dsa_m4_gfx1151.hip dsa_m4_bench.hip`:** 50 hits (10 HIGH, 40 CHECK), **0 blocking**:
  - 10 HIGH (`BLOCKING_COPY`, `HOST_SYNC` in `dsa_m4_bench.hip`): **Justified** (benchmark harness setup, parity readback, cache-flush sync, and `hipEventSynchronize` timing boundaries outside kernel hot paths).
  - 3 CHECK (`FP64_IN_KERNEL` in `dsa_m4_bench.hip:55,56,161`): **False positive** (host-side `std::vector<double>` / `std::chrono::duration<double>` timing stats; 0 FP64 in device ISA).
  - 14 CHECK (`LOGGING_IN_PATH`, `ALLOC_IN_PATH` in `dsa_m4_bench.hip`): **Justified** (benchmark harness stdout/stderr reporting and per-case RAII buffer lifecycle, never inside timed kernel loops).
  - 6 CHECK (`BARRIER_ADDED` in `dsa_m4_gfx1151.hip`): **Justified** (all 6 `__syncthreads()` are required for LDS tile/score/factor visibility).
  - 3 CHECK (`UNROLL_OFF` in `dsa_m4_gfx1151.hip:106,118,163`): **Justified** (prevents VGPR blowup and register spilling across `device_exp` and value-stripe loops; verified 0 spills).
  - 13 CHECK (`ATOMIC_OR_VOLATILE`, `KERNEL_CHECKS` in `dsa_m4_gfx1151.hip`): **Justified** (`asm volatile` rematerializes `tid()` and zero-inits `acc[]` to keep VGPRs at 61 with 0 spills; `atomicOr` only fires on cold error paths; `shape()` `__builtin_trap()` guards against launch-shape misconfiguration).
- **`ml_redflag_scan.py --files dsa_m4_spec.hpp dsa_m4_gfx1151.hip dsa_m4_bench.hip`:** 8 hits (0 HIGH, 8 CHECK), **0 blocking**:
  - 6 CHECK (`NAN_MASK`): **Justified** (fail-closed `isfinite` detection that flags `nonfinite` error and aborts, never masks or drops NaNs).
  - 2 CHECK (`SEED` in `dsa_m4_spec.hpp:296-297`): **Justified** (deterministic LCG fixture seed `173` shared between host suite and GPU parity benchmark).

---

## 5. Non-Blocking Notes (Informational Only)

1. **Dynamic `libm.so.6` dependency for bit-exact parity (`dsa_m4_spec.hpp:49,113`):** The host oracle calls `libm.so.6`'s `expf@GLIBC_2.27` (`__expf_fma` on FMA3-capable CPUs like Zen 5). This matches glibc >= 2.27 on x86-64 with FMA, and fails closed cleanly via `require()` if the target desktop ever differed.
2. **Host `fmaf@plt` overhead (`dsa_m4_spec.hpp:39`):** Because host code was compiled without `-mfma`, the CPU oracle calls `fmaf@plt` in the inner loop (~3 to 9 s setup time). This does not affect GPU event/wall timings or exceed `< 60s`.
3. **Future library-promotion note (`dsa_m4_gfx1151.hip:183`):** `dsa_cp3_merge_kernel` writes `out[i*D+col]` unconditionally (unlike `attention` which checks `if (output)`). Safe in `dsa_m4_bench` where `result.ptr` is always non-null; add a null guard if ever promoted to reusable library code.
4. **Target ABI floor:** Target desktop needs `libamdhip64.so.7` (`hip_6.0`), `libc.so.6` (`GLIBC_2.34`), and `libm.so.6` (`GLIBC_2.27`). Any mismatch fails fast in the dynamic linker before allocating GPU memory.

---

## 6. Verdict & Exact Safe CLI Invocation

- **Verdict:** **`APPROVE`** for isolated single-node execution on the idle gfx1151 desktop.
- **Peak Memory Allocation:** **82.43 MiB** explicit Host + GPU (**82.67 MiB** 64 KiB GPU-aligned; ~230 to 390 MiB including ROCm runtime overhead; well below 1.0 GiB flag and 3.0 GiB `MemAvailable` hard floor).
- **Exact Safe CLI Invocation** (`dsa_m4_bench` accepts no CLI arguments; wrap with pre-run digest + memory-floor guard + 60 s hard timeout):

```bash
# On the idle target desktop (replace /path/to/dsa_m4_bench with the staged path):
echo "021678d467abcfb0c1e140ecd8f60acd71d87b7831ed466bace76fec65d8ba35  /path/to/dsa_m4_bench" | sha256sum -c - && \
awk '/MemAvailable:/ { if ($2 < 3670016) { print "ABORT MemAvailable_KiB=" $2 > "/dev/stderr"; exit 1 } }' /proc/meminfo && \
timeout -k 5 60 /path/to/dsa_m4_bench
```
