# Stage 2/3/4 Independent Pre-Deploy Review (Reviewer A, an independent reviewer): `relu2_w2_v4_bench` (`LD-DEC10`)

- **Verdict:** **APPROVE** (safe to copy to `framework-3` and execute under the bounded CLI below)
[Local workflow details omitted.]
- **Review depth:** Full Stage 2/3/4 pre-deploy audit covering pinned SHA-256 integrity, GFX1151 ISA & `.kd` descriptor verification, binary hygiene, lossless FP32/MXFP4 math & parity proofs, memory budget (`< 200 MiB`), multi-compiler CPU test execution, and red-flag scan disposition.
- **Target artifact directory (read-only):** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/relu2_w2_v4/`

## What This Change Does

`relu2_w2_v4` rewrites the lossless MXFP4 `squared_relu` W2 (`down_proj`) kernel for `gfx1151` (RDNA 3.5, wave32) to reach full 16 waves/SIMD occupancy (53 VGPR dense, 59 VGPR gated, 16 KiB LDS, zero `ds_bpermute_b32` in dense and gated) while eliminating the group-level sparsity collapse at `s = 0.95`. It uses a 64-byte per-neuron 128-row tile layout (`N*K/2` nibble bytes + `N*(K/32)` scale bytes, identical byte footprint to native MXFP4), splits experts into an exact normal-scale fast path (`all_scales_normal == 1`, scales `[1, 252]`) vs a checked branchless path (`w4_weight_bits`), and balances gated active-neuron pairs across 8 waves via a wave32 bitonic snake-draft (`order[16]`). The standalone benchmark binary (`relu2_w2_v4_bench`) runs two mandatory bit-exact CPU-vs-GPU verification gates (`VERIFY_SPECIAL` and `VERIFY_FAST`) before sweeping `M=4/U=36` and `M=1/U=10` across `s in {0.00, 0.50, 0.70, 0.85, 0.90, 0.95, 1.00}` with 64 MiB MALL flushes before every timed AB/BA launch.

## Pinned Artifact Integrity (Start & End SHA-256)

Every pinned file matched the exact expected SHA-256 digest and permissions at both the start and end of the review (zero drift):

| File | Mode | Start SHA-256 | End SHA-256 | Match |
|---|---|---|---|---|
| `relu2_w2_v4_bench` | `0555` | `fd941778f10e5032915c8bc39b7c513ea79ce809b4cdc77cb385fc2e41fa2e2f` | `fd941778f10e5032915c8bc39b7c513ea79ce809b4cdc77cb385fc2e41fa2e2f` | PASS |
| `relu2_w2_v4_spec.hpp` | `0644` | `9e8cad7a2463b7e9bdbcb7fa8152490fdbb7f89086845c3d83047f51f485cead` | `9e8cad7a2463b7e9bdbcb7fa8152490fdbb7f89086845c3d83047f51f485cead` | PASS |
| `relu2_w2_v4_gfx1151.hip` | `0644` | `6518a28c94c995b298a526f94b8cd5c5f716076bad522d059909bfd43ff20865` | `6518a28c94c995b298a526f94b8cd5c5f716076bad522d059909bfd43ff20865` | PASS |
| `relu2_w2_v4_bench.hip` | `0644` | `86b54c73602174ec3bdba639fbde50f4e2ee86a186800846f4b3baeb0e81c6a8` | `86b54c73602174ec3bdba639fbde50f4e2ee86a186800846f4b3baeb0e81c6a8` | PASS |

## Checklist Verification Results

### 1. ISA Audit & `.kd` Kernel Descriptors (`gfx1151`)

Reproduced with:
`nice -n 19 ionice -c 3 taskset -c 8 env PATH="/usr/lib64/rocm/llvm/bin:/opt/rocm/bin:$PATH" python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py -v gfx1151 .../relu2_w2_v4_bench`

- **Result:** `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 4, 'images': 1, 'wmma': 0, 'bpermute': 37, 'bfi': 0}` (exit 0).
- **Per-kernel metrics (exact match to target spec):**

| Kernel | Wave | VGPR | SGPR | LDS (B) | Spills / Scratch / FP64 | `ds_bpermute_b32` | `s_barrier` |
|---|---|---|---|---|---|---|---|
| `relu2_w2_v4_dense_kernel` | 32 | 53 | 63 | 16384 | 0 / 0 / 0 | 0 | 5 |
| `relu2_w2_v4_gated_kernel` | 32 | 59 | 54 | 16384 | 0 / 0 / 0 | 0 | 5 |
| `relu2_bitmask_build_v4_kernel` | 32 | 24 | 43 | 1028 | 0 / 0 / 0 | 37 | 3 |
| `relu2_flush_kernel` | 32 | 6 | 9 | 0 | 0 / 0 / 0 | 0 | 0 |

- **Occupancy verification (gfx1151):** 53 VGPRs (granule 6 = 56 VGPRs/wave) and 59 VGPRs (granule 7 = 64 VGPRs/wave) out of 1536 VGPRs/SIMD, with 16384 B LDS/CTA (64 KiB/CU = 4 CTAs/CU = 32 waves/CU), both sustain the full **16 waves/SIMD** ceiling.
- **`.kd` descriptors verified directly against `/usr/lib64/rocm/llvm/include/llvm/Support/AMDHSAKernelDescriptor.h`:**
  - `relu2_w2_v4_dense_kernel.kd`: `rsrc1=0xe0af0006`, `props=0x0408`
  - `relu2_w2_v4_gated_kernel.kd`: `rsrc1=0xe0af0007`, `props=0x0408`
  - `relu2_bitmask_build_v4_kernel.kd`: `rsrc1=0xe0af0002`, `props=0x0408`
  - `relu2_flush_kernel.kd`: `rsrc1=0xe0af0000`, `props=0x0408`
  - Every single kernel has: `FLOAT_ROUND_MODE_32=0` (round-to-nearest-even), `FLOAT_DENORM_MODE_32=3` (`FLUSH_NONE`, no FTZ), `FLOAT_DENORM_MODE_16_64=3`, `ENABLE_IEEE_MODE=1`, `WGP_MODE=1`, `MEM_ORDERED=1`, `FWD_PROGRESS=1`, `ENABLE_WAVEFRONT_SIZE32=1`, `USES_DYNAMIC_STACK=0`, `private_segment_fixed_size=0`.
- **FP opcode & instruction correspondence audit (`llvm-objdump -d --mcpu=gfx1151`):**
  - Strictly IEEE FP32 ops (`v_fmac_f32_e32`, `v_dual_fmac_f32`, `v_mul_f32_e32`, `v_dual_mul_f32`, `v_add_f32_e32`, `v_dual_add_f32`, `v_cmp_nlg_f32_*`). Zero `v_mad_f32`, zero `v_mul_legacy_f32`, zero FP64, zero `scratch_*`.
  - `relu2_bitmask_build_v4_kernel` has 37 `ds_bpermute_b32` instructions: 6 (8-lane XOR OR-reduce for active/unsafe masks) + 1 (partner count XOR-16) + 30 (15 bitonic sort stages x 2 values `key` and `id`).
  - `relu2_flush_kernel` (39 instructions) retains the full strided `global_load_b32` -> `v_add_nc_u32` -> `global_store_b32` loop over all `n` elements (not optimized away).
  - `relu2_w2_v4_dense_kernel` and `relu2_w2_v4_gated_kernel` emit instruction-for-instruction identical tree-reduction blocks (`ds_load_2addr_stride64_b32` + steps 8, 4, 2, 1 with lower operand first).
  - `global_atomic_cmpswap_b32` (1 per dense/gated kernel) is LLVM's wave-reduced lowering of `flag_error_dev`'s cold `atomicOr(err_flag, local_err)` right before `s_endpgm` (never hit when `local_err == 0`).

### 2. Binary Hygiene, Symbols, Bounds & Uniform Barriers

- **Dynamic linkage (`ldd`):** Standard ROCm/glibc runtime only (`libamdhip64.so.7`, `libhsa-runtime64.so.1`, `libdrm_amdgpu.so.1`, `libdrm.so.2`, `libstdc++.so.6`, `libm.so.6`, `libc.so.6`, `libgcc_s.so.1`, `libelf.so.1`, `libnuma.so.1`, `libz.so.1`, `libzstd.so.1`). Zero unexpected or custom libraries.
- **Undefined symbols (`nm -uC`):** Strictly standard HIP launch/memory/event APIs (`hipMalloc`, `hipFree`, `hipMemcpy`, `hipMemset`, `hipLaunchKernel`, `hipDeviceSynchronize`, `hipEventCreate/Destroy/Record/Synchronize/ElapsedTime`, `hipGetDeviceCount`, `hipGetDevicePropertiesR0600`, `hipSetDevice`, `hipGetLastError`), `fmaf`, `strtol`, `printf`/`fprintf`/`puts`/`fwrite`/`fflush`, `strcmp`/`memcpy`/`memmove`/`memset`, and C++ allocator/ABI runtime.
  - Zero network symbols (`socket`, `connect`, etc.).
  - Zero filesystem write/exec symbols (`fopen`, `open`, `unlink`, `system`, `popen`, `exec*`, `dlopen`).
  - Zero `hipLaunchCooperativeKernel` and zero `hipDeviceReset`.
- **Strings & ELF sections (`strings -a`, `readelf -p .comment -p .debug_str -p .debug_line_str`):**
  - Zero `/home/`, `/Users/`, `/root/`, usernames, private IPs, or personal hostnames across both the host ELF and the extracted AMDGPU code object.
  - `.comment` shows `clang version 22.0.0.rocm` + `Linker: LLD 22.0.0`; tiny `.debug_str`/`.debug_line_str` contain only glibc CRT `atexit.c` debug info (`/usr/src/debug/glibc-2.44-2.fc45.x86_64/stdlib`).
- **Host binary correspondence (`objdump -d -C` on `main`):** Confirmed `0x1001` (cap 4096), `0xc800000` (200 MiB cap), `0x800000` (8 MiB host reserve), `run_verification` before `upload_weights`, and `launch_flush` -> `hipEventRecord(start)` -> kernel -> `hipEventRecord(stop)` -> `hipEventSynchronize(stop)` -> `hipEventElapsedTime` on all timed arms.
- **CLI & loop bounds:**
  - `--reps`: integer `[0, 4096]` (`0` clamped to `1`).
  - `--warmup`: integer `[0, 4096]`.
  - `--flush-mb`: integer `[0, 256]`, further hard-gated by `fixed_bytes + flush_bytes + kHostReserveBytes < 200 MiB` (max accepted `--flush-mb` is `123`).
  - All device loops are strictly bounded (`G <= 256`, `C in 1..4`, `q in 0..1`, `U <= 40`, `tile < N/128`, `N <= 65536`, `K <= 8192`). All within-expert byte offsets fit in `uint32_t` (max `goff << 4` is `255 * 65536 * 16 = 0x0FF00000 < 0xFFFFFFFF`), with expert base multiplied in `size_t`.
- **Uniform barriers & LDS safety:**
  - `relu2_w2_v4_dense_kernel` / `relu2_w2_v4_gated_kernel` (5 `s_barrier` each): every early exit (`bad || dim_err`, `!wave32_ok_dev()`, `tile >= num_tiles`, `ent_err`, `kNoExpert`) and path branch (`all_normal`, `C == 2`, pass loop `p < C`) is CTA-uniform. Each pass runs one `__syncthreads()` between the 16-pair `ds_store_b128` writes into 16 KiB `s_a` and the `tid < 128` tree-reduce reads, plus a CTA-uniform `if (p + 1u < C) __syncthreads()` between passes to prevent WAR races on `s_a`.
  - `relu2_bitmask_build_v4_kernel` (3 `s_barrier`): all early exits are CTA-uniform; Barrier 1 follows `s_unsafe = 0`; in the `base` loop, `if (g >= G) continue` is uniform across each 8-lane `group_slot` so XOR shuffles `(4, 2, 1)` stay strictly within active 8-lane subgroups; Barrier 2 precedes `s_masks[tid] |= unsafe` (`G <= 256 = kBuildThreads`); Barrier 3 precedes `tid < 32` (full wave 0) compacting `glists` (`uint8_t`, safe for `G <= 256`), `counts` (`uint16_t`), and running `w4_bitonic_sort32` + snake-draft `order[16]`.

### 3. Lossless Math, Parity, Sparsity & Memory Budget Audit

- **`all_scales_normal` fast path vs exact checked path:**
  - `pack_w2_v4_layout` sets `all_scales_normal = 1` iff every scale byte in the expert lies in `[1, 252]`. Any occurrence of `0, 253, 254, 255` clears the flag to `0` and forces the entire expert onto `w4_weight_bits`.
  - For all `sc in [1, 252]` and all 16 E2M1 nibbles (including nibble `8` canonicalized to `+0.0`, `sc=1, nib=1` subnormal `2^-127 = 0x00400000`, and `sc=252, nib=7` max finite `0x7F400000`), `w4_apply_fast` is 100% bit-exact and finite with `denorm_f32=3` and `ieee_mode=1`.
  - For `sc in {0, 253, 254, 255}`, `w4_weight_bits` matches `weight_from_panel` across all 4,096 `(scale, nibble)` pairs, flags `kErrScaleNaN` on `sc == 255` and `kErrNonFiniteCompute` on `sc in {253, 254}` overflows, and preserves exact subnormals on `sc == 0` via `(e * 2^-64) * 2^-63`.
- **Signed-zero / underflow / NaN-skipping proof (`safe_min_exp_field` + `force_masks`):**
  - Independent exact rational check (`fractions.Fraction`) verified all 3,558 finite non-zero MXFP4 `(sc, nib)` pairs (`max min_field = 155`): every non-zero finite MXFP4 weight has at most 2 significand bits (`1.0` or `1.1`), so whenever a normal input `x` has biased exponent `E >= safe_min_exp_field = max(1, 27 - floor(log2(|w|)))`, we have `|w * x| >= 2^-100` and exact product LSB `>= 2^-124`. By induction from `acc = +0.0f`, every intermediate FMA sum is an exact integer multiple of `2^-124`, so underflow to `-0.0f` is mathematically impossible along a non-escalated neuron chain, making skipping `x == ±0.0f` 100% bit-exact.
  - Any subnormal, non-finite, or `E < safe_field` input sets `unsafe_mask` bit `j`, forcing all groups `0..G-1` for neuron `j` active. Any non-finite weight (`Inf` or `NaN`) sets `force_masks[g]` bit `j`, preventing `0 * Inf`/`0 * NaN` skips.
- **Bitonic snake-draft & `tree_reduce32` determinism:**
  - Verified `w4_bitonic_sort32` + snake-draft (`slot = tid < 8 ? 2*tid : 31 - 2*tid`) independently in Python across 5,009 cases (9 adversarial tie/zero/alternating patterns + 5,000 random): 100% exact match to descending-work / ascending-id sort and valid permutation of `0..15` on every case.
  - Each wave computes exact ascending-`g` FMA chains for `(pair, pair+16)`, executes step-16 `w4_add(chain[0], chain[1])` into `s_a[t][pair]`, and `tid < 128` reduces `0..15` with exact steps 8, 4, 2, 1 (lower operand first).
- **Zero dense-replay cliff at `s = 0.95`:**
  - Confirmed zero dense-replay fallback branches in `relu2_w2_v4_gfx1151.hip`.
  - Exact host simulation of `bench.hip`'s `make_mid` and routes at `s = 0.95`:
    - `M=1, U=10`: `1200/24000` active neurons (`5.00%`), `700/750` active groups (`93.3%`), **`89.79%` logical byte reduction**, **`max_wave_imbalance = 0`**.
    - `M=4, U=36`: `4786/86400` active neurons (`5.54%`), `2345/2700` active groups (`86.9%`), **`89.67%` logical byte reduction**, **`max_wave_imbalance = 1`**.
- **Cold-MALL flush & AB/BA timing integrity:**
  - Every timed arm (`dense` and `gated` alternating AB on even `r` and BA on odd `r`, plus every timed `build` rep) runs on stream `nullptr` as: `launch_flush(db)` (64 MiB read+write = 2x 32 MiB MALL) -> `hipEventRecord(start)` -> timed kernel -> `hipEventRecord(stop)` -> `hipEventSynchronize(stop)` -> `hipEventElapsedTime`.
- **Peak GPU + host memory budget (`< 200 MiB`):**
  - `gpu_fixed` = `71,586,744 B` (`68.27 MiB`)
  - `flush` (default 64 MiB) = `67,108,864 B` (`64.00 MiB`)
  - Total GPU allocations = `138,695,608 B` (`132.27 MiB`)
  - Peak simultaneous host allocations = `3,919,500 B` (`3.74 MiB` during `upload_weights`, well below `kHostReserveBytes = 8.00 MiB`; `0.13 MiB` in `verify_pass`, `0.88 MiB` in sweep)
  - Actual peak GPU + host = **`136.01 MiB`** (program guard reports `140.27 MiB < 200.00 MiB`).

### 4. CPU Test Suite (`test_relu2_w2_v4.cpp`) & Red-Flag Scans

Compiled and executed on CPU 8 (`nice -n 19 ionice -c 3 taskset -c 8`):
- `g++ 16.2.1 -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wpedantic -Wshadow -Werror`: **PASS** (0 warnings, `TESTS_PASS`, 4096 weight combos, 21034 scale words, 8 pack shapes, 4096 tree vectors, 2000 bitonic cases, 24 sweep shapes / 25600 outputs, signed-zero guard, 8/8 mutations caught, negative controls).
- `clang++ 23.1.8 -std=c++20 -O2` (and `-O3`, `-O0`, same strict warning flags): **PASS** (0 warnings, `TESTS_PASS`).
- `g++ 16.2.1 -O3`: uncovered Low finding #1 below (`test_tree_and_bitonic` only; 6 NaN-payload-only diffs under GCC `-O3` operand commutation, 0 real math defects).
- Note: `g++ -fsanitize=address,undefined` could not link on this host because `/usr/lib64/libasan.so.8.0.0` is not installed (`libasan` package absent).

**Red-flag scan disposition:**
- `perf_redflag_scan.py` (4 files, whole-file mode): 163 hits (51 HIGH, 112 CHECK):
  - **4 HIGH `DEBUG_BUILD`** (`bench.hip:22`, `gfx1151.hip:34`, `spec.hpp:193`, `test.cpp:16`): **False positive** (regex matched `-ffp-contract=off` / `-O2` inside doc comments; actual binary is `-O3 -DNDEBUG` verified via ISA/ELF).
  - **40 HIGH `BLOCKING_COPY` + 7 HIGH `HOST_SYNC` + 32 CHECK `ALLOC_IN_PATH` + 32 CHECK `FP64_IN_KERNEL` + 37 CHECK `LOGGING_IN_PATH`** (`bench.hip` and `test.cpp` only): **Justified / False positive** (benchmark harness setup, parity readbacks, host timing stats in `double`, and CLI/result output; zero copies/syncs/allocs/FP64/logs inside any device kernel or inside the timed event window).
  - **2 CHECK `WAVE64`** (`bench.hip:24`, `gfx1151.hip:36`): **False positive** (matched `-mno-wavefrontsize64` in comments; ISA audit confirms wave32).
  - **6 CHECK `BARRIER_ADDED`** (`gfx1151.hip:557,666,689,783,821,824`): **Justified** (mandatory CTA-uniform LDS synchronization for `s_a`, `s_unsafe`, and `s_masks`).
  - **2 CHECK `ATOMIC_OR_VOLATILE`** (`gfx1151.hip:67,819`): **Justified** (`err_flag` error-only path never fires on valid inputs; `s_unsafe` LDS atomic only fires on subnormal/nonfinite/underflow escalation).
  - **1 CHECK `UNROLL_OFF`** (`gfx1151.hip:526`): **Justified** (`#pragma unroll 1` over `q = 0..1` intentionally keeps VGPR count at 53/59 for 16 waves/SIMD occupancy).
- `ml_redflag_scan.py` (4 files): 1 hit (`CHECK SEED` at `test_relu2_w2_v4.cpp:1080` deterministic fixture RNG): **False positive**.
- Privacy / dangerous-API grep across all 4 source files: **0 hits**.

## Findings

### Blocking (Critical / High)
None.

### Should Fix (Medium)
None.

### Low / Non-Blocking Follow-Up Notes (Do Not Block `framework-3` Run)

1. **`test_relu2_w2_v4.cpp:663-677` (`test_tree_and_bitonic` fails 6 NaN-payload assertions under `g++ -O3`):**
   - **Failure scenario:** `bits = uint32_t(sm64(rng))` generates random non-canonical NaN bit patterns alongside canonical `0x7FC00000`. Under `g++ 16.2.1 -O3`, GCC legally commutes `w4_add(x, y)` operands while x86 SSE `addss`/`addps` keeps operand 1's NaN payload, producing 6 cases where both results are NaN (`both_nan=1`) with different payloads (e.g., `0x7fe55b1e` vs `0x7fc00000`). Passes cleanly at GCC `-O2` and Clang `-O0/-O2/-O3`. Does not affect `relu2_w2_v4_bench` (built with ROCm Clang 22; `VERIFY_SPECIAL` only injects canonical `0x7FC00000` NaNs; dense and gated GPU kernels emit identical reduction ISA).
   - **Suggested fix:** Mask/replace random NaN bit patterns in `test_tree_and_bitonic` with canonical `0x7FC00000`, or treat dual-NaN payload choice as canonical in that unit test.
2. **`relu2_w2_v4_gfx1151.hip:303-358` & `relu2_w2_v4_spec.hpp:258` (dead `if constexpr` branch & unused helper):**
   - Branch 3's `if constexpr (kFast)` inside `w4_chain` is unreachable because `CT` is only instantiated as `1u` or `2u` (handled by branches 1 and 2). Discarded at compile time (zero binary impact), and `w4_scale_word_bad` is only used by `test_relu2_w2_v4.cpp`. Delete in a follow-up minimalism pass.
3. **`relu2_w2_v4_bench.hip:734-740` (empty string CLI arg nit):**
   - `std::strtol(val, &end, 10)` does not reject `end == val` (e.g., `--reps ""` parses as `0` and clamps to `1`, safe and bounded). Add `end == val` check in a follow-up edit.
4. **`relu2_w2_v4_gfx1151.hip:819` (redundant LDS atomic on rare unsafe path):**
   - `if (unsafe_word != 0u) (void)atomicOr(&s_unsafe, unsafe_word);` executes across all 8 lanes of a `group_slot`. Idempotent and cold; guard with `chunk == 0u` in a follow-up edit.
5. **`relu2_w2_v4_gfx1151.hip:387,493` (trusted-builder contract note):**
   - `relu2_w2_v4_gated_kernel` reads `counts_z[neuron]`, `glists_z[i]`, and `order_z[...]` directly without re-checking bounds in the inner loop (safe because `relu2_bitmask_build_v4_kernel` always generates them on-device and `verify_pass` checks exact host/device match and permutation validity; do not pass unvalidated external buffers directly to `relu2_w2_v4_gated_kernel`).

## Verdict & Exact Safe CLI Invocation

**VERDICT: `APPROVE`**

All pinned SHA-256 digests, GFX1151 ISA/occupancy/`.kd` checks (`denorm_f32=3`, `ieee_mode=1`, wave32, 53/59/24/6 VGPR, 16384/16384/1028/0 LDS, 0 spills/scratch/FP64, 0 `ds_bpermute` in dense/gated), binary hygiene, lossless parity proofs, `s=0.95` wave balance, 64 MiB cold-MALL AB/BA timing, `< 200 MiB` budget (`136.01 MiB` peak actual / `140.27 MiB` planned), and GCC/Clang `-O2` CPU tests passed with zero Critical, High, or Medium findings.

**Exact safe CLI invocation on `framework-3` (default 64 MiB MALL flush, 2 warmup, 10 AB/BA reps, 140.27 MiB planned < 200 MiB cap):**

```bash
./relu2_w2_v4_bench --reps 10 --warmup 2 --flush-mb 64
```
