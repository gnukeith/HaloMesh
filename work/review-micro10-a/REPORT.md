# Stage 2/3/4 Pre-Deploy Independent Review (Reviewer A, an independent reviewer)

**Target:** `w1_relu2_fused_bench` (`LD-DEC8`: Fused MXFP4 `W1` + tanh-clamped `squared_relu` + wave32 `__ballot_sync` bitmask `gfx1151` kernel)
**Execution Context:** Isolated single-node benchmark on `framework-3` (`MemAvailable ~4.6 GiB`, live `halomesh-worker.service` running, explicit GPU+host budget `< 200 MiB`)
**Verdict:** **APPROVE** (0 Critical, 0 High, 0 Medium, 2 Low/Nit, 4 Informational; 0 SHA-256 drift)

## Summary

The pinned `w1_relu2_fused_bench` binary and its three source files are clean, lossless, memory-bounded, and safe for isolated single-node execution on live `framework-3`. All four kernels in the embedded `gfx1151` AMDGCN image run wave32 with 0 VGPR/SGPR spills, 0 scratch, 0 LDS, 0 FP64, max 63 VGPRs (`<= 64`), and IEEE FP32 denormal preservation (`denorm_f32=3`, `round_f32=0`, `ieee_mode=1`). Explicit GPU+host allocation is `134.74 MiB` at `--reps 10 --warmup 2 --flush-mb 64` (and `198.74 MiB` at the `--flush-mb 128` CLI cap), with RAII teardown, no `hipDeviceReset`, no cooperative grid launches, no network/file/exec imports, and no PII or `/home/` paths in the binary or sources.

## Exact Safe CLI Invocation

```bash
./w1_relu2_fused_bench --reps 10 --warmup 2 --flush-mb 64
```

- Explicit GPU allocation: `131.66 MiB` (`67.66 MiB` fixed buffers + `64.00 MiB` MALL/L2 flush buffer = 2x the 32 MiB Strix Halo MALL).
- Explicit host allocation: `3.08 MiB`.
- Combined explicit peak: `134.74 MiB` (`65.26 MiB` below the `200 MiB` cap).

---

## 1. Provenance, Immutability & ISA Audit

### 1.1 Start & End SHA-256 Verification (Zero Drift)

All pinned artifacts in `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/w1_relu2_fused/` were hashed before and after all read-only review checks (binary mode verified `0555`, size `128,088` bytes):

| File | Mode | Expected SHA-256 | Start & End SHA-256 | Status |
|---|---|---|---|---|
| `w1_relu2_fused_bench` | `0555` | `84d074ae4fbeb91762b49c686206026256185edce04bd1e04d3af199b5e18f77` | Exact match (start & end) | PASS |
| `w1_relu2_fused_spec.hpp` | `0644` | `274383474ebc0d67ca183ca095a0810b83b787ebd4855e605e3147e4738348fc` | Exact match (start & end) | PASS |
| `w1_relu2_fused_gfx1151.hip` | `0644` | `24d333323de49b6f0e2d13fe27751fcf51a39a47742fb5baeed44a3a50fce25d` | Exact match (start & end) | PASS |
| `w1_relu2_fused_bench.hip` | `0644` | `7ab760639371fd5134cb221d4facfc805a07e744cc27ee889e968fa20a29803c` | Exact match (start & end) | PASS |

### 1.2 Reproduced `audit_isa.py -v gfx1151`

Command (CPU 0 pinned):
```bash
PATH="/usr/lib64/rocm/llvm/bin:/opt/rocm/bin:$PATH" python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py -v gfx1151 /workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/w1_relu2_fused/w1_relu2_fused_bench
```

Result:
- `1` AMDGCN image (`hipv4-amdgcn-amd-amdhsa--gfx1151`), `4` kernels, `wave32`, `0` VGPR spills, `0` SGPR spills, `0` private scratch (`private_segment_fixed_size: 0`, `uses_dynamic_stack: false`), `0` LDS (`group_segment_fixed_size: 0`), `0` FP64 instructions.

| Kernel | VGPR | SGPR | LDS | WMMA | `ds_bpermute` | `v_bfi` | Spill / Scratch |
|---|---|---|---|---|---|---|---|
| `w1fused::w1_relu2_fused_kernel` | 63 | 66 | 0 | 0 | 21 | 10 | 0 / 0 |
| `w1fused::w1_relu2_unfused_kernel` | 62 | 54 | 0 | 0 | 21 | 10 | 0 / 0 |
| `w1fused::w1_bitmask_build_kernel` | 22 | 32 | 0 | 0 | 0 | 0 | 0 / 0 |
| `(anonymous)::w1_flush_kernel` | 6 | 9 | 0 | 0 | 0 | 0 | 0 / 0 |

### 1.3 AMDGCN ELF Kernel Descriptor & Instruction Audit (Extracted from `/tmp` Copy)

Decoded the 64-byte `amdhsa_kernel_descriptor_t` (`.kd` objects in `.rodata` at `0x2100`, `0x2140`, `0x2180`, `0x21c0`):

- All 4 kernels have `COMPUTE_PGM_RSRC1 = 0xe0af000{7,7,2,0}` and `kernel_code_properties = 0x0408`:
  - `FLOAT_ROUND_MODE_32 = 0` (`RN`, round-to-nearest-even)
  - `FLOAT_ROUND_MODE_16_64 = 0` (`RN`)
  - `FLOAT_DENORM_MODE_32 = 3` (`preserve_IEEE_no_flush`: neither inputs nor outputs flushed to zero)
  - `FLOAT_DENORM_MODE_16_64 = 3` (`preserve_IEEE_no_flush`)
  - `ENABLE_IEEE_MODE = 1`, `ENABLE_DX10_CLAMP = 1`, `WGP_MODE = 1`, `MEM_ORDERED = 1`, `FWD_PROGRESS = 1`, `ENABLE_WAVEFRONT_SIZE32 = 1`
- Zero `s_setreg` instructions in any kernel (denormal/rounding mode is never modified dynamically).
- Zero `scratch_*`, zero `*_f64*`, zero `v_mul_legacy*`, zero `s_barrier` instructions across all 4 kernels.
- `__fdiv_rn` lowers to the full IEEE-754 0.5-ULP RN division sequence (`v_div_scale_f32` -> `v_rcp_f32` -> Newton-Raphson `v_fma_f32`/`v_fmac_f32` -> `v_div_fmas_f32` -> `v_div_fixup_f32`), matching x86-64 `divss` bit-for-bit.
- `a != 0.0f` lowers to `v_cmp_neq_f32_e64` (unordered not-equal, returning `true` for `NaN`) in both `w1_relu2_fused_kernel` and `w1_bitmask_build_kernel`.
- `is_finite_f32` lowers to `v_cmp_class_f32_e64 ..., 0x1f8` (finite classes) / `0x207` (non-finite classes) and `v_cmp_nlg_f32_e64 0x7f800000, |v|` (non-finite check).
- `atomicOr(err_flag, bits)` lowers to a `global_atomic_cmpswap_b32 glc` loop gated behind `if (__any(local_err != kErrNone))` and `lane == 0u` (zero atomic traffic on error-free paths).
- Host x86-64 `.text` audit: `0` hardware `vfmadd`/`vfmsub` contractions, `81` explicit `callq fmaf@plt`, confirming `-ffp-contract=off -fno-fast-math` on the host pass so host CPU oracle arithmetic matches GPU device intrinsics bit-for-bit.
- Host `.rodata` strings and AMDGCN kernel names match the pinned `w1_relu2_fused_bench.hip` and `w1_relu2_fused_gfx1151.hip` sources.

---

## 2. Binary Hygiene & Security Audit

Audit depth: Deep pre-deploy binary and source audit covering all CLI entry points (4 flags: `--help`, `--reps`, `--warmup`, `--flush-mb`), dynamic imports, embedded strings, ELF sections, and source files.

- **`ldd`:** Only standard ROCm/system libraries (`libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`, and transitive `libhsa-runtime64.so.1`, `libdrm_amdgpu.so.1`, `libelf.so.1`, `libdrm.so.2`, `libnuma.so.1`, `libz.so.1`, `libzstd.so.1`). Zero unexpected or custom shared libraries.
- **`nm -uC`:** Minimal, expected undefined symbol set: HIP lifecycle/kernel APIs (`hipGetDeviceCount`, `hipGetDevicePropertiesR0600`, `hipSetDevice`, `hipMalloc`, `hipFree`, `hipMemcpy`, `hipMemset`, `hipLaunchKernel`, `hipDeviceSynchronize`, `hipEventCreate/Destroy/Record/Synchronize/ElapsedTime`, `hipGetLastError`, fatbin registration), C stdio (`printf`, `fprintf`, `puts`, `fwrite`, `fflush`), math (`fmaf`, `llround`), string/memory (`strcmp`, `strtol`, `memcpy`, `memmove`, `memset`), and C++ `new`/`delete`.
  - Zero `hipLaunchCooperativeKernel*`
  - Zero `hipDeviceReset`
  - Zero network symbols (`socket`, `connect`, `getaddrinfo`, etc.)
  - Zero filesystem write/open/delete/chmod symbols (`fopen`, `open`, `creat`, `unlink`, `rename`, `chmod`, `mkdir`)
  - Zero process-exec symbols (`system`, `popen`, `exec*`, `fork`, `dlopen`, `ptrace`)
- **`strings -a` (1,416 total strings) & source grep:**
  - Zero `/home/`, `/Users/`, username, hostname (`framework-*`), email, private IP (`10.*`, `172.16-31.*`, `192.168.*`, `100.64-127.*`), or secret hits in the binary or any of the 4 source files.
  - Only path-like strings in the binary are `/lib64/ld-linux-x86-64.so.2` and `/usr/src/debug/glibc-2.44-2.fc45.x86_64/stdlib` (verified via `readelf -p .debug_str` and `.debug_line_str` to come strictly from system `glibc-2.44` `atexit.c` CRT startup code, not user `.hip` sources).

---

## 3. Memory Budget & Live-Node Safety (`framework-3`)

### 3.1 Independent Exact Allocation Audit

| Component | Formula | Exact Bytes | MiB |
|---|---|---|---|
| GPU `nibbles` | `36 * (2400/2) * 1536` | 66,355,200 | 63.2812 |
| GPU `scales` | `36 * 2400 * 48` | 4,147,200 | 3.9551 |
| GPU `mid` | `40 * 2400 * 4` | 384,000 | 0.3662 |
| GPU `x` | `4 * 1536 * 4` | 24,576 | 0.0234 |
| GPU `active_mask` + `force_mask` | `2 * 40 * 75 * 4` | 24,000 | 0.0229 |
| GPU `force_static` | `36 * 75 * 4` | 10,800 | 0.0103 |
| GPU `route` + `err` | `320 + 4` | 324 | 0.0003 |
| **GPU fixed subtotal** | | **70,946,100** | **67.6595** |
| Host `HostBuffers` + `route` + `ids` | `1,958,400 + 3*384,000 + 7*12,000 + 10,800 + 24,576 + 320 + 160` | 3,230,256 | 3.0806 |
| **At `--reps 10 --warmup 2 --flush-mb 64`** | `GPU_fixed + 64 MiB + Host_fixed + 80 B` | **141,285,300** | **134.7402** |
| **At `--reps 10 --warmup 2 --flush-mb 128`** | `GPU_fixed + 128 MiB + Host_fixed + 80 B` | **208,394,164** | **198.7402** |
| **At CLI max `--reps 4096 --flush-mb 128`** | `GPU_fixed + 128 MiB + Host_fixed + 32,768 B` | **208,426,852** | **198.7713** |

All configurations fit strictly below `200 MiB`. At the recommended `--flush-mb 64`, explicit allocation is `134.74 MiB` (`65.26 MiB` below the cap), leaving ample headroom inside `framework-3`'s `~4.6 GiB` `MemAvailable` even after accounting for HIP/ROCm runtime context overhead.

### 3.2 Kernel Guards, Bounds, Termination, Wave32 Contract & RAII

- **Launch & dimension guards:** `w1_fused_bad_launch`, `w1_unfused_bad_launch`, `w1_bitmask_build_bad_launch`, and `w1_dim_error` (`w1_relu2_fused_spec.hpp:518-678`) reject `blockDim != (128,1,1)`, under-provisioned `gridDim`, `U == 0` or `U > 40`, `N/K == 0` or `> 8192` or `% 32 != 0`, `M == 0` or `> 4`, `top_k == 0` or `> 10`, `num_experts == 0` or `> 0xFFFE`, null or misaligned pointers (`x` 16 B, `nibbles` 16 B, `scales`/`force_static`/`mid`/`active_mask`/`force_mask`/`err_flag` 4 B, `route` 8 B), and non-wave32 execution (`wave32_ok_dev()`).
- **OOB & integer overflow bounds:** Expert offsets (`size_t(eid) * size_t(w1_nibble_bytes(N, K))`), group offsets (`size_t(ng) * size_t(G) * 512u`), token row offsets (`size_t(tok[t]) * size_t(K)`), and output offsets (`size_t(rows[t]) * size_t(N) + neuron`) all promote to `size_t`. Prefetch reads at `b + 1` are strictly guarded by `if (b + 1u < G)` (`w1_relu2_fused_gfx1151.hip:264`), and `G >= 1` is enforced before the initial `b = 0` load. All 16 B `w1_load_u4` reads on `nibbles` and `x` are provably 16-byte aligned because `K % 32 == 0`, `N % 32 == 0`, `kbase` is a multiple of 4 floats, and base pointers are checked 16 B aligned.
- **Loop termination:** Every device loop has a fixed finite upper bound (`k < K` step 32, `b < G` step 1, `half < 8`, `jj < 4`, `t < CT`, `g < G`, and `i < n` with `stride = gridDim.x * blockDim.x >= 256` in `w1_flush_kernel`).
- **`__ballot_sync(0xFFFFFFFFull, ...)` & `__shfl` wave32 contract:** Every branch before `w1_block_fast` (`__shfl` nibble LUT), `wave32_ballot`, `__any`, and `wave32_or_reduce` is strictly wave-uniform (`bad_launch`, `dim_err`, `wave32_ok_dev`, `z = blockIdx.y >= U`, `ng = blockIdx.x * 4 + wave >= NG`, `entry = route->entries[z]`, `ent_err`, `entry.expert_id == kNoExpert`, `C`, `G`, and `__any(w1_scale_bad(cur_sc))`). All 32 lanes of every active wave participate together.
- **RAII cleanup:** `DeviceBuffers` (`w1_relu2_fused_bench.hip:137-210`) and `EventPair` (`w1_relu2_fused_bench.hip:212-224`) release every `hipMalloc` pointer and `hipEvent_t` in their destructors on all normal and early-return error paths (`hipFree(nullptr)` is a safe no-op; pointers are nulled after free).

---

## 4. Lossless Math & Parity Honesty Audit

- **MXFP4 E2M1 + UE8M0 decode:** `decode_e2m1_f32`, `scale_f32_ftz_safe`, `weight_from_panel`, `w1_weight_bits`, and `w1_weight_fast_bits` (`w1_relu2_fused_spec.hpp:208-259`) are bit-for-bit identical to `relu2_w2_v2_spec.hpp:166-205`. Exhaustive verification across all `4,096` `(scale, nibble)` pairs confirms:
  - Nibbles `0` and `8` both canonicalize to `+0.0f`.
  - Scale `0` uses FTZ-safe two-step multiply (`* 2^-64 * 2^-63`, preserving exact subnormals).
  - Scales `1..252` match `w1_weight_fast_bits` and warp-shuffle `w1_decode_e2m1_bits` + `__fmul_rn` bit-for-bit with `0` error flags.
  - Scales `253` and `254` flag `kErrNonFiniteCompute` on overflow (e.g., `6.0 * 2^126 = +Inf`), while keeping finite values exact.
  - Scale `255` emits canonical qNaN (`0x7FC00000`) and flags `kErrScaleNaN` (without spuriously flagging `kErrNonFiniteCompute` in the decoder itself).
- **Deterministic `16 * tanh(y / 16)` squared-ReLU (`w1_tanh_f32` / `w1_relu2_f32`):**
  - Independent exhaustive CPU-0 audit over all `1,091,620,046` positive FP32 bit patterns in `[0.0f, 9.05f]` verified: `0` out-of-range outputs (`0.0f <= t <= 1.0f`), `0` monotonicity inversions, exact `0`-ULP agreement across all `8,388,865` subnormals/near-zero floats and all `104,859` floats in `[8.95f, 9.05f]`, `max_ulp = 1` (`0` values `> 1` ULP) across `[0.49f, 0.51f]` (`503,317` floats) and full-range stride-256 sweep (`4,264,141` floats) vs `float(std::tanh(double(x)))`.
  - Exact saturation transition matches `double` reference bit-for-bit: `0x41102cb3` -> `0x3f7fffff`, `0x41102cb4` (`9.01091385f`) -> `0x3f800000` (`1.0f`).
  - Exact special values: `y = +-0.0f -> +0.0f`, `y <= 0 finite -> +0.0f`, `y = -Inf -> +0.0f`, `y = +Inf -> 256.0f (0x43800000)`, all NaN encodings (`sNaN`, `qNaN`, negative NaN, payload NaN) -> canonical `0x7FC00000` (eliminating cross-architecture x86 `0xFFC00000` vs AMDGCN `0x7FC00000` divergence on `Inf * 0` or `Inf - Inf`). Output is never `-0.0f`.
- **Equivalence to `relu2_w2_v2` standalone `bitmask_build`:** Directly cross-checked against `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/relu2_w2_v2/relu2_w2_v2_gfx1151.hip:547-557`, which computes `masks_z[g] = ballot(any active token m_t[k] != 0.0f) | force_masks_e[g]`. Because `w1_relu2_f32` only ever produces `+0.0f`, finite `> 0.0f`, or canonical `qNaN` (where `qNaN != 0.0f` is `true` via `v_cmp_neq_f32`), `active_mask[z][ng] | force_mask[z][ng]` equals `relu2_w2_v2`'s mask word bit-for-bit on every reachable output.
- **Benchmark & parity honesty (`w1_relu2_fused_bench.hip`):**
  - Genuine cold-MALL AB/BA interleaving (`unfused_first = ((r & 1u) == 0u)`, lines 783-825) with a 64 MiB read+write flush (`w1_flush_kernel`) + `hipDeviceSynchronize()` before every timed arm launch and before every standalone `build_ms` launch.
  - Honest `unfused` baseline: launches `w1_relu2_unfused_kernel` immediately followed by `w1_bitmask_build_kernel` with no artificial flush in between (so `mid` stays realistically warm in L2/MALL), and `w1_bitmask_build_kernel` uses wave32 `__ballot_sync` without `counts`/`glists`/LDS overhead (conservative vs `relu2_w2_v2`'s full builder).
  - Full bit-exact parity gate on all 8 sweep points (`M in {4, 1}`, `s in {0.0, 0.70, 0.85, 0.90}`) plus 2 `SPECIAL` points (`scales {0, 253, 254, 255}`, `x in {+0, -0, denorm_min, finite, qNaN, sNaN, +Inf, -Inf}`): verifies CPU oracle vs unfused GPU, CPU oracle vs fused GPU, unfused vs fused GPU (`mid`, `active_mask`, `force_mask`, `d_err`), W2 v2 mask reference, zero `-0.0f`, exact sparsity fixture counts, and `d_err` negative controls (`0x00` on normal points, `0x0e = kErrScaleNaN | kErrNonFiniteInput | kErrNonFiniteCompute` on `SPECIAL` points).

---

## 5. Host Test Suite & Red-Flag Scan

### 5.1 Host Test Suite (`test_w1_relu2_fused.cpp`, CPU 0)

Compiled standalone to `/tmp/` (cleaned up immediately) and executed on CPU 0 with strict flags (`-O3 -DNDEBUG -std=c++20 -Wall -Wextra -Wpedantic -Wshadow -Werror -ffp-contract=off -fno-fast-math`) under both `clang++` and `g++`:

- **`clang++`:** `ALL_TESTS_PASS` (`DECODE pairs=4096 mismatches=0`, `ACTIVATION specials_ok=1 max_ulp_double=1 max_ulp_libm=1 neg_zero=0 hash_tanh=0x3f46d5d7f70ad7f2 hash_relu2=0x18c041085a4284cd`, `PACK small/flash=0`, `SMALL/NEGATIVE_CONTROLS/SPECIAL_SCALES/FULL M=1 & M=4` all 0 mismatches).
- **`g++`:** `ALL_TESTS_PASS` with bit-identical `hash_tanh` and `hash_relu2`.

### 5.2 Slowdown & Integrity Red-Flag Scans

- **`perf_redflag_scan.py`** on the 4 source files: **107 hits (24 HIGH, 83 CHECK)**, all dispositioned:
  - `HIGH DEBUG_BUILD` (4 hits: `w1_relu2_fused_bench.hip:28`, `w1_relu2_fused_gfx1151.hip:40`, `w1_relu2_fused_spec.hpp:47, 165`): **False positive** (comments showing `-O3 -DNDEBUG -ffp-contract=off -fno-fast-math`; required for lossless RN parity, binary verified Release `-O3 -DNDEBUG`).
  - `HIGH BLOCKING_COPY` (16 hits, `w1_relu2_fused_bench.hip`): **Justified** (offline fixture uploads and pre-timing parity readbacks, all outside timed GPU windows).
  - `HIGH HOST_SYNC` (4 hits, `w1_relu2_fused_bench.hip:526, 677, 814, 848`): **Justified** (benchmark harness parity sync, cold-MALL flush barrier, and per-rep event sync; zero syncs inside kernels or between unfused pair launches).
  - `CHECK UNROLL_OFF` (2 hits, `w1_relu2_fused_gfx1151.hip:145, 179`): **Justified** (keeps inner 8-iteration `half` loop from blowing up `x0..x3` VGPR pressure; verified `63`/`62` VGPRs with `0` spills and `0` scratch via `audit_isa.py`).
  - `CHECK ATOMIC_OR_VOLATILE` (1 hit, `w1_relu2_fused_gfx1151.hip:68`): **Justified** (error-path-only `atomicOr` gated behind wave-level `__any(local_err != 0)` and `lane == 0`; zero hot-path atomics).
  - `CHECK WAVE64` (3 hits, `w1_relu2_fused_bench.hip:30`, `w1_relu2_fused_gfx1151.hip:42, 53`): **False positive** (`-mno-wavefrontsize64` and `#error` enforce wave32).
  - `CHECK ALLOC_IN_PATH` (20 hits, `w1_relu2_fused_bench.hip:158-198`): **Justified** (one-time startup/teardown `hipMalloc`/`hipFree` outside loops).
  - `CHECK FP64_IN_KERNEL` (31 hits, `w1_relu2_fused_bench.hip`): **False positive** (host-only benchmark summary/fixture math; `0` FP64 instructions verified in AMDGCN ELF).
  - `CHECK LOGGING_IN_PATH` (26 hits: `test_w1_relu2_fused.cpp`, `w1_relu2_fused_bench.hip`): **Justified** (host CLI/test/benchmark stdout reporting outside timed windows; zero device logging).
- **`ml_redflag_scan.py`** on the 4 source files: **8 hits (0 HIGH, 8 CHECK)**, all dispositioned:
  - `CHECK NAN_MASK` (6 hits, `test_w1_relu2_fused.cpp:93, 193, 202, 203, 207, 669`): **False positive** (explicit unit-test assertions verifying NaN propagation and overflow detection).
  - `CHECK SEED` (2 hits, `w1_relu2_fused_bench.hip:710, 913`): **Justified** (deterministic per-point fixture seeds; every sweep and special point is printed unconditionally).

---

## 6. Findings

### Blocking (Critical / High)
None.

### Should Fix (Medium)
None.

### Nits (Low, Non-Blocking)
1. **`w1_relu2_fused_bench.hip:607`**: `std::strtol(val, &end, 10)` checks `end == nullptr || *end != '\0'` without checking `end == val`, so an empty string argument (`--flush-mb ""` or `--warmup ""`) silently parses as `0` instead of returning `BENCH_ARG_BAD` (`--reps ""` still fails via `v < 1`). Safe under memory bounds, worth tightening to `end == val || *end != '\0'` on any future rebuild.
2. **`w1_relu2_fused_bench.hip:80-83`**: `kHostBound` budgets `4096` bytes for miscellaneous host vectors, whereas at the maximum CLI `--reps 4096`, `unfused_ms` + `fused_ms` allocate `32,768` bytes (`+28.1 KiB` above `kHostBound`). Combined peak at `--flush-mb 128 --reps 4096` is `198.77 MiB`, still `< 200 MiB` (`1.23 MiB` margin), and at `--reps 10 --flush-mb 64` it is `134.74 MiB`.

### Informational
1. **`w1_relu2_fused_bench.hip:861`**: `build_ms` prints the arithmetic mean over `reps` cold-MALL standalone builder runs, while `unfused_ms` / `fused_ms` print both median and mean (with `speedup` from medians).
2. **`w1_relu2_fused_bench.hip:939-943`**: GPU `d_err` negative controls cover `kErrScaleNaN | kErrNonFiniteInput | kErrNonFiniteCompute` (`0x0e`); launch/dim/route validators share the same `W1_HD` code and are unit-tested on host in `test_w1_relu2_fused.cpp`.
3. **`w1_relu2_fused_gfx1151.hip:355, 507`**: `kNoExpert` entries for `z < U` return early without zeroing `active_mask[z]`/`force_mask[z]`, matching the documented caller-zeroed contract and `compact_route_table_impl` (which packs valid entries in `0..U-1`). If later integrated into an engine reusing mask buffers without `hipMemset`, ensure `z < U` never carries `kNoExpert` or write `0u` explicitly.
4. **Host ELF `.debug_*` sections**: Present only from system `glibc-2.44` `atexit.c` CRT object, zero user source paths or PII.
