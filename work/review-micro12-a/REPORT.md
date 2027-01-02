# Independent Pre-Deploy Review Report (Reviewer A, an independent reviewer)

- **Target:** `w1_relu2_fused_v2_bench` (`LD-DEC12`)
- **Stage:** Stage 2 / 3 / 4 Independent Pre-Deploy Review (before isolated single-node execution on `framework-3`, `MemAvailable ~4.6 GiB`)
- **Artifact Directory:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/w1_relu2_fused_v2/`
- **Verdict:** **APPROVE**

## What this change does

`w1_relu2_fused_v2` replaces the v1 warp-shuffle E2M1 lookup table (`__shfl` / `ds_bpermute_b32`) with a pure branchless VALU integer bit-decode (`w1_e2m1_valu_bits`), switches the launch grid from 2D `(ceil(NG/4), U)` to dense 1D `ceil(U*NG/4)` so no waves are wasted per route entry, and uniformizes task/route/pointer values with `v_readfirstlane_b32` so activation loads lower to scalar `s_load_b128`/`s_load_b256`/`s_load_b512` into SGPRs. The benchmark harness also adds strict empty-string CLI rejection (`end == val`), an exact `< 200 MiB` compile-time GPU+host allocation bound (`kHostBound` accounting for `ids` and `kMaxReps = 4096`), a sweep `err_* == 0` parity gate, and exact special-phase error-bit equality (`err_* == 0x0E`).

## Changes and why

| File | What changed vs v1 | Why |
|---|---|---|
| `w1_relu2_fused_v2_spec.hpp` | Added `w1_e2m1_valu_bits` / `w1_e2m1_valu_f32`; updated `w1_fused_bad_launch` and `w1_unfused_bad_launch` for dense 1D grid (`U * NG` tasks, `grid_y == 1`) | Eliminates `ds_bpermute` LUT while keeping 100% bit-exact MXFP4 decode and validating dense 1D launch bounds |
| `w1_relu2_fused_v2_gfx1151.hip` | Replaced `wave32_shfl_u32` LUT and `wave32_or_reduce` shuffle with `w1_e2m1_valu_f32` and `wave32_or_reduce_err` (ballot-based); added `wave_uniform_u32` (`readfirstlane`), dense `(z, ng)` packing, and `CT=1` unrolled / `CT=2..4` rotated VALU block paths | Removes every `ds_bpermute_b32` instruction, feeds `x` from SGPRs via scalar loads, and holds 42 VGPRs with 0 LDS and 0 spills |
| `w1_relu2_fused_v2_bench.hip` | Added `end == val` CLI check, `kMaxReps = 4096`, exact `kHostBound`, `err_* == 0` sweep gate, and exact `err_* == want_bits` special-phase check | Prevents malformed CLI args, enforces `< 200 MiB` memory safety, and fails closed on any unexpected error flag |
| `test_w1_relu2_fused_v2.cpp` | Added exhaustive 4,096-pair v1 comparison, dense-1D launch negative tests, and `test_fast_path_emulation` | Verifies lossless bit-exact parity and inner-loop rotation ordering on CPU |

## Verdict

**APPROVE** for isolated single-node execution on `framework-3`. Zero Critical, High, or Medium defects were found. All pinned SHA-256 digests match at start and end of review, the gfx1151 ISA audit passes with 42 VGPRs / 0 `ds_bpermute` / 0 LDS / 0 spills / 0 scratch / 0 FP64 and IEEE denorms enabled (`denorm_f32=3`, `ieee_mode=1`), binary hygiene is clean, all 4,096 `(nibble, scale)` pairs are proven bit-exact against v1 and the OCP MXFP4 spec, explicit memory peaks at `134.77 MiB` at `--flush-mb 64` (`198.77 MiB` hard ceiling at `--flush-mb 128`), and the host CPU suite passes under GCC 16, Clang 23, and Clang ASan+UBSan.

---

## Checklist Verification & Evidence

### 1. Pinned Artifact SHA-256, Permissions & ISA Audit

All 4 pinned artifacts matched their expected SHA-256 at both start and end of the review (zero drift), and `w1_relu2_fused_v2_bench` has mode `0555`:

| Artifact | Mode | Expected / Start / End SHA-256 | Match |
|---|---|---|---|
| `w1_relu2_fused_v2_bench` | `0555` | `6dee5ae7e8f3e0a7c93851229f1cdefd5ca07faea1b9ee3ef80657c551e6509d` | EXACT |
| `w1_relu2_fused_v2_spec.hpp` | `0644` | `e5c09e390167a578cff406151a22e81583265760e255a97f0676fddc164d43ff` | EXACT |
| `w1_relu2_fused_v2_gfx1151.hip` | `0644` | `5de045e219071a6c1d63d69434013481358e86a87be4d9e51788a0806edd081f` | EXACT |
| `w1_relu2_fused_v2_bench.hip` | `0644` | `af0476e3afd9bcd48e34e506585d5b9200156e6c1c183b9f1ab8da4c8a161ac5` | EXACT |

#### `audit_isa.py -v gfx1151` output (reproduced on CPU 2)

```text
VGPR SGPR LDS WMMA BPERMUTE BFI KERNEL
42 96 0 0 0 10 w1fused_v2::w1_relu2_fused_v2_kernel(...)
42 87 0 0 0 10 w1fused_v2::w1_relu2_unfused_v2_kernel(...)
22 32 0 0 0 0 w1fused_v2::w1_bitmask_build_v2_kernel(...)
6 9 0 0 0 0 (anonymous namespace)::w1_flush_kernel(unsigned int*, unsigned int)
... gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 4, 'images': 1, 'wmma': 0, 'bpermute': 0, 'bfi': 20}
```

- Verified: **4 kernels**, **1 gfx1151 offload image**, **wave32**, **42 VGPRs** (fused & unfused), **0 `ds_bpermute`**, **0 LDS**, **0 VGPR/SGPR spills**, **0 private scratch**, **0 FP64**.
- All 20 `v_bfi_b32` instructions (10 in fused, 10 in unfused, across `CT=1+2+3+4`) were inspected in disassembly and are `v_bfi_b32 vX, 0x7fffffff, 1.0, vY` (sign-bit merge in `w1_tanh_f32`).

#### `.kd` Kernel Descriptor Verification (checked against `AMDHSAKernelDescriptor.h`)

Decoded raw 64-byte `amdhsa::kernel_descriptor_t` structs from `.rodata` of the extracted `gfx1151` ELF (`COMPUTE_PGM_RSRC1` bit offsets verified from `/usr/lib64/rocm/llvm/include/llvm/Support/AMDHSAKernelDescriptor.h`: `FLOAT_ROUND_MODE_32=[13:12]`, `FLOAT_DENORM_MODE_32=[17:16]`, `ENABLE_IEEE_MODE=[23]`, `ENABLE_WAVEFRONT_SIZE32=[10]`):

| Kernel | `rsrc1` | `rnd32` | `denorm_f32` | `denorm_f16_64` | `ieee_mode` | `wave32_prop` | `gsz` / `psz` |
|---|---|---|---|---|---|---|---|
| `w1_relu2_fused_v2_kernel` | `0xe0af0005` | `0` (RN) | `3` (FLUSH_NONE) | `3` | `1` | `1` | `0` / `0` |
| `w1_relu2_unfused_v2_kernel` | `0xe0af0005` | `0` (RN) | `3` (FLUSH_NONE) | `3` | `1` | `1` | `0` / `0` |
| `w1_bitmask_build_v2_kernel` | `0xe0af0002` | `0` (RN) | `3` (FLUSH_NONE) | `3` | `1` | `1` | `0` / `0` |
| `w1_flush_kernel` | `0xe0af0000` | `0` (RN) | `3` (FLUSH_NONE) | `3` | `1` | `1` | `0` / `0` |

### 2. Binary Hygiene, Security & CLI Safety

- **`readelf -d` / `ldd`:** PIE executable, `GNU_RELRO`, non-executable `GNU_STACK` (`RW`), zero `RPATH`/`RUNPATH`. Direct `DT_NEEDED` dependencies are strictly standard runtime libraries: `libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`.
- **`nm -uC`:** Only expected HIP runtime (`hipGetDeviceCount`, `hipGetDevicePropertiesR0600`, `hipSetDevice`, `hipMalloc`, `hipFree`, `hipMemcpy`, `hipMemset`, `hipEvent*`, `hipLaunchKernel`, `hipDeviceSynchronize`, `hipGetLastError`, fatbin registration) and basic libc/libm/C++ symbols (`printf`, `fprintf`, `fwrite`, `puts`, `fflush`, `strcmp`, `__isoc23_strtol`, `fmaf`, `llround`, `memcpy`/`memmove`/`memset`). Zero network (`socket`/`connect`), zero file-open/write/delete (`fopen`/`open`/`creat`/`unlink`), zero exec (`system`/`popen`/`exec*`/`fork`), zero `hipLaunchCooperativeKernel`, zero `hipDeviceReset`, zero `hipMallocManaged`. (`fwrite` is compiler-lowered constant `fprintf(stderr, "BENCH_NO_DEVICE\n")`.)
- **`strings -a` / `readelf -p` / `llvm-dwarfdump` / `ops/check_privacy.py --files`:** Zero `/home/` paths, zero usernames, zero emails, zero private IPs, zero hostnames in both host ELF and extracted `gfx1151` device image, and `ops/check_privacy.py --files` exited 0 on all 4 source files. (`file` notes `with debug_info` solely from Red Hat glibc startup object `atexit.c` at `/usr/src/debug/glibc-2.44-2.fc45.x86_64/stdlib`; zero project debug paths exist.)
- **CLI validation (verified in both `w1_relu2_fused_v2_bench.hip:595-638` and compiled x86-64 disassembly of `main` at `0x159cb..0x15ac0` and `0x18967..0x18bbc`):**
  - Missing value (`i + 1 >= argc`) -> `BENCH_ARG_MISSING`, exit 1.
  - Empty string (`""`, `"   "`) -> `end == val` (`cmp %r15, %rax; je 18967`), rejected with `BENCH_ARG_BAD`, exit 1.
  - Non-integer / trailing chars -> `*end != '\0'` (`cmpb $0x0, (%rax); jne 18967`), rejected, exit 1.
  - Negative, overflow (`LONG_MAX`/`LONG_MIN`), or `> 4096` -> `cmp $0x1001, %r12; jae 18967`, rejected, exit 1.
  - `--reps 0` -> `test %r12, %r12; je 18967`, rejected, exit 1.
  - `--flush-mb > 128` -> `cmp $0x81, %r12; jae 18b93`, rejected with `(max 128)`, exit 1.
  - Unknown flag -> `BENCH_ARG_UNKNOWN`, exit 1.
  - `--help` prints usage and exits 0 before any HIP call.

### 3. Exact Lossless Math, Uniformization, `s_load` Bounds, Parity & Memory Audit

- **Branchless VALU E2M1 decode (`w1_e2m1_valu_bits`):**
  - Independent Python proof confirmed **16/16 nibbles** (`nib=0` and `nib=8` both map to `0x00000000` `+0.0f`; `nib=1/9` -> `±0.5f`; `nib=2..7, 10..15` -> `±{1, 1.5, 2, 3, 4, 6}` with zero bit-31 carry overflow since `0xBF000000 + (7 << 22) = 0xC0C00000`) and **4,096/4,096 `(nibble, scale)` pairs** match both v1 `w1_relu2_fused_spec.hpp` and the exact OCP MXFP4 spec bit for bit:
    - Fast path (`sc in 1..252`, 4,032 pairs): every weight is finite; includes 2 exact subnormals (`sc=1, nib in {1,9}` -> `±2^-127`), preserved without FTZ by `.kd` `denorm_f32=3` and `ieee_mode=1`.
    - Slow path (`sc in {0, 253, 254, 255}`, 64 pairs): gated by wave-uniform `!__any(w1_scale_bad(cur_sc))`. Two-step scale-0 (`2^-64 * 2^-63`), 12 overflow pairs (`sc in {253, 254}`) set `kErrNonFiniteCompute`, and 16 `sc=255` pairs return canonical `0x7FC00000` + `kErrScaleNaN`.
  - Compiled `gfx1151` ISA confirms exact lowering (`v_and_or_b32 ... 0.5`, `v_mul_lo_u32`, `v_lshl_add_u32`, `v_dual_cndmask_b32`, `v_mul_f32_e32`, `v_fmac_f32_e32` with SGPR `x` operand).
  - `__fdiv_rn` in `w1_tanh_f32` lowers to full IEEE-754 `v_div_scale_f32` + `v_rcp_f32` + Newton-Raphson + `v_div_fmas_f32` + `v_div_fixup_f32`.
- **`v_readfirstlane_b32` uniformization audit:**
  - Inspected all 6 occurrences in `w1_relu2_fused_v2_kernel` (`0x33E4`, `0x3648`, `0x36C4`, `0x3730`, `0x3758`, `0x8C6C`), all 6 in `w1_relu2_unfused_v2_kernel`, and both occurrences in `w1_bitmask_build_v2_kernel` (`0xE4AC`, `0xE668`). Every input is provably wave-uniform (`tasks - 1`, launch-error flag, `rcp(NG)`, `z_raw = task / NG`, `ng_raw = task - z_raw * NG`, ballot bit-0 error flag). Because `blockDim = (128,1,1)` and wave32 are enforced before task decomposition, `wave = threadIdx.x >> 5` is identical across all 32 lanes of every wave. Zero lane-divergent data ever enters `readfirstlane`.
- **`s_load_*` bounds & alignment audit:**
  - Inspected all 34 `s_load_*` instructions in `w1_relu2_fused_v2_kernel`, 28 in `w1_relu2_unfused_v2_kernel`, 7 in `w1_bitmask_build_v2_kernel`, and 4 in `w1_flush_kernel`.
  - Every non-kernarg `s_load` stays strictly inside validated bounds:
    - `s_load_b64` on `route->entries[z]`: `route` is 8-B aligned, `z < U <= 40`.
    - `s_load_b512` (`CT=1`, offsets `0x00` and `0x40`): reads `2 * 64 B = 128 B = 32 floats` per block `b < G = K/32` from `x + tok[0]*K + b*32`; `x` is 16-B aligned, `K % 32 == 0`, `tok[0] < M`, max index `K - 1`.
    - `s_load_b256` (`CT=2..4`, offset `null`): reads `32 B = 8 floats` per `wi in 0..3`; max index `block_k + 31 <= K - 1`.
    - `s_load_b128` (slow path, offset `null`): reads `16 B = 4 floats` per `half in 0..7`; max index `K - 1`.
    - `s_load_b32` on `force_e[ng]` (`eid < num_experts`, `ng < NG`) and `err_flag` (4-B aligned, cold CAS-OR loop on lane 0).
  - Weight prefetch is guarded by `if (b + 1u < G)` (`w1_relu2_fused_v2_gfx1151.hip:230`), preventing any out-of-bounds read past block `G - 1`.
- **Sweep parity & flush audit (`w1_relu2_fused_v2_bench.hip`):**
  - Sweep parity gate (`L757-760`): requires `diffs.ok() && fixture_ok && err_zero`, where `err_zero` explicitly enforces `diffs.err_oracle == 0u && diffs.err_unfused == 0u && diffs.err_fused == 0u`, and `diffs.ok()` enforces 0 bit-diffs across `mid`, `active_mask`, `force_mask`, unfused-vs-fused, W2 combined mask, `-0.0f` count, and error codes.
  - Special phase (`L949-954`): enforces exact `diffs.err_oracle == want_bits && diffs.err_unfused == want_bits && diffs.err_fused == want_bits` (`0x0E`).
  - Cache flush (`L676-685`, `L796`, `L843`): `flush_and_sync()` launches `w1_flush_kernel` (disassembly confirmed full read-accumulate-write loop intact, not optimized out) across the 64 MiB flush buffer and executes `hipDeviceSynchronize()` before EVERY timed AB/BA launch (alternating order per rep) and before EVERY standalone builder launch.
- **Explicit memory budget (verified in Python + compile-time `static_assert`):**
  - `--flush-mb 64`: GPU `131.6595 MiB` + Host worst-case bound `3.1119 MiB` = **`134.77 MiB`** (`134.74 MiB` actual at `--reps 10`). Leaves `~4.47 GiB` headroom on a `~4.6 GiB` `MemAvailable` node.
  - `--flush-mb 128` (hard CLI ceiling): GPU `195.6595 MiB` + Host bound `3.1119 MiB` = **`198.77 MiB`** (`< 200 MiB`).

### 4. CPU Host Verification (`test_w1_relu2_fused_v2.cpp`, pinned to CPU 2)

| Toolchain | Flags | Result | Key Metrics |
|---|---|---|---|
| GCC 16.2.1 | `-O3 -DNDEBUG -std=c++20 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wpedantic -Wshadow -Werror` | `ALL_TESTS_PASS` (exit 0) | `DECODE pairs=4096 mismatches=0 v1_*=0`, `max_ulp_double=1`, `hash_tanh=0x3f46d5d7f70ad7f2`, `hash_relu2=0x18c041085a4284cd` |
| Clang 23.1.8 | `-O3 -DNDEBUG -std=c++20 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wpedantic -Wshadow -Werror` | `ALL_TESTS_PASS` (exit 0) | Bit-identical hashes (`hash_tanh=0x3f46d5d7f70ad7f2`, `hash_relu2=0x18c041085a4284cd`), 0 warnings |
| Clang 23.1.8 ASan+UBSan | `-O2 -g -fsanitize=address,undefined -fno-sanitize-recover=all -std=c++20 -ffp-contract=off -fno-fast-math -Werror` | `ALL_TESTS_PASS` (exit 0) | Zero sanitizer findings, bit-identical hashes |

### 5. Red-Flag Scan Dispositions

Commands run on CPU 2 against all 4 source files (`w1_relu2_fused_v2_spec.hpp`, `w1_relu2_fused_v2_gfx1151.hip`, `w1_relu2_fused_v2_bench.hip`, `test_w1_relu2_fused_v2.cpp`):

- **`perf_redflag_scan.py`** (108 hits: 24 HIGH, 84 CHECK):
  - `DEBUG_BUILD` (4 HIGH: `bench.hip:29`, `gfx1151.hip:45`, `spec.hpp:47,167`): **False positive** (comments documenting `-ffp-contract=off -fno-fast-math`, which is required for lossless RN IEEE-754 parity; compiled binary uses `-O3 -DNDEBUG`).
  - `BLOCKING_COPY` (16 HIGH: `bench.hip:453,456,510-513,535,538,541,544,662,708,720,723,917,925`): **Justified** (host fixture upload and parity readback outside timed benchmark loops; zero copies inside timed kernels or timed reps).
  - `HOST_SYNC` (4 HIGH: `bench.hip:533,684,824,858`): **Justified** (cold-cache flush fence, parity barrier, and HIP event completion sync inside the microbenchmark harness; zero syncs in kernel/engine hot paths).
  - `ALLOC_IN_PATH` (20 CHECK: `bench.hip:164-204`): **Justified** (one-time startup `DeviceBuffers::alloc` and RAII teardown `release`, outside all loops).
  - `FP64_IN_KERNEL` (31 CHECK: `bench.hip:128..977`): **False positive** (host-only benchmark statistics `median_of`/`mean_of`/GB/s reporting in `.hip` TU; `audit_isa.py` proves 0 FP64 instructions in device code).
  - `LOGGING_IN_PATH` (27 CHECK: `test.cpp` 12, `bench.hip` 15): **Justified** (CLI/test/sweep stdout/stderr reporting outside timed loops).
  - `WAVE64` (3 CHECK: `bench.hip:31`, `gfx1151.hip:47,58`): **False positive** (flag `-mno-wavefrontsize64` and `#error` guard enforcing wave32).
  - `ATOMIC_OR_VOLATILE` (1 CHECK: `gfx1151.hip:73`): **Justified** (cold error-flag path only, gated by wave-uniform `__any(local_err != 0)` and executed by `lane == 0` alone).
  - `UNROLL_OFF` (2 CHECK: `gfx1151.hip:191,210`): **Justified** (`#pragma unroll 1` on `CT=2..4` word rotation and special-scale slow path holds VGPR count at 42 with 0 spills, while `CT=1` is fully unrolled).
- **`ml_redflag_scan.py`** (8 hits: 0 HIGH, 8 CHECK):
  - `NAN_MASK` (6 CHECK: `test.cpp:153,261,270,271,275,753`): **False positive** (unit-test assertions verifying NaN/Inf propagation, not NaN suppression).
  - `SEED` (2 CHECK: `bench.hip:717,923`): **Justified** (deterministic per-point fixture seeds; all 8 sweep points and 2 special points are printed in full).
- **`ops/check_privacy.py --files`**: 0 hits (exit 0).

---

## Findings

### Blocking
None.

### Should fix
None.

### Informational / Coverage Notes (Non-Blocking)
1. **Bench route active-token coverage (`w1_relu2_fused_v2_bench.hip:264-284`):** The two sweep shapes (`M=1, U=10` and `M=4, U=36`) execute `CT=1` and `CT=2` on GPU (matching the verified Flash TP-3 verify-window routing geometry). `CT=3` and `CT=4` are verified by `test_w1_relu2_fused_v2.cpp` on CPU and by gfx1151 ISA audit (`s_load_b256` bounds + rotation), not live-executed in the bench sweep.
2. **Standalone builder timing summary (`w1_relu2_fused_v2_bench.hip:841-871`):** `build_ms` reports the arithmetic mean across `reps` while the primary AB/BA arms report both median (`unfused_ms`, `fused_ms`) and mean (`unfused_mean`, `fused_mean`). Fine for diagnostic comparison against the median-based `saved_ms = u_med - f_med`.

---

## Safe Single-Node CLI Invocation (`framework-3`)

After confirming artifact SHA-256 on target (`6dee5ae7e8f3e0a7c93851229f1cdefd5ca07faea1b9ee3ef80657c551e6509d`), `MemAvailable >= 3.5 GiB`, and no concurrent GPU workload:

```bash
./w1_relu2_fused_v2_bench --reps 10 --warmup 2 --flush-mb 64
```

- Explicit peak GPU + host allocation: `134.77 MiB` (compiled hard ceiling `< 200 MiB` even at `--flush-mb 128`).
- Expected exit code: `0`, with `SWEEP_END parity_points=10 parity=PASS` and every `RESULT` line showing `mid_diffs=0/0 active_diffs=0/0 force_diffs=0/0 uf_f_diffs=0/0/0/0 mask_diffs=0 err_oracle=0 err_unfused=0 err_fused=0 verdict=PASS` plus both `SPECIAL` lines showing `err_oracle=0x0e err_unfused=0x0e err_fused=0x0e err_bits_ok=1 ... verdict=PASS`.
