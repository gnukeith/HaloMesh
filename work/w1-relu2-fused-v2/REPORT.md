# LD-DEC12 v2: Fused W1 + squared-ReLU + bitmask (gfx1151)

## Result

Built and host-verified `w1_relu2_fused_v2`, which removes the `ds_bpermute`
nibble-decode bottleneck measured in v1 (`83 GB/s` on the target gfx1151 node)
and replaces it with a pure branchless VALU E2M1 bit decode. No `ds_bpermute`,
no LDS, no warp-shuffle register table, no FP64, no spills, no scratch.

Offline `audit_isa.py -v gfx1151` on the linked binary reports:

```
VGPR SGPR LDS WMMA BPERMUTE BFI KERNEL
42 96 0 0 0 10 w1fused_v2::w1_relu2_fused_v2_kernel(...)
42 87 0 0 0 10 w1fused_v2::w1_relu2_unfused_v2_kernel(...)
22 32 0 0 0 0 w1fused_v2::w1_bitmask_build_v2_kernel(...)
6 9 0 0 0 0 (anonymous namespace)::w1_flush_kernel(unsigned int*, unsigned int)
... gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 4, 'images': 1, 'wmma': 0, 'bpermute': 0, 'bfi': 20}
```

Per containment rules, no `hipcc`, no `ssh/scp`, no GPU execution, and no
silicon timing were performed here. Silicon targets and modeled expectations
below are not measurements. The exact host and offline checks that were run are
listed in "Verification run here".

## Files

- `w1_relu2_fused_v2_spec.hpp`: v2 spec, identical lossless layout/route/tanh/
  relu2 contract, added `w1_e2m1_valu_bits` / `w1_e2m1_valu_f32` branchless VALU
  decode, and updated 1D dense-grid launch validators.
- `w1_relu2_fused_v2_gfx1151.hip`: v2 wave32 fused and unfused W1 kernels,
  standalone bitmask builder, ballot error reduction, scalar-x wave-uniform
  helpers, dense `(z, ng)` task packing, launch helpers.
- `w1_relu2_fused_v2_bench.hip`: cold-cache AB/BA parity and timing harness
  (same methodology as v1, plus empty-arg rejection, sweep `err == 0` gate, and
  exact host allocation bound).
- `test_w1_relu2_fused_v2.cpp`: GCC/Clang/Clang UBSan host suite, including
  exhaustive 4096/4096 compare against the v1 canonical decoder and a CPU
  emulation of the v2 fast-block iteration order.
- `REPORT.md`: this report.

## What changed from v1

### 1. Zero `ds_bpermute`: branchless VALU E2M1 decode

v1 used `w1_decode_e2m1_bits(lane & 15)` seeded per lane and looked up every
nibble with `ds_bpermute_b32`, producing 21 static shuffles per W1 kernel
(42 total across fused + unfused) and a `s_waitcnt lgkmcnt(0)` dependency after
each nibble lookup. v2 removes the table and the shuffle completely.

The hot decode is pure integer VALU (`w1_e2m1_valu_bits`):

```
m = nib & 7
base = 0x3F000000 + ((nib & 8) << 28)   // 0x3F000000 or 0xBF000000
a = m * base                            // m < 2: 0 -> +0, 1 -> +-0.5
b = (m << 22) + base                    // m >= 2: (252 + m) << 22 | sign
result = (m < 2) ? a : b
```

This is exactly the required mapping for all 16 nibbles:

- `m == 0`: `a = m * base = 0` for both nibble `0` and nibble `8`, so nibble
  `8` canonicalizes to `+0.0f` (`0x00000000`), matching
  `w1_relu2_fused_spec.hpp` and `relu2_w2_v2_spec.hpp` exactly.
- `m == 1`: `a = base` gives `+0.5f` (`0x3F000000`) or `-0.5f` (`0xBF000000`).
- `m >= 2`: `b = (252 + m) << 22` plus sign bit gives
  `1.0, 1.5, 2.0, 3.0, 4.0, 6.0` with exact IEEE-754 FP32 bit patterns.
- The mask-select form lowers on gfx1151 to `v_cmp_lt_u32` + `v_cndmask_b32`
  and `v_and_or_b32` for the base constant composition. It does not emit
  divergent exec-mask branches in the fast path.

The fast path then applies the same exact RN weight scale multiply
(`__fmul_rn` by `2^(sc-127)`) and strict ascending-k `__fmaf_rn` chain as v1.
Scales `0` and `253..255` still route the whole wave block through the exact
`w1_weight_bits` slow path.

### 2. Zero shuffles in error reduction

`wave32_or_reduce` in v1 used five `__shfl_xor` calls (`ds_bpermute`). v2 uses
`wave32_or_reduce_err`, an error-path-only OR reduction over the 8 defined
error bits using `__ballot_sync` (v_cmp + scalar mask ops). The normal path
skips it via `__any(local_err != 0)`, so there is still zero hot-path atomic
or shuffle traffic.

### 3. Loop structure, scalar x loads, and occupancy

- CT=1 fast path: fully unrolled over the four 32-bit weight words (all 32
  nibbles per block). LLVM merges the 32 uniform x float loads into two
  scalar `s_load_b512` instructions into SGPRs, and the FMAs consume SGPR
  operands (`v_fmac_f32 v, s, v`). Per block: 270 vector instructions for 32
  weights (8.44 vector issue slots per weight including scale multiply and
  FMA), 23 VOPD dual-issue bundles, zero `saveexec` slow-path code in the hot
  loop. This is down from v1's shuffle-serialized 4-nibble inner loop.
- CT=2..4 fast paths: one 32-bit weight word (8 nibbles) per iteration with a
  register rotation and no word-select cndmask chain. CT=2 uses two scalar
  `s_load_b256` loads per iteration; CT=3 four-token paths use three, CT=4
  four. All stay at `VGPR <= 42`.
- The next block's 16 B `uint4` weight tile and scale byte remain software
  prefetched one block ahead (`global_load_b128` + `global_load_u8`), unchanged
  from v1, and the fast-block compute fully hides the prefetch latency.
- Weight loads remain 512 B coalesced per wave per block; scales remain 32 B
  coalesced per wave per block.
- **Dense 1D task packing.** v2 launches `grid = (ceil(U * NG / 4), 1, 1)`
  instead of `(ceil(NG / 4), U, 1)`. For `U=36, NG=75` this is 675 blocks
  instead of 684 (no wasted wave per route entry; `2700 / 4 = 675` exact), and
  the block-count remainder across 40 CUs is 35 instead of 4 (tail imbalance
  drops from roughly 5% to under 1%). For `U=10, NG=75` this is 188 blocks
  (750 tasks, 2 idle waves in the last block). `z = task / NG` and
  `ng = task % NG` are converted with `__builtin_amdgcn_readfirstlane`; route
  entry/token/row values are also wave-uniformized so the compiler keeps x
  addresses and loads on the scalar path instead of per-lane vectors.
- Validators changed for the dense grid (`grid_y == 1`, dense `grid_x` bound);
  host negative controls cover `grid_y=2`, under-provisioned `grid_x`, and the
  `U=5` valid grid.

### 4. Required benchmark nits fixed

- Empty-string CLI values (`--reps ""`, `--warmup ""`, `--flush-mb ""`) are now
  rejected via `end == val` before `strtol` parsing. Verified with a mock host
  build: all three return `BENCH_ARG_BAD`, exit 1.
- Sweep parity now asserts `err_oracle == 0 && err_unfused == 0 &&
  err_fused == 0` in `parity_ok` (in addition to the existing oracle/unfused/
  fused equality checks).
- Special phase now requires the exact expected error bits `0x0e`
  (`kErrScaleNaN | kErrNonFiniteInput | kErrNonFiniteCompute`) for oracle,
  unfused, and fused.
- `kHostBound` now accounts for all live host vectors, including the ids vector
  and both timing vectors at the maximum `--reps 4096`. See memory budget.

## Exactness contract (unchanged outputs, new decoder)

- E2M1/UE8M0 decode is bit-identical to v1 and `relu2_w2_v2_spec.hpp`:
  exhaustive `256 scales x 16 nibbles = 4096` pairs pass against `v1ref`
  `w1_weight_bits`, `w1_weight_fast_bits`, and `w1_decode_e2m1_bits`, including
  scales `0`, `253`, `254`, `255`, `nibble 8 -> +0`, and all 4,096 fast
  valuations (`w1_e2m1_valu_f32(nib) * 2^(sc-127)`). `v1_vs_v2` direct header
  comparison also reports 0 mismatches across 4,096 pairs.
- Accumulation order is strict ascending k, one FMA per weight per active token,
  matching the unfused kernel and host reference bit for bit.
- `w1_tanh_f32` / `w1_relu2_f32` are byte-for-byte unchanged from v1
  (`hash_tanh=0x3f46d5d7f70ad7f2`, `hash_relu2=0x18c041085a4284cd`).
- Masks: `active_mask | force_mask` equals the standalone W2 v2
  `bitmask_build` mask contract; special scale/NaN/Inf/-0 fixtures produce
  `err=0x0e` and zero mid/mask diffs on host reference.
- Error bit reduction is algebraically identical to v1's shuffle OR-reduce.

## Host verification run here

All CPU work was pinned with `nice -n 19 ionice -c 3 taskset -c 2`.

Commands:

```bash
COMMON="-std=c++20 -Wall -Wextra -Wpedantic -Wshadow -Werror -ffp-contract=off -fno-fast-math"
CLANG_IEEE="-fdenormal-fp-math=ieee"
g++ -O2 $COMMON test_w1_relu2_fused_v2.cpp -o test_gcc && ./test_gcc
clang++ -O2 $COMMON $CLANG_IEEE test_w1_relu2_fused_v2.cpp -o test_clang && ./test_clang
clang++ -O1 -g $COMMON $CLANG_IEEE -fsanitize=undefined \
  -fno-sanitize-recover=all -fno-omit-frame-pointer \
  test_w1_relu2_fused_v2.cpp -o test_ubsan && ./test_ubsan
```

GCC 16.2.1, Clang 23.1.8, and Clang UBSan logs are byte-identical
(`cmp` passed for both pairs):

```
DECODE pairs=4096 mismatches=0 special_scale_flags_ok=1 v1_weight_mismatches=0 v1_fast_mismatches=0 v1_nibble_mismatches=0
ACTIVATION specials_ok=1 max_ulp_double=1 max_ulp_libm=1 neg_zero=0 hash_tanh=0x3f46d5d7f70ad7f2 hash_relu2=0x18c041085a4284cd
PACK small_mismatches=0 flash_mismatches=0 flash_bytes=1958400
SMALL N=128 K=128 U=12 mid_elems=5120 C1to4_mismatch=0 ref_dense_mismatch=0 w2_mask_mismatch=0 err=0
NEGATIVE_CONTROLS ok
SPECIAL_SCALES err=0x0e scale_nan=1 input_nf=1 compute_nf=1 mid_nan=1 mid_zero=1 no_negzero=1 mask_mismatch=0
FAST_PATH_EMULATION N=64 K=64 C=4 mismatches=0
FULL M=1 U=10 N=2400 K=1536 s=0.85 rows=10 active_bits=3600 mask_mismatch=0 err=0
FULL M=4 U=36 N=2400 K=1536 s=0.85 rows=40 active_bits=12960 mask_mismatch=0 err=0
ALL_TESTS_PASS
```

Additional direct v1 header check (temporary file removed):

```
V1_VS_V2 pairs=4096 weight_mismatches=0 fast_mismatches=0 nibble_mismatches=0 valu127_mismatches=0
```

Mock HIP syntax checks (host and device passes, `-Wall -Wextra -Wpedantic
-Wshadow -Werror`) pass for kernel and bench:

```
MOCK_HIP_SYNTAX_PASS host device kernel bench
```

Mock host CLI checks (parse exits before any HIP call):

| argv | result |
|---|---|
| `--help` | usage, rc 0 |
| `--reps 0`, `--reps -1`, `--reps 4097`, `--reps abc`, `--reps ""` | `BENCH_ARG_BAD`, rc 1 |
| `--warmup ""`, `--flush-mb ""` | `BENCH_ARG_BAD`, rc 1 |
| `--flush-mb 129`, `--flush-mb 128x` | `BENCH_ARG_BAD`, rc 1 |
| `--bogus 5` | `BENCH_ARG_UNKNOWN`, rc 1 |

## Offline clang ISA verification

Built offline without `hipcc` or a GPU using ROCm clang 22.0.0.rocm:

```bash
/usr/lib64/rocm/llvm/bin/clang++ -O3 -DNDEBUG -std=c++20 \
  -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math \
  -fno-gpu-flush-denormals-to-zero -Xclang -fdenormal-fp-math-f32=ieee \
  -mno-wavefrontsize64 --rocm-path=/usr --offload-arch=gfx1151 -I. \
  --hip-link w1_relu2_fused_v2_bench.hip -L/usr/lib64 -lamdhip64 \
  -o w1_relu2_fused_v2_bench
```

then `audit_isa.py -v gfx1151 w1_relu2_fused_v2_bench` (llvm-readelf,
llvm-objdump, llvm-cxxfilt on PATH from `/usr/lib64/rocm/llvm/bin`). Results:

| Kernel | VGPR | SGPR | LDS | WMMA | BPERMUTE | BFI |
|---|---:|---:|---:|---:|---:|---:|
| `w1fused_v2::w1_relu2_fused_v2_kernel` | 42 | 96 | 0 | 0 | **0** | 10 |
| `w1fused_v2::w1_relu2_unfused_v2_kernel` | 42 | 87 | 0 | 0 | **0** | 10 |
| `w1fused_v2::w1_bitmask_build_v2_kernel` | 22 | 32 | 0 | 0 | **0** | 0 |
| `w1_flush_kernel` | 6 | 9 | 0 | 0 | 0 | 0 |

Comparison with v1 (offline audit log):

| Kernel | v1 VGPR | v2 VGPR | v1 SGPR | v2 SGPR | v1 BPERMUTE | v2 BPERMUTE |
|---|---:|---:|---:|---:|---:|---:|
| fused W1 | 63 | **42** | 66 | 96 | 21 | **0** |
| unfused W1 | 62 | **42** | 54 | 87 | 21 | **0** |
| builder | 22 | 22 | 32 | 32 | 0 | 0 |
| flush | 6 | 6 | 9 | 9 | 0 | 0 |
| total | | | | | 42 | **0** |

Device metadata in the offline assembly confirms for all 4 kernels:
`.amdhsa_wavefront_size32 1`, `.amdhsa_float_denorm_mode_32 3`,
`.amdhsa_ieee_mode 1`, `.amdhsa_private_segment_fixed_size 0`,
`.amdhsa_group_segment_fixed_size 0`, `.amdhsa_uses_dynamic_stack 0`,
zero `vgpr_spill_count`, zero `sgpr_spill_count`, zero `scratch_`, zero
`f64`, zero `ds_read/ds_write`, zero `ds_bpermute`, zero `v_wmma`.
Source scan finds zero `__shfl`, `__shfl_xor`, or `ds_bpermute` calls in v2
code (only documentation comments mention the old path).

### Occupancy and performance model (modeled, not measured)

- gfx1151 has 40 CUs, 80 SIMD32, 16 wave slots/SIMD, 1536 VGPRs/SIMD,
  wave32 VGPR allocation granule 24, and SGPR is not occupancy-limiting on
  RDNA (fixed block per wave; max SGPR 102). VGPR 42 rounds to 48, giving
  `1536 / 48 = 32 >= 16` waves/SIMD, so the fused kernel reaches full 16
  waves/SIMD occupancy. SGPR 96 is below the 102 hardware limit with zero
  spills.
- v1 fused kernel's 21 shuffle lookups with per-nibble `s_waitcnt lgkmcnt(0)`
  serialized the inner loop and capped it at `80-83 GB/s` at `M=4,U=36`
  (`0.85 ms`, `33.5%` of the measured `243.60 GB/s` LPDDR5X ceiling). v2's
  hot CT=1 block has 270 vector instructions for 32 nibbles (including scale
  multiply and FMA), 23 VOPD duals, 2 scalar `s_load_b512` x loads, and zero
  shuffle waitcnts. Weight prefetch remains one block ahead and is fully
  covered by the roughly 335-instruction block body.
- DRAM floors at `243.60 GB/s`: `70,502,400 B / 243.60 GB/s = 0.289 ms` for
  `M=4,U=36`; `19,584,000 B / 243.60 GB/s = 0.0804 ms` for `M=1,U=10`.
  Issue-time estimate at 80 SIMD32 x ~2.4 GHz is roughly 0.25 ms for the
  `M=4,U=36` sweep (dominated by 2,400 CT=1 waves and 300 CT=2 waves) and
  roughly 0.07 ms for `M=1,U=10` (750 CT=1 waves), so both points are
  expected to be memory-bound rather than shuffle-bound.
-  Expected target range (to be confirmed by the silicon run, not measured
  here): `M=4,U=36` fused `>= 180-210 GB/s` (`<= 0.39 ms`), `M=1,U=10` fused
  `>= 150 GB/s` (`<= 0.13 ms`), with a genuine net fusion saving
  (`fused_ms < unfused_ms`, and therefore `fused_ms < unfused_ms + build_ms`,
  on every sweep point) from removing the separate builder pass.

## Peak memory budget

Compile-time `static_assert(kGpuTotalMax + kHostBound < 200 MiB)` remains in
force. Worst case is `--flush-mb 128`.

| GPU allocation (flush 128) | Bytes |
|---|---:|
| 36 experts x 1,843,200 nibbles | 66,355,200 |
| 36 experts x 115,200 scales | 4,147,200 |
| x (`4 * 1536 * 4`) | 24,576 |
| mid (`40 * 2400 * 4`) | 384,000 |
| static force (`36 * 75 * 4`) | 10,800 |
| active_mask + force_mask (`2 * 40 * 75 * 4`) | 24,000 |
| route + err + alignment slack | 336 |
| flush buffer (`128 MiB`) | 134,217,728 |
| **GPU total max** | **205,163,840 (195.659 MiB)** |

| Host live bound | Bytes |
|---|---:|
| packed expert (nibbles + scales) | 1,958,400 |
| 3 mid vectors (oracle, readback, unfused snapshot) | 1,152,000 |
| 7 mask vectors (active/force x oracle/read/unfused + W2 ref) | 84,000 |
| static force upload copy | 10,800 |
| x | 24,576 |
| route table | 320 |
| ids vector (`40 * 4`) | 160 |
| timing vectors (`2 * 4096 * 4`) | 32,768 |
| allocator slack | 64 |
| **Host bound** | **3,263,088 (3.112 MiB)** |

Total worst case at `--flush-mb 128`: **208,426,928 B = 198.771 MiB**,
1.229 MiB under the 200 MiB cap. At default `--flush-mb 64`:
**141,318,064 B = 134.771 MiB** total.

Note: v1's `kHostBound` omitted the two timing vectors at `--reps 4096`
(the `+28 KiB` nit); v2 counts them explicitly and still stays under 200 MiB.

## Target build and run commands

Build on the dev build host (never on a compute node), exact flags required:

```bash
hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off \
  -fno-fast-math -fno-gpu-flush-denormals-to-zero \
  -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
  --offload-arch=gfx1151 -I. -o w1_relu2_fused_v2_bench \
  w1_relu2_fused_v2_bench.hip
```

Run on the isolated target node (default 64 MiB flush; do not raise to 128
on a node with a live worker):

```bash
./w1_relu2_fused_v2_bench --reps 10 --warmup 2 --flush-mb 64
```

Expected acceptance output: 8 `RESULT` lines (`M=4 U=36` then `M=1 U=10`, `s`
in `0.00/0.70/0.85/0.90`) with `mid_diffs=0/0 active_diffs=0/0
force_diffs=0/0 uf_f_diffs=0/0/0/0 mask_diffs=0 err_oracle=0 err_unfused=0
err_fused=0 verdict=PASS`, 2 `SPECIAL` lines with `err_oracle=0x0e
err_unfused=0x0e err_fused=0x0e err_bits_ok=1 ... verdict=PASS`, and
`SWEEP_END parity_points=10 parity=PASS size_budget_gpu_mib=195.66
size_budget_host_mib=3.11 size_budget_total_mib=198.77`, exit code 0.

## Trade-offs and limitations

- No `hipcc` link or silicon run here (containment rule). The offline ROCm
  clang HIP link and `audit_isa.py` verify wave32, register counts, zero
  spills/scratch/LDS/FP64, zero `ds_bpermute`, and metadata modes; they do not
  prove wall-clock speed or real-device parity. The silicon parity/timing run
  above is still required.
- Scalar x loads rely on the route entry and `(z, ng)` task index being
  wave-uniform by contract; `readfirstlane` is applied only to values
  constructed identically across all 32 lanes (task division/remainder, active
  token/row indices, expert id). If a future caller ever supplies a
  lane-divergent route contract, those reads would need to move back to
  per-lane vector loads.
- VGPR 42 is under the ideal 48 target; SGPR is 96 (fits hardware max 102,
  zero spills and not occupancy-limiting on RDNA). Any kernel edit must rerun
  the offline ISA audit because SGPR headroom is 6 registers.
- Maximum-scale test coverage uses the exact slow path for scales `0` and
  `253..255`; the hot VALU path is proven bit-identical to v1 for all 4,096
  `(nibble, scale)` pairs on host, and the fast-block order is emulated on
  host with zero mismatches.
- Weight loads remain plain aligned `global_load_b128` (no cache hint change
  from v1). Nontemporal hints are a possible follow-up if silicon shows L1/L2
  interference with x reuse, but they were not added without a measurement.
