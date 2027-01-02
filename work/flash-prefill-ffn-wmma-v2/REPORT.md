# LD-DEC21/LD-DEC24: Cold-Prefill FFN (W1 -> relu^2 -> W2) with Exact Zero-K-Tile Skipping (gfx1151, Track 3, v2)

## v2 (LD-DEC24) summary: real silicon result + honest gfx1151 BF16 WMMA FTZ

Real `framework-3` run (`--reps 10 --warmup 2 --flush-mb 64`, log in
`hw-runs/flash_prefill_ffn_bench/run.log`):

- `8/8 EXACT PASS` (`h_a_diffs=0 h_b_diffs=0 mask_diffs=0 y_a_ref_diffs=0
  y_b_ref_diffs=0 y_ab_diffs=0`, `h_pre_zero=0 h_pre_sat=0 w2_finite=1`).
- `56/56 RESULT PASS` (`y_ab_diffs=0 mask_diffs=0`, speedup `1.36x..4.79x`,
  best `37.54 TF` on `routed_expert M=256 struct75`, `b_gemm_ref_pct=101.7`).
- `SPECIAL_H`/`SPECIAL_Y` Arm A == Arm B bit-exact (`h_ab_diffs=0`,
  `y_ab_diffs=0`, `mask_diffs=0`, `nan_bad=0`, `guard_nan_bad=0`,
  `finite_bad=0`), but `sub_bad=M` and `subnormal_ratio_bad=M` tripped because
  real `gfx1151` `v_wmma_f32_16x16x16_bf16` unconditionally flushes BF16
  subnormal input operands (`0x0020`/`0x0040` from sc=0/1 nib 0x11) to
  `0x0000` even with `.kd` `denorm32=3 denorm16_64=3`. Both arms returned
  `0x0000` for those rows; the old non-zero check was a false fail.

v2 keeps every parity/NaN gate strict and changes only the fixture/check
semantics plus the 3 `LN-REV-MICRO17` low hardening notes:

1. **SPECIAL_H** (`fill_special_w1_h`): rows 0,1 stay sc=0/1 nib `0x11`
   (slow `0x0020`/`0x0040` subnormal) and are now an explicit Arm A==B
   bit-exact + `hw_wmma_bf16_ftz` observation (`sub_bad` fails only on mixed
   / non-normal-nonzero outcomes; `hw_wmma_bf16_ftz=1` when all rows are
   `0x0000`). New rows 5,6 are sc=0/1 nib `0x77` isolated (slow `0x0140` =
   `6*2^-127 = 3*2^-126` NORMAL BF16, `0x01C0` = `6*2^-126` NORMAL BF16);
   `norm_bad` requires every row's H[5], H[6] nonzero NORMAL BF16 and
   distinct. Row 4 sc=255 -> `0x7FC0` NaN unchanged.
2. **SPECIAL_Y** (`fill_special_w2_guard`): W2 rows 0,1 switch to sc=0/1 nib
   `0x77` (`0x0140`/`0x01C0` NORMAL, exact 2x) so `subnormal_ratio_bad`
   requires Y[:,0] nonzero NORMAL FP32 and Y[:,1] == 2*Y[:,0] bit-exact
   through real WMMA. New rows 7,8 are sc=0/1 nib `0x11` subnormal
   obs (either both `+0.0` bits `0x00000000` -> `hw_wmma_bf16_ftz=1`, or
   nonzero normal 2x). Guard rows 16..63 sc=255/254/253 NaN unchanged.
3. Exact BF16/FP32 bits verified: slow `0x77` sc0=`0x0140` sc1=`0x01C0`
   (fast exponent-add coincidentally equal); slow `0x11` sc0=`0x0020`
   sc1=`0x0040` vs buggy fast `0xFF80`/`0x0000` (base `0x3F00` in LUT;
   wrapping `(sc-127)<<7` add gives `0xFF80` / `0x0000`). With BF16-normal
   `X=16.0` (`0x4180`), K=32: slow dot bits `0x05c00000`/`0x06400000`
   (`0x77`) and `0x04000000`/`0x04800000` (`0x11`), all normal 2x; buggy
   fast `0x11` gives `-Inf`/`+0`.
4. Hardening notes folded:
   - `parse_u32_strict`: `if (d > hi || v > (hi - d) / 10u) return false;`
     (`hi<9` no unsigned wrap; test `parse_u32_strict("4294967296",0,0,out)
     == false`).
   - `w1_fused_launch_error`: requires `mask_bytes >= (needed + 3) & ~3`
     (32-bit `atomicOr` 4-byte word); unit tests 4 B ok, 3 B / unrounded 2 B
     rejected.
   - Bench poison bytes distinct: `w_bf16=0xFF`, `h_bf16=0xAA` Arm A /
     `0x66` Arm B, `tile_nz=0xFF`, `y_a=0x55`, `arm_b_y=0x33`.
   - `audit_isa.py` VGPR typo fixed (`relu2_bf16_act` = `18`).
5. `flash_prefill_ffn_gfx1151.hip` is **byte-identical to v1**
   (`sha256 f26f44763ebebf024fe21ba407b36fdb4535c53549cbbfd3130ba76204722277`);
   zero kernel changes were needed.

## Result

Two `gfx1151` wave32 prefill FFN implementations on the proven LD-DEC20
64x64 CTA / 4-wave tiling (64 M rows x 16 N columns per wave, 4 M-blocks of
16 rows, 1 KiB packed-BF16 LDS LUT, half-split B exchange, ascending-K WMMA):

- **Arm A (unfused baseline, 5 kernels per FFN):**
  `dequant(W1) -> bf16_wmma_gemm(X, W1) -> relu2_bf16_act`
  then `dequant(W2) -> bf16_wmma_gemm(H_bf16, W2)`.
- **Arm B (2 kernels per FFN):**
  1. `mxfp4_w1_relu2_bf16_tilemask_kernel`: native MXFP4 W1 nibbles +
     E8M0 scales, 1 KiB packed-BF16 LDS LUT + exact 16-bit exponent add,
     `v_wmma_f32_16x16x16_bf16`, register `relu2_f32`, BF16 RNE output
     `H_bf16[M, N_mid]`, plus an exact packed `tile_nz` bitmask (1 bit per
     16x16 H tile, 944 bytes max required at M=256, N_mid=7552; 4 KiB
     allocation bound).
  2. `mxfp4_w2_wmma_skip_kernel`: MXFP4 W2 WMMA that skips every 64x32 CTA
     block whose `tile_nz` byte is 0 (all 64 rows x 32 K of `H_bf16` are
     exactly `+0.0`): no A staging, no barrier, no W2 nibble/scale load, no
     decode, no WMMA. `w2_finite` guards the skip: if any W2 scale byte is
     >= 253 (possible Inf/NaN weight), skipping is disabled and the standard
     ascending-K path executes every block with true `+0.0` A tiles,
     preserving `0*Inf = 0*NaN = NaN` bit-exactly.

Corrections and findings folded in or discovered:

- The guard must cover **sc >= 253**, not only sc = 255. sc = 253/254 decode
  to finite values for small nibbles, but nibble 6/7 overflow FP32/BF16 to
  Inf, and `0*Inf = NaN` vanishes if the tile is skipped.
- The fast 16-bit exponent add is exact for sc in [2, 252] only. For the
  sc = 0/1 subnormal test, nibble 7 (6.0) coincidentally matches the slow
  path under the wrapping 16-bit add; nibble 1 (0.5) does not. Fixtures use
  nibble `0x11` for isolated sc = 0/1 rows so a wrong fast path is
  detectable (`CAL_SPECIAL`: slow H `0x02a1`/`0x03a1` vs fast `0x0000`).
- Conditional per-16x16-tile WMMA skipping inside an active K32 block made
  LLVM emit accumulator phi copies: measured **242 VGPR**. Rejected. The
  kernel skips at the exact 64x32 CTA-block granularity (mask byte == 0),
  which is the granularity at which the shared B fragment is loaded, and
  keeps an unconditional single WMMA path: **88 VGPR**.
- `tile_nz` bit position uses `word = idx >> 3`, `shift = (idx & 7) * 4`
  with `idx = m64_group * (N_mid/16) + k16_tile`. The byte view used by
  Stage 2 (`bytes[m64_group * (N_mid/32) + b]`) is proven equivalent in the
  host test for every nibble.

## Files

| File | Purpose |
|---|---|
| `flash_prefill_ffn_spec.hpp` | FFN contract, mask layout, memory `static_assert`s, MXFP4 decode, `relu2_f32`/BF16 RNE, launch validators, CPU WMMA simulators for Stage 1/2, deterministic EXACT/SPECIAL/TIMING fixtures, host helpers |
| `flash_prefill_ffn_gfx1151.hip` | 6 kernels (`dequant`, `bf16_wmma_gemm`, `relu2_bf16_act`, `mxfp4_w1_relu2_bf16_tilemask`, `mxfp4_w2_wmma_skip`, launcher helpers) |
| `flash_prefill_ffn_bench.hip` | CLI parser, `MemTracker`/`HostBuf`/`DevBuf`, flush kernel, EXACT/SPECIAL_H/SPECIAL_Y/TIMING parity and AB/BA benchmark sweep (8 shapes x 7 sparsity modes) |
| `test_flash_prefill_ffn.cpp` | CPU-only host verification suite (decode, BF16 RNE, relu2, mask layout, full pipeline simulators, specials, negative controls, fixture calibration, validators, memory bounds) |
| `REPORT.md` | This report |

## Fixtures and sparsity sweep

Shapes (all 8 timed; `M` x `Kin -> Nmid -> Nout`):

- `routed_expert`: `M in {64,128,160,256}`, `1536 -> 7168 -> 1536`.
- `dense_tp3`: `M in {64,128,160,256}`, `5632 -> 7552 -> 5632`.

Parity phases before timing, per shape, with `w_bf16`, `h_bf16`, `tile_nz`
and outputs poisoned with distinct bytes (`w_bf16` 0xFF, `h_bf16` 0xAA Arm A /
0x66 Arm B, `tile_nz` 0xFF, `y_a` 0x55, `arm_b_y` 0x33) before each arm:

1. **EXACT** (nonnegative exact-arithmetic two-layer fixture):
   - W1: X in {0, 0.25, 0.5, 0.75, 1.0}; nibbles 0..7; scales
     `{119..124}` for K <= 2048 and `{117..122}` (shifted down 2) for
     K > 2048. Verified full-shape CPU statistics on all 8 shapes:
     `h_pre_zero=0`, `h_pre_sat=0`, `h_pre_active = M*N_mid` (100% active
     tanh branch). Sample pre-activation range: 45.81 .. 95.04.
   - W2: scales all 127; nibbles in {0,1,2,3,4,6} (half-integer weights
     <= 4). H_bf16 from W1 is integer 251..256 (BF16 ULP 1 in [128,256]);
     worst-case W2 sum `7552*256*4 = 7.73e6`, units of 0.5 = 15.47e6 < 2^24,
     so every product and partial sum is exact in FP32.
   - CPU two-layer reference vs Arm A vs Arm B bit-exact on `H_bf16` and `Y`,
     device `tile_nz` vs CPU mask bit-exact; gate also requires 0 zero /
     0 saturated pre-activations.
2. **SPECIAL_H** (W1 specials incl. sc=255):
   - X positive ~2^61..2^63 so isolated sc=0/1 rows survive `relu^2` to
     normal BF16 values. Forced W1 rows at b=0: n=0 sc=0, n=1 sc=1 nibble
     `0x11` isolated (subnormal weights `0x0020`/`0x0040`: Arm A==B
     bit-exact + HW-FTZ observation), n=2..4 sc=253/254/255 nibble `0x77`,
     n=5 sc=0, n=6 sc=1 nibble `0x77` isolated (normal weights
     `0x0140`/`0x01C0`). Nibbles 0x88/0x80/0x08/0x00 on row 7 b=0. Checks:
     Arm A vs Arm B `H_bf16` and mask bit-exact; rows 0,1 both `0x0000`
     (`hw_wmma_bf16_ftz=1`) or nonzero normal distinct; rows 5,6 nonzero
     normal BF16 distinct; sc=255 H == canonical `0x7FC0`.
3. **SPECIAL_Y** (finite W1, W2 specials + NaN/Inf guard):
   - W1 clean: scales 0..170 (max weight * X * K < 2^116, no overflow),
     forced rows n=0 sc=0, n=1 sc=1 (nibble `0x11`), n=2 sc=140
     (nibble `0x77`) positive finite -> H[:,2]=256 guarantees block 0 contains
     256; last 32 W1 rows all nibble `0xFF` scale 120 with positive X ->
     H last K32 block exactly +0.0.
   - W2: forced rows n=0,1 b=0 scales {0,1} nibble `0x77` isolated (normal
     `0x0140`/`0x01C0`, Y nonzero normal 2x ratio); n=2..4 scales
     {253,254,255} nibble `0x77`; rows 5,6 canonical +0 `0x88`; rows 7,8
     scales {0,1} nibble `0x11` isolated (subnormal HW-FTZ observation);
     guard rows 16..31, 32..47, 48..63 at last K32 block scales 255, 254,
     253 with nibble `0x77`; rows 0..15 last block scale 120.
   - `w2_finite=0`, so Arm B disables skipping and executes the standard
     path. Checks: Arm A vs Arm B `Y` bit-exact, mask vs H exact, last mask
     byte 0 for all groups, cols 16..63 NaN for all rows (0 wrong),
     cols 0,1,5..15 finite; cols 0,1 normal nonzero with `Y[:,1] ==
     2*Y[:,0]` bit-exact; cols 7,8 either both `0x00000000`
     (`hw_wmma_bf16_ftz=1`) or normal nonzero 2x.
4. **TIMING** (7 modes, each checked Arm A vs Arm B bit-exact and mask vs H
   exact before AB/BA timing with 64 MiB flush before every launch):

| Mode | Construction | Zero 16x16 tiles / zero K32 blocks (N_mid=7552) |
|---|---|---|
| `dense` | X positive {0.5,1.0}, W1 positive nibbles 1..7, scales sc=122 (K<=2048) / 120 (K>2048); pre-acc 82.2..98.9 -> 100% active tanh branch | 0% / 0% |
| `unif85` | X positive; W1 nonzero nibbles 1..7, sign negative with threshold q(K,0.85); scales sc=125 / 124. Measured zero dots: 84.5% (K=1536), 85.9% (K=5632) | ~0% / ~0% |
| `unif90` | Same with target 0.90. Measured: 90.0% / 90.4% | ~0% / ~0% |
| `unif95` | Same with target 0.95. Measured: 95.3% / 95.0% | ~0% / ~0% |
| `struct50` | K32-aligned dead neuron blocks `((b*5+3)&7)<4`: dead rows negative, active rows positive | 50.42% (119/236) / 50.42% |
| `struct75` | Same with `<6` | 75.42% (178/236) / 75.42% |
| `struct75_k16` | Independent dead k16 column tiles `((t*5+3)&7)<6`: 75.0% (354/472) dead tiles; mask bytes 0x0F/0xF0 in 25%+25% blocks, 0 in 50% | 75.00% / 50.00% (118/236) |

Uniform sparsity is element-wise independent (16x16 all-zero probability
`s^256 ~ 0`), so those modes prove Arm B does not regress when 0% of tiles
skip. Structured modes are column-correlated across all M rows (dead neuron
groups), which is what makes whole 64x32 CTA blocks skippable. `struct50`
and `struct75` are K32-block aligned; `struct75_k16` is independent per
k16 tile and shows the extra value of a byte-granular vs nibble-granular
skip. The bench prints the realized `h_zero_pct`, `h_eq256_pct`,
`zero_tile_pct`, `skip_k32_pct` from GPU readback for every shape and mode,
so realized behavior is reported, not assumed.

## Offline ROCm Clang 22 ISA audit (no hipcc, no GPU)

Build used:

```bash
/usr/lib64/rocm/llvm/bin/clang++ -O3 -DNDEBUG -std=c++20 \
  -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math \
  -fno-gpu-flush-denormals-to-zero -Xclang -fdenormal-fp-math-f32=ieee \
  -mno-wavefrontsize64 --rocm-path=/usr --offload-arch=gfx1151 -I. \
  --hip-link flash_prefill_ffn_bench.hip -L/usr/lib64 -lamdhip64 \
  -o flash_prefill_ffn_bench
```

`audit_isa.py` (HaloMesh repo script, read-only) output:

```text
VGPR SGPR LDS WMMA BPERMUTE BFI KERNEL
27 14 0 0 0 0 flashprefill::dequant_mxfp4_to_bf16_kernel(...)
90 16 8192 8 0 0 flashprefill::bf16_wmma_gemm_kernel(...)
18 9 0 0 0 0 flashprefill::relu2_bf16_act_kernel(...)
89 24 9216 8 0 0 flashprefill::mxfp4_w1_relu2_bf16_tilemask_kernel(...)
88 25 9216 8 0 0 flashprefill::mxfp4_w2_wmma_skip_kernel(...)
7 14 1024 0 0 0 (anonymous namespace)::bench_flush_kernel(...)
flash_prefill_ffn_bench gfx1151 wave32, zero spills, scratch and FP64
{'kernels': 6, 'images': 1, 'wmma': 24, 'bpermute': 0, 'bfi': 0}
```

Static instruction/opcode counts from `llvm-objdump -d --mcpu=gfx1151`:

| Kernel | Instr | WMMA | `s_barrier` | LUT `ds_load_b32` | `ds_load_b128` | `ds_store_b128` | `v_permlanex16` | `v_pk_add_u16` | `v_cmp_ne_u16` | `v_cndmask_b16` | `global_atomic_or_b32` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dequant_mxfp4_to_bf16` | 439 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 8 | 8 | 0 |
| `bf16_wmma_gemm` (Arm A) | 685 | 8 | 1 | 0 | 16 | 2 | 16 | 0 | 0 | 0 | 0 |
| `relu2_bf16_act` | 1288 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `mxfp4_w1_relu2_bf16_tilemask` | 6435 | 8 | 1 | 8 | 16 | 2 | 16 | 8 | 16 | 16 | 1 |
| `mxfp4_w2_wmma_skip` | 1518 | 8 | 1 | 8 | 16 | 2 | 16 | 8 | 16 | 16 | 0 |
| `bench_flush` | 162 | 0 | 9 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

All 6 kernels are wave32, use zero dynamic stack, zero VGPR/SGPR spills,
zero private segment (`private_segment_fixed_size=0`), zero FP64, zero
`ds_bpermute_b32`, zero `v_bfi_b32`. W1 fused uses 89 VGPR and W2 skip uses
88 VGPR (both <= 92 target). Occupancy is LDS-limited at 64 KiB / 9216 B =
7 CTAs/CU x 4 waves = 28 waves/CU = 7 waves/SIMD; VGPR allows
`floor(1536/89) = 17` waves/SIMD (W1) and `floor(1536/88) = 17` (W2), so the
VGPR headroom costs no occupancy.

Disassembly spot checks:

- `init_lut` writes `s_lut` at LDS offset 8192 before `s_waitcnt lgkmcnt(0)`
  and `s_barrier`; all eight `ds_load_b32 ..., offset:8192` LUT reads occur
  after the barrier.
- Wave-uniform slow decode guard (`(uint32_t)(sc - 253) < 0xffffff05` then
  `s_cbranch_vccz`) separates the fast LUT path from the cold slow decode
  in both W1 fused and W2 skip kernels.
- W1 fused emits one `global_atomic_or_b32` per wave (lane 0, only when the
  4-bit tile nibble is nonzero) with word index `idx >> 3` and shift
  `(idx & 7) * 4`.
- W2 skip has one static `s_barrier` (inside the executed-block loop) and
  uniformly toggles the A double-buffer slot only on executed blocks; all
  four waves in a CTA see the same `mask_row` bytes (CTA-uniform
  `blockIdx.x` index), so barriers and slot flips stay matched when blocks
  are skipped.
- Arm B final Y output aliases the prefix of `w_bf16` (unused by Arm B);
  `arm_b_y()` documents this in the bench. No separate `y_b` device buffer.

## Memory budget (`< 240 MiB`, `static_assert` enforced)

Worst case M=256, dense TP3 (7552, 5632), `--flush-mb 64`, `--reps 1000`:

| GPU allocation | Bytes | MiB |
|---|---:|---:|
| X (`256*5632*2`) | 2,883,584 | 2.750 |
| W1 nibbles + scales (`7552*5632*(1/2+1/32)`) | 22,595,584 | 21.549 |
| W2 nibbles + scales (`5632*7552*(1/2+1/32)`) | 22,595,584 | 21.549 |
| w_bf16 (`max(W1,W2)*2`) | 85,065,728 | 81.125 |
| H_bf16 (`256*7552*2`) | 3,866,624 | 3.688 |
| y_a FP32 (H_pre workspace, then Arm A Y) | 7,733,248 | 7.375 |
| tile_nz allocation (max required 944 B, 4 KiB bound) | 4,096 | 0.004 |
| flush (`64 MiB`) + sink | 67,108,880 | 64.000 |
| **GPU bound** | **211,853,328** | **202.039** |

| Host allocation | Bytes | MiB |
|---|---:|---:|
| X (`256*5632*2`) | 2,883,584 | 2.750 |
| weight nibbles + scales (reused W1 -> W2) | 22,595,584 | 21.549 |
| href (`H_ref` / Arm A H copy) | 3,866,624 | 3.688 |
| yref (`Y_ref`) | 5,767,168 | 5.500 |
| compare chunks (`2 * 256 KiB`) | 524,288 | 0.500 |
| wrow scratch (`16 * 7552 * 4`) | 483,328 | 0.461 |
| small slack (timing vectors, mask, stats) | 131,072 | 0.125 |
| **Host bound** | **36,251,648** | **34.572** |

`kTotalBoundBytes = kGpuBoundBytes + kHostBoundBytes = 248,104,976 B =
236.611 MiB < 240 MiB` (`static_assert`). `MemTracker` tracks every host and
device buffer with a pre-allocation check and rollback; tracked peak at
`--flush-mb 64` is `236.486 MiB` (the 0.125 MiB host slack holds untracked
timing vectors <= 16 KiB). Mock run at `--flush-mb 1` reported tracked peak
`173.486 MiB`, exactly 63 MiB less.

## LN-REV-MICRO16 v2 fixture polish

| Finding | Resolution |
|---|---|
| 1. EXACT `dense_tp3` saturated at 256 | W1 EXACT `svals` shifted down by 2 for `K > 2048` (`{117..122}`). Full-shape CPU ref on all 8 shapes reports `h_pre_zero=0`, `h_pre_sat=0`, `h_pre_active=M*N_mid`; sample range 45.81..95.04. |
| 2. TIMING epilogue mostly outside active tanh branch | Timing dense/struct scales chosen so W1 pre-activations are 82.2..98.9 (`ax = y/16` in 5.14..6.18, all `< 9.02` active rational branch); uniform nonzero outputs use scales 125/124 so typical positive pre-activation is ~6..10 (`ax ~ 0.4..0.6`). Bench prints realized `h_zero_pct` and `h_eq256_pct` (note BF16 rounds active outputs near 256 to 0x4380, so `h_eq256_pct` is not a saturation indicator). |
| 3. SPECIAL subnormal rows swamped | Forced W1 rows n=0,1 isolated (`b>=1` nibbles 0, scale 120) with large positive X and nibble `0x11`; bench SPECIAL_H requires sc=0/1 H nonzero and distinct for every M row and sc=255 H == `0x7FC0`. SPECIAL_Y isolates W2 rows n=0,1 and requires nonzero finite Y with exact 2x ratio. Host test `CAL_SPECIAL` proves wrong fast decode would give `0x0000`. |
| 4. TIMING did not re-poison `w_bf16`; flush/sink not zeroed | `poison_common()` poisons `w_bf16` 0xFF, `arm_b_y` alias 0x33 (v2; was 0x55), `h_bf16` 0xAA Arm A / 0x66 Arm B, `tile_nz` 0xFF before every Arm B parity in EXACT, SPECIAL_Y, and TIMING; `y_a` poisoned 0x55 separately. `d.flush` and `d.sink` are `hipMemset`-zeroed after allocation. |
| Also required | `static_assert` GPU+host bound < 240 MiB, pre-check in `HostBuf`/`DevBuf`, `sat_add_u32`, strict `parse_args`/`parse_u32_strict`, post-arm `hipGetLastError()` check in `time_arm`, final sync + error check. |

## Verification evidence (CPU 5 pinned, no GPU)

### 1. Host tests (`test_flash_prefill_ffn.cpp`)

```bash
COMMON="-std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math"
taskset -c 5 g++ -O2 $COMMON test_flash_prefill_ffn.cpp -o /tmp/.../test_gcc
taskset -c 5 ./test_gcc
taskset -c 5 clang++ -O1 -g $COMMON -fsanitize=undefined \
  -fno-sanitize-recover=all -fno-omit-frame-pointer \
  -fdenormal-fp-math=ieee test_flash_prefill_ffn.cpp -o /tmp/.../test_ubsan
taskset -c 5 ./test_ubsan
cmp out_gcc.txt out_ubsan.txt
```

Both exit 0, stderr empty, stdout byte-identical, 0.23 s (GCC) / 0.31 s
(UBSan). Exact stdout:

```text
DECODE bytes=256 scales=256 pairs=65536 nibbles=16 nib_mismatch=0 lut_init_mismatch=0 slow_mismatch=0 f32_mismatch=0 fast_mismatch=0 fast_tested=64256 special_mismatch=0 special_tested=1280 fast_on_special_mismatch=687 bf16_rne_mismatch=0
RELU2 special_mismatch=0 formula_mismatch=0 neg_zero=0 max_ulp_double=1 tanh_ulp_mismatch=0 hash_relu2=0x6c32e107fa8f3d7d
MASK layout_bad=0 oracle_ok=1 stats_valid=8 stats_zero=6 m160_bytes=6
WMMA_SIM exact_shapes=3 exact_h_mismatch=0 exact_mask_mismatch=0 exact_y_mismatch=0 exact_y_ab=0 sp_h_mismatch=0 sp_mask_mismatch=0 sp_sub_bad=0 sp_nan_bad=0 sp_y_ab=0 sp_y_mask_bad=0 sp_y_fallback=1 sp_y_guard_bad=0 sp_y_finite_bad=0 sp_y_ratio_bad=0 sp_y_guard_bug_diffs=3072 skip_parity_bad=0 skip_zero_blocks=3 checker_bad=0 checker_exec=2 order_difference=1
CAL_EXACT dense_bad=0 dense_min=45.81 dense_max=95.04
CAL_TIMING timing_bad=0 dense_min=82.20 dense_max=98.91
CAL_UNIF K1536={84.5,90.0,95.3} K5632={85.9,90.4,95.0} unif_bad=0
CAL_STRUCT dense_N7552 dead50=119/236 dead75=178/236 dead75_k16=354/472 struct_bad=0
CAL_SPECIAL sc0_h=0x02a1 sc1_h=0x03a1 fast_sc0_h=0x0000 fast_sc1_h=0x0000 sub_bad=0 fast_sub_bad=0
MISC validators_ok=1 parse_ok=1 sat_add_ok=1 diff_ok=1 gpu_bound_mib=202.039 host_bound_mib=34.572 total_bound_mib=236.611 cap_mib=240.000 tracked_buffers_mib=236.486
HOST_TESTS_PASS
```

Coverage includes: exhaustive 65,536 `(byte, scale)` decode vs independent
`std::ldexp` + `__bf16` oracle; fast-on-special negative control (687
mismatches); BF16 RNE finite parity vs `__bf16`; relu2 ULP/special/shortcut;
mask word/shift vs byte view and M=160 padding; exact FFN WMMA simulation for
3 shapes including M=17 tail-poison; SPECIAL-H/W1 sc=255 NaN and isolated
sc=0/1; SPECIAL-Y w2_finite=0 full path, guard NaN/Inf columns, 2x ratio,
and negative control `bug_ignore_guard` producing 3072 raw-bit diffs;
structured K32 skip (3 skipped blocks, parity exact); checkerboard zero
tiles inside nonzero mask bytes; mask-byte zeroing negative control;
K-order and fragment replication negative controls; fixture calibration
(EXACT active, TIMING active range, uniform sparsity targets within 3.5 pp,
dead block fractions); validators, `parse_u32_strict`, `sat_add_u32`,
`diff_bits_u32`, memory bounds.

### 2. Offline compile and ISA audit

See the ROCm Clang 22 command and `audit_isa.py` table above; zero compiler
warnings with `-Wall -Wextra -Werror`, zero spills/scratch/FP64, 6 kernels,
24 static WMMA sites (8 per GEMM-sized kernel).

### 3. Benchmark harness mock verification (no GPU execution)

Compiled `flash_prefill_ffn_bench.hip` as host C++ with `clang++ -x c++`
against a temporary mock `<hip/hip_runtime.h>` (deleted afterwards) so
`hipLaunchKernelGGL` never executes device code:

- `--help` exits 0 with usage.
- Invalid args `--reps 0`, `--reps -1`, `--reps 1001`, `--reps abc`,
  `--reps` (missing), `--warmup 1001`, `--flush-mb 65`, `--flush-mb 64x`,
  `--bogus 5` all exit 2 with `BENCH_ARG_ERROR ...`.
- Full mock sweep `--reps 1 --warmup 0 --flush-mb 1`: 84 stdout lines, 0
  stderr, 10.3 s; 8 EXACT + 8 SPECIAL_H + 8 SPECIAL_Y + 56 RESULT +
  CONFIG/CEILING/SIZE_BUDGET/BENCH_SUMMARY. No-op mock kernels leave poison
  outputs, so parity/speed/verdict are FAIL and exit is 1 as expected.
  EXACT CPU-ref lines report `h_pre_zero=0 h_pre_sat=0` and
  `h_pre_active=M*N_mid` for all 8 shapes; `SPECIAL_Y` reports
  `w2_finite=0`; exact fixture prints `w2_finite=1`.
- `SIZE_BUDGET` line prints GPU/host/total bounds and tracked peak; at
  `--flush-mb 1`, tracked peak 173.486 MiB; at the default 64 MiB flush it is
  236.486 MiB.

### 4. Red-flag scans

- `ml_redflag_scan.py --files` (4 source files): **No red flags found.**
- `perf_redflag_scan.py --files`: 125 hits (21 HIGH, 104 CHECK), all
  triaged:
  - HIGH DEBUG_BUILD (2): `-ffp-contract=off -fno-fast-math` in the
    documented compile command comments; required strict-FP flags.
  - HIGH BLOCKING_COPY (15) + HOST_SYNC (4): host parity poison, readback,
    warmup/final syncs; never inside a kernel or token loop.
  - CHECK FP64_IN_KERNEL (57): host double ceiling/bandwidth arithmetic and
    CPU reference/simulator code; device audit shows zero FP64 instructions.
  - CHECK LOGGING_IN_PATH (29): host bench/test `printf`; no kernel logging.
  - CHECK SLOW_IMPL_SELECTED (9): host reference/decode oracle and negative
    control fixtures; never a kernel default path.
  - CHECK WAVE64 (3): explicit `-mno-wavefrontsize64` and `#error` guard.
  - CHECK ATOMIC_OR_VOLATILE (2): one `atomicOr` per 64x64 output tile in
    Stage 1 mask emit, and `asm volatile("" : "+v")` VGPR cap in cold slow
    decode (proven necessary by LD-DEC20).
  - CHECK BARRIER_ADDED (2): one LDS double-buffer barrier per K32 block
    plus bench flush reduction barrier.
  - CHECK ALLOC_IN_PATH (2): buffer setup before the benchmark run.

## Exact `hipcc` cross-build command (for lead orchestrator)

```bash
hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror \
  -ffp-contract=off -fno-fast-math -fno-gpu-flush-denormals-to-zero \
  -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
  --offload-arch=gfx1151 -I. -o flash_prefill_ffn_bench \
  flash_prefill_ffn_bench.hip -lamdhip64
```

Suggested controlled run on `framework-3`:

```bash
./flash_prefill_ffn_bench --reps 10 --warmup 2 --flush-mb 64
```

Expected pass criteria on silicon (v2): exit 0; all 8 EXACT lines PASS with
`h_pre_zero=0 h_pre_sat=0 h_pre_active=M*N_mid w2_finite=1`; all 8
SPECIAL_H lines PASS with `h_ab_diffs=0 mask_diffs=0 sub_bad=0 norm_bad=0
nan_bad=0 hw_wmma_bf16_ftz=1` (rows 0,1 `row0_h_sc0=0x0000`
`row0_h_sc1=0x0000`, rows 5,6 `row0_h_norm_sc0`/`row0_h_norm_sc1` nonzero
normal distinct, `row0_h_nan=0x7fc0`); all 8 SPECIAL_Y lines PASS with
`y_ab_diffs=0 mask_diffs=0 guard_block_zero=1 guard_nan_bad=0
finite_bad=0 subnormal_ratio_bad=0 sub_bad=0 hw_wmma_bf16_ftz=1
w2_finite=0` (row0_y_sc0 non-zero normal, row0_y_sc1 = 2x, row0_y_sub both
`0x00000000`); all 56 RESULT lines PASS (`y_ab_diffs=0 mask_diffs=0`, Arm B
median < Arm A median); `SIZE_BUDGET ... total_bound_mib=236.611
tracked_peak_mib=236.486 ... cap_mib=240.000`; final line `BENCH_SUMMARY
shapes=8 modes=7 cases=56 parity=PASS speed=PASS verdict=PASS`.

## v1 silicon evidence (framework-3, `--reps 10 --warmup 2 --flush-mb 64`)

```text
EXACT (8/8 PASS): e.g. M=64 routed h_a_diffs=0 h_b_diffs=0 mask_diffs=0 y_a_ref_diffs=0 y_b_ref_diffs=0 y_ab_diffs=0 h_pre_zero=0 h_pre_active=458752 h_pre_sat=0 w2_finite=1
SPECIAL_H (8/8 v1 FAIL): h_ab_diffs=0 mask_diffs=0 sub_bad=M nan_bad=0 row0_h_sc0=0x0000 row0_h_sc1=0x0000 row0_h_nan=0x7fc0
SPECIAL_Y (8/8 v1 FAIL): y_ab_diffs=0 mask_diffs=0 guard_block_zero=1 guard_nan_bad=0 finite_bad=0 subnormal_ratio_bad=M w2_finite=0
RESULT (56/56 PASS): s example routed M=256 struct75 a_median_ms=0.7503 b_median_ms=0.3003 speedup=2.50 b_tflops=37.54 b_gemm_ref_pct=101.7; dense_tp3 M=64 struct75 speedup=4.79
SIZE_BUDGET gpu_bound_mib=202.039 host_bound_mib=34.572 total_bound_mib=236.611 tracked_peak_mib=236.486 cap_mib=240.000
```

The `sub_bad`/`subnormal_ratio_bad` failures are exactly the BF16 subnormal
operand FTZ now handled honestly in v2; every parity diff stayed 0.

## v2 verification evidence (CPU 7 pinned, no GPU/hipcc)

1. `flash_prefill_ffn_gfx1151.hip` byte-identical to v1:
   `sha256 f26f44763ebebf024fe21ba407b36fdb4535c53549cbbfd3130ba76204722277`.
2. Host tests GCC `-O2 -Wall -Wextra -Werror`: exit 0, 0 stderr,
   `HOST_TESTS_PASS`; Clang ASan+UBSan (`ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`,
   `-fno-sanitize-recover=all`): exit 0, 0 stderr, stdout `cmp` identical to
   GCC. New lines:
   `WMMA_SIM ... sp_sub_bad=0 sp_norm_bad=0 sp_nan_bad=0 ... sp_y_ratio_bad=0 sp_y_sub_bad=0 ...`
   `CAL_SPECIAL_NORM w77=0x0140/0x01c0 w11=0x0020/0x0040 x16_k32_dot77=0x05c00000/0x06400000 dot11=0x04000000/0x04800000 fast11=0xff800000/0x00000000 wmma_y=0x05c00000/0x06400000/0x04000000/0x04800000 norm_bad=0 wmma_norm_bad=0`
3. Mutation checks (temp copies): revert `d > hi` -> `TEST_FAIL: parse
   overflow hi<9 no underflow wrap`; revert 4-byte mask rounding ->
   `TEST_FAIL: w1 fused 3-byte mask rejected` + `unrounded 2-byte rejected`;
   force sc=0 slow to `w_norm` -> `CAL_SPECIAL_NORM ... norm_bad=3` + failures.
4. Mock-HIP compile of `flash_prefill_ffn_bench.hip` (`clang++ -x c++`,
   `-Wall -Wextra -Werror`): clean; full mock sweep `--reps 1 --warmup 0
   --flush-mb 1`: 84 lines, 0 stderr, 8 SPECIAL_H/8 SPECIAL_Y with new
   `norm_bad`/`sub_bad`/`hw_wmma_bf16_ftz`/`row0_*` fields; size budget same.

## Verified vs not verified

Verified in this session (v2, CPU 7 pinned, no GPU/hipcc):

- `test_flash_prefill_ffn.cpp` GCC `-O2 -Wall -Wextra -Werror`: exit 0,
  0 stderr, `HOST_TESTS_PASS`; Clang ASan+UBSan
  (`detect_leaks=1:halt_on_error=1`) exit 0, 0 stderr, stdout identical.
- New tests: `parse_u32_strict("4294967296",0,0)` rejected; w1 mask 4 B ok /
  3 B and 2 B rejected; `sc01_y_pair_ok` normal 2x and FTZ both-zero paths;
  exact sc=0/1 weight/dot literals plus full WMMA sim (`CAL_SPECIAL_NORM`);
  mutation checks prove parse, mask, and slow-decode tests fail when broken.
- `flash_prefill_ffn_gfx1151.hip` SHA-256 identical to v1.
- Mock-HIP `flash_prefill_ffn_bench.hip` compile (`clang++ -x c++ -Wall
  -Wextra -Werror`) clean; 84-line mock sweep with new SPECIAL fields.
- v1 ISA audit still applies unchanged because the kernel file is identical.

Verified from real silicon (v1 run.log read-only): 8/8 EXACT PASS, 56/56
RESULT PASS (`37.54 TF` best, speedup 1.36..4.79x), Arm A==B bit-exact on
SPECIAL_H/Y, gfx1151 BF16 WMMA input subnormal FTZ confirmed.

Not verified in this session: v2 binary re-run on silicon (needs lead
cross-build + controlled `framework-3` run); expected v2 log is
`SPECIAL_H/Y PASS ... hw_wmma_bf16_ftz=1` with all parity diffs 0.

## Next levers (not implemented here)

1. Mask scan overhead in the no-skip case: the W2 loop loads one mask byte
   per K32 block to find the next active block. Cache a 32-bit mask word
   (4 K32 blocks) per iteration or prefetch mask bytes ahead to remove that
   serial load from the prefetch critical path.
2. Finer skip granularity: Stage 1 already emits exact per-16x16 bits, and
   `struct75_k16` shows 50% of blocks with one khalf zero. A switch to 16-row
   waves (or a two-khalf conditional with a single code path using branchless
   A fragment selection) could use those half-zero nibbles, but must stay
   under 92 VGPR; the current 242-VGPR conditional attempt was rejected.
3. W1 epilogue code size: 32 inlined `relu2_f32` copies account for most of
   the 6435 W1 instructions (~26 KiB). Staging epilogue through the unused
   A-tile LDS (4 KiB) with a scalar loop could cut code size ~30x without
   changing LDS occupancy.
4. `w2_finite` per-block bitmask instead of tensor-wide flag: a tensor with
   any sc >= 253 currently disables skipping everywhere. A per-K32-block
   unsafe bitmask (computed at load time) would retain skipping on clean
   blocks while preserving NaN/Inf exactly.
5. Real model validation: measure realized per-layer `relu^2` sparsity and
   16x16 tile-zero fraction on Mistral 5 Flash weights to replace the
   synthetic uniform/structured fixtures with an empirical distribution.

## Cleanup

No `hipcc`, `ssh`, `scp`, GPU execution, or `hw-runs/` writes were used. All
v2 deliverables are under untracked `work/flash-prefill-ffn-wmma-v2/`
(`flash_prefill_ffn_spec.hpp`, `flash_prefill_ffn_gfx1151.hip` byte-identical
to v1, `flash_prefill_ffn_bench.hip`, `test_flash_prefill_ffn.cpp`,
`REPORT.md`); tracked repo files were not modified. Temporary
`/tmp/ffn-v2-build/` and `/tmp/ffn-v2-bits.py` were removed before handoff.
