# BF12+CSR gfx1151 M=4 GEMV kernel + cold-L2 microbench

Working tree: `/workspace/HaloMesh/work/bf12-csr-gfx1151/`

| file | role |
|---|---|
| `bf12_csr_spec.hpp` | C++20 container (`BF12+CSR`), fail-closed load validator, host exact decoder, raw/BF12 M=1..4 references, `decode8`/`emap16` in 4 SGPR |
| `bf12_csr_gfx1151.hip` | wave32 gfx1151 M=1/M=4 kernel (`bf12_csr_gemv_kernel`) + raw control (`raw_bf16_gemv_kernel`) + launchers; compile-time `__GFX11__`/wave32 guard |
| `bf12_csr_bench.hip` | cold-L2 AB/BA harness on `5632x5632`, `7168x5632`, `8192x5632`, `22528x5632` |
| `test_bf12_csr_host.cpp` | host proof suite (`g++` + `clang++`, `-std=c++20 -O2 -Wall -Wextra -Werror`) |

## 1. Host verification verdict

`HOST_TEST checks=126 fails=0 verdict=PASS` on **GCC 16.2.1** and **Clang 23.1.8**, both
compiled `-std=c++20 -O2 -Wall -Wextra -Werror`, run pinned `taskset -c 3`; outputs are
byte-identical (`diff` empty). Clang `-O1 -fsanitize=address,undefined` also passes 126/0.

Check budget: 4 exhaustive + 10 distributions x 7 = 70 + 10 M=1..4 dispatch + 15
witness/nonfinite + 27 validator sanity/negative controls = **126**.

### Exhaustive BF16 proof (all 65,536 patterns once, 128 x 512 = 65,536 weights)
```
EXHAUSTIVE patterns=65536 diffs=0 row_diffs=0 nnz=61695 outlier_frac=0.9414 bits_per_weight=42.219 bytes=345856
```
Top-15 LUT = exps 1..15; +0 = code15/sm0; 61,695 outliers (94.14% density) go through
per-row sorted CSR; container decode and per-row decode both 0 bit diffs. This also
proves all 65,536 patterns incl `+0`, `-0`, subnormals, `Inf`, `NaN` payloads.

### Distribution parity (BF12 M4 == raw M4 == 4xM1, all 0 bit diffs)
```
DIST gaussian_0.02      N=37 K=1024 bits_w=12.081 outliers=3/0.0% bytes=57216 ratio=0.7551 diffs(rawM4,4xM1)=0/0
DIST laplace_0.03       N=37 K=1024 bits_w=12.081 outliers=15/0.0% bytes=57216 ratio=0.7551 diffs(rawM4,4xM1)=0/0
DIST zero_infl_5pct     N=37 K=1024 bits_w=12.081 outliers=7/0.0% bytes=57216 ratio=0.7551 diffs(rawM4,4xM1)=0/0
DIST extreme_outliers   N=37 K=1024 bits_w=12.703 outliers=735/1.9% bytes=60160 ratio=0.7939 diffs(rawM4,4xM1)=0/0
DIST subnormals         N=37 K=1024 bits_w=12.081 outliers=0/0.0% bytes=57216 ratio=0.7551 diffs(rawM4,4xM1)=0/0
DIST subnormal_mix      N=37 K=1024 bits_w=12.081 outliers=3/0.0% bytes=57216 ratio=0.7551 diffs(rawM4,4xM1)=0/0
DIST subnormal_csr      N=37 K=1024 bits_w=28.054 outliers=18929/50.0% bytes=132864 ratio=1.7534 diffs(rawM4,4xM1)=0/0
DIST signed_zero        N=37 K=1024 bits_w=12.081 outliers=0/0.0% bytes=57216 ratio=0.7551 diffs(rawM4,4xM1)=0/0
DIST gaussian_0.02      N=19 K=5632 bits_w=12.029 outliers=17/0.0% bytes=160896 ratio=0.7518 diffs(rawM4,4xM1)=0/0
DIST laplace_0.03       N=11 K=128 bits_w=25.455 outliers=0/0.0% bytes=4480 ratio=1.5909 diffs(rawM4,4xM1)=0/0
```
Per dist checked: validate OK, container decode 0 diffs, err flags 0, BF12 M4 vs raw M4 0,
BF12 M4 vs 4xM1 0, raw M4 vs 4xM1 0, `nnz == outlier_weights`.
Witnesses: tree `3f80000f` both raw/BF12, subnormal `00000001` both; NaN/Inf weight and
Inf input flags inputs match raw and outputs remain 0 bitdiff.

### Malformed-container negative controls (25 mutations + 2 sanity checks, all fail closed)
Bad magic, bad version, nonzero flags, nonzero reserved, N=0, K=0, K%128!=0, mismatched
Kp, nnz>N*K, bad row_ptr_off/csr_off/sm_off/nib_off, total_bytes mismatch, truncated
header/tail, trailing byte, row_ptr[0]!=0, row_ptr[N]!=nnz, non-monotone row_ptr,
col_idx==K, duplicate/unsorted col, dim-shrink canonical layout mismatch. Every reject
returns `err != kValOk` with expected error bit and resets `View` to zero (fail closed).

## 2. Container format + overhead

Canonical LE layout (base >=8B aligned): 128 B header (`magic 0x43323142` "B12C",
`ver=1`, `flags=0`, `N`, `K`, `Kp=round_up(K,256)`, `nnz`, `lut[4]` u32, 4 offsets,
`u64 total_bytes`, zero reserved) | `row_ptr` u32[N+1] @128 | pad16 | `csr` u32[nnz]
@csr_off (`(bits<<16)|col`, sorted increasingly/row, col<K) | pad128 | `sm` N*Kp bytes |
`nib` N*Kp/2 bytes. `validate_container()` checks all of it once at load; kernel hot path
only does `min(row_ptr,nnz)` clamp and `col & 255/& 31` masked LDS patch.

Overhead formula (`K % 256 == 0` target shapes => Kp=K, zero pad):
`bpw = 12 + 32*(N+1)/(N*K) + 32*outlier_frac + 1024/(N*K) + pad_align_bits`.
For `K=5632` the per-row table is **0.00568 b/w**; CSR is **32f b/w**; header/pad is
~0.00003 b/w at `N=5632`, ~0.019 b/w at tiny `N=19` (explains host `12.029` vs large
`12.012`). Gaussian std 0.02 outliers are ~0.016% => ~12.011 b/w (0.7507 ratio); Flash
0.020% => ~12.012. K%256==128 (e.g. host K=128) pads row stride to 256, doubling planes
(logical payload still 12b/w; no target shape hits this). No raw-block fallback: dense
outliers just grow CSR (50% outlier test 28.05 b/w, exhaustive 94% 42.22 b/w; exact).

## 3. Kernel contract + gfx1151 expectations

CTA 8 waves x 32 lanes = 256; wave owns 1 row; K_TILE=256; X[T][256] loaded once/CTA to
LDS (float4; tail tlen=128 scalar-safe), W decoded per lane (b64 sm + b32 nib -> `decode8`
-> `ds_write_b128` at lane*8 u16), CSR cursor patches tile LDS before barrier, steps
`g=0..7` read `col=32g+lane` (`ds_read_u16`) and `x[t][col]` (T x `ds_read_b32`), 32
`v_fma_f32` (T4) preserving chain `k=l+32g`; exact 16/8/4/2/1 tree + lane0 store.

Per lane per 8 owned weights (T4 full tile; codegen measured with
`amdclang++ -x hip -O3 --offload-arch=gfx1151 ... -S` + device lib + hipcc inline flags):
- **LDG 2**: `global_load_b64` (sm 8B) + `global_load_b32` (nib 4B) = 384 B/warp-tile vs raw 512 B (-25%, CSR adds 4 B/outlier; loop static: 1x b64 + 1x b32+CSR/ptr, plus X `global_load_b128` 1/tile).
- **decode 39 VALU**: loop static 14 `v_perm_b32`, 2 `v_bfi_b32`, 2 `v_mul_lo_u32`, 4 `v_lshl_or_b32`, plus and/shift/or; 4 SGPR LUT, **0 LDS LUT / 0 weight divergence**.
- **FMA 32** `v_fma_f32` (T4; 8 T1; static loop 48 = 32 full + 16 tail), **finite check 16** (8x `v_and_b16` + `v_cmpx_ne_u16`), **widen 8** (`v_lshlrev_b32`/b16), ~6 addr/CSR check => **~95-105 VALU/8w/lane** (T1 ~65-70).
- **LDS full 8-step lane-tile**: 1 `ds_store_b128` (decoded W) + 8 `ds_load_u16_d16(_hi)` (W) + 16 `ds_load_2addr_stride64_b32` (compiler pairs 32 X reads); tail path 4 steps = 4+8+1 store.
- **Tree**: 12 `v_add_f32` + 8 `v_add_f32_dpp` + 4 `v_permlanex16_b32`/8 `ds_swizzle` static (4 tokens x 5 adds), lane0 `global_store_b32`.
- **Codegen metadata (all 6 instantiations wave32, spill 0, private 0, dynamic stack false, no f64/scratch)**:

| kernel | VGPR | SGPR | LDS static (B) |
|---|---:|---:|---:|
| `bf12_csr_gemv_kernel<1,true>` | 29 | 31 | 5,124 |
| `bf12_csr_gemv_kernel<4,true>` (bench hot) | **32** | 34 | 8,208 |
| `bf12_csr_gemv_kernel<4,false>` (T=2/3) | 35 | 48 | 8,208 |
| `raw_bf16_gemv_kernel<1,true>` | 25 | 23 | 5,124 |
| `raw_bf16_gemv_kernel<4,true>` | 30 | 24 | 8,208 |
| `raw_bf16_gemv_kernel<4,false>` | 38 | 34 | 8,208 |

  `FullT=true` is the hot `T=MaxT` path (unconditional loads/FMAs, verified `T==MaxT` in kernel;
  T=2/3 use `<4,false>`). 32 VGPR M4 => 16 waves/SIMD (4 CTAs/CU, 32 waves/CU).

Compile-time guard: device pass `#error` if no `__GFX11__`, or if
`__AMDGCN_WAVEFRONT_SIZE != 32`; build with `-mwavefrontsize64=false`. No LDS LUT, no
dot2/mac/mix asm; strict `v_fma_f32`/`v_add_f32` per LD318.

## 4. Lead cross-build + audit + bench commands

```bash
cd work/bf12-csr-gfx1151
hipcc -O3 -std=c++20 -ffp-contract=off -fno-fast-math --offload-arch=gfx1151 \
      -mwavefrontsize64=false -I. -o bf12_csr_bench bf12_csr_bench.hip
python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py \
        gfx1151 bf12_csr_bench -v
./bf12_csr_bench --reps 15 --warmup 5 --flush-mb 64
```
(If the local hipcc rejects `-mwavefrontsize64=false` as an unknown cc1 option, drop
it: gfx1151 is natively wave32; our direct ROCm-22 clang codegen without it emitted
`.wavefront_size: 32` for all 6 kernels and passed the `__AMDGCN_WAVEFRONT_SIZE` guard.)
ISA audit must show all 6 instantiations (`bf12_csr_gemv_kernel<1,true>`,
`<4,true>`, `<4,false>`, `raw_bf16_gemv_kernel<1,true>`, `<4,true>`, `<4,false>`)
`wavefront_size=32`, `vgpr_spill_count=0`, `sgpr_spill_count=0`,
`private_segment_fixed_size=0`, `uses_dynamic_stack=false`, no `_f64`/`scratch_`,
`v_perm_b32=14`/`v_bfi_b32=2` in BF12, `v_fma_f32` (no `v_mac_f32`/`v_fma_mix`),
`ds_load_u16_d16`/`ds_store_b128` present; check BF12<4,true> `vgpr_count <= 64`
(measured 32 with amdclang 22). Spot greps in `.s`: `global_load_b64`,
`global_load_b32`, `global_load_b128`, `v_perm_b32`, `v_fma_f32`, `v_add_f32_dpp`,
`ds_store_b128`, `ds_load_u16_d16_hi`, `ds_load_2addr_stride64_b32`.

Bench protocol: per shape synthetic gauss std=0.02 BF16 + gauss std=1 X[T4,K];
parity gate runs cold raw then cold packed and prints `diffs=0 hash_raw==hash_pk`
(FNV64 over all `T*N` F32 bits) + err 0; 5 flushed AB/BA warmups; 15 flushed AB/BA
timed reps, 64 MiB memset before every timed launch (synced out of wall timer);
hipEvent vs host `steady_clock` medians; GB/s uses W+X+Y bytes; prints
`scale_vs_bytes = pk_ms/(raw_ms*W_ratio)` with `(<=1.08 PASS)`. Exit 0 iff every shape
parity+err pass (`BENCH_VERDICT PASS`).

## 5. Limits / non-claims

- No hipcc/GPU run here: VGPR/SGPR/LDS/ISA numbers above are from direct
  `amdclang++ -x hip --offload-arch=gfx1151 --cuda-device-only -S` (ROCm 22 device lib +
  hipcc inline flags); host-stub clang syntax check also clean. Lead hipcc cross-build +
  `audit_isa.py` is the authoritative gate.
- `v_perm_b32` order `__builtin_amdgcn_perm(hi,lo,sel)` matches the proven
  `formats.hpp` byte-selector model and host `perm32`; exhaustive host proof checks the
  exact same `decode8` formula on all 65,536 patterns.
- Supports `K%128==0`, `K<=65535`, `N>=1`, container <=4 GiB, T=1..4 runtime via
  `<1,true>/<4,true>/<4,false>` specializations; row tail handled by grid tail, tile tail
  by 4-step path; CSR is per-row sorted; no per-block raw escape (target ~12.01 b/w
  assumes top-15 exponent coverage; outlier-heavy tensors grow CSR linearly and stay exact).
- Cold-L2 flush is 64 MiB (covers 2 MiB L2 + 32 MiB MALL) via memset; real kernel
  weights are read once per M4 pass; verify measured `pk_ms <= raw_ms*ratio*1.08` and
  DRAM GB/s on lead GPU.
