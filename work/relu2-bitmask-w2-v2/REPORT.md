# `relu2_bitmask_w2_v2` — gfx1151 bandwidth-saturation upgrade

## Result

Built v2 of the bitmask-gated MXFP4 W2 kernels and bench in untracked
`work/relu2-bitmask-w2-v2/`. The lossless neuron-major layout is unchanged in byte
count (`1,958,400 B/expert` at N=1536, K=2400), native nibbles and UE8M0 scales are
never modified, and both kernels now read 64 B nibble bursts and 128 B scale bursts
with 4 output rows per lane.

**Verified here (host, no hipcc/GPU):** GCC, Clang, Clang UBSan, and Clang
ASan+UBSan host parity tests pass all **3,606 checks**, including bit-exact parity
across all 14 sweep points (M=4/U=36 and M=1/U=10; s in
{0.00,0.50,0.70,0.85,0.90,0.95,1.00}), plus NaN/Inf/e=0xFF/force-mask/-0.0 signed-zero
edge cases, C=3/C=4 token chunks, non-128-multiple N, and K=8192 (G=256).

**Not run here (constraint):** `hipcc`, GPU execution, and `audit_isa.py`. The exact
commands are in [GPU build and audit commands](#gpu-build-and-audit-commands). Actual
gfx1151 ms/GB/s and VGPR/spill counts remain to be measured on the dev build host.

## Root-cause diagnosis of v1 (`33.9 GB/s` dense, `20.4 GB/s` gated)

v1 audit (`audit.log`): dense 36 VGPR / 40 SGPR / 0 LDS; gated 43 VGPR / 93 SGPR /
8192 LDS; builder 29 VGPR / 34 SGPR / 4096 LDS; 0 spills/FP64.

### Dense control: 2.082 ms for 70.50 MB = 33.9 GB/s (13.9% of 243.6 GB/s)

- v1 `relu2_w2_dense_kernel`: grid `(N/4=384, 1, U=36)`, block 128 = 4 waves, **one
  output row per wave** (`row = blockIdx.x*4 + wave`). That is 55,296 waves, 4,147,200
  wave-`g` steps.
- Each wave reads only **one 16 B row of a 272 B `SwizzlePanel16` per `g`**
  (`panel.data[r]`), then jumps by 272 B to the next group. Lanes 0..31 load four
  unique 4 B words (16 B total) via `load_panel_word_for_lane`; each request uses 1/4
  of a 64 B line and panels are shared across 4 CTAs of the same 16-row tile, so
  cacheline utilization depends on CTA co-scheduling.
- Every `g` also loads 32 floats per active token from `mid` (128 B × C per row × g).
  For U=36 (sum C = 40), that is ≈590 MB of L1/L2 activation traffic per launch,
  versus only 70.5 MB of weights.
- `decode_e2m1_f32` and `scale_f32_ftz_safe` contain per-lane branches. Generated
  assembly shows execution-mask save/restore (`v_cmpx`, `saveexec`, `s_or exec`)
  around decode/scale, plus `s_waitcnt vmcnt(0)` stalls and 64-bit `v_mad_u64_u32`
  address math inside the loop. Effective cost was ~116 cycles per wave-`g` step
  across 80 SIMD32s.

### Gated sparse: 0.549 ms for 11.22 MB = 20.4 GB/s (8.4% of 243.6 GB/s)

- v1 `relu2_w2_gated_kernel`: one wave owns a 32-row tile, `lane` = output row, and
  all 32 `j` leaves run sequentially with `#pragma unroll 1` on every nested loop.
  At s=0.90 there are ≈456k wave leaf-`g` steps.
- A nibble load for one active neuron reads 32 lanes × 1 byte, but lanes `2i` and
  `2i+1` share the same packed byte: only **16 unique bytes per wave** inside one
  32 B sector. Scale load is 32 B per wave.
- Scales are re-read for every active `(j, g)` pair (≈3.3× at s=0.90: 14.6 MB requested
  vs 3.9 MB unique), and each leaf re-scans its own `g` list.
- Inner active-list loop is serialized: load `g_list[i]` → `s_waitcnt vmcnt(0)` →
  compute nibble/scale address → load nibble and scale → `s_waitcnt` → load `x_t`
  via scalar `s_load_b32` with `s_waitcnt lgkmcnt(0)` per token → branchy weight decode
  → FMA. Assembly shows ~60 instructions per weight plus multiple waitcnt stalls per
  iteration.
- High SGPR pressure (93 SGPR) and low bytes per memory request. At s=0.95
  (7.28 MB) gated was slower than s=0.90 (0.596 vs 0.549 ms), confirming fixed
  per-leaf/loop/launch latency, not DRAM traffic, dominated v1.

## v2 design

### Lossless layout (byte-total identical)

`relu2_w2_v2_spec.hpp` defines the v2 neuron-major permutation of the native bytes:

```
nibbles: v2_nibble[k * (N/2) + (n >> 1)]   low nibble = even n, high nibble = odd n
scales:  v2_scale[(k / 32) * N + n]        native UE8M0 byte for (n, group g)
total:   N*K/2 + N*(K/32) = N*K*17/32 B/expert
         Flash rank0/1 (N=1536, K=2400, G=75) = 1,958,400 B/expert
```

`pack_w2_v2_layout()` converts canonical GGML split-half dense arrays losslessly and
computes `force_masks[g]` (bit `j` set if any of the N weights of neuron `(g,j)` is
non-finite). No re-quantization, scale modification, or byte-size change.

### Tiling and exact arithmetic

- Kernel: block = 128 threads = 4 waves (`wave = jj in 0..3`), grid =
  `(ceil_div(N, 128), 1, U)` (Flash: 12×36 = 432 CTAs, 1,728 waves).
- A lane owns **4 contiguous output rows** `n = row0 + 4*lane + r` (128-row tile).
  `wave jj` evaluates leaves
  `jj, jj+16, jj+8, jj+24, jj+4, jj+20, jj+12, jj+28` and combines them in exact tree
  order into `C_jj`. Phase 1 stores `C_jj` in 8 KiB static LDS
  (`[jj][token][row]`, 4×4×128 floats). After `__syncthreads()`, wave `t < C`
  combines `D0=C0+C2`, `D1=C1+C3`, `E=D0+D1` and writes `slot_partial[o_t*N+row]`.
- Per active neuron step `(j,g)` a wave loads:
  - 32 lanes × 2 B nibbles = **64 contiguous bytes** for rows `4l..4l+3` of neuron
    `k=g*32+j` (for Flash N=1536, `k*768 + row0/2` is 64 B aligned; 2×32 B sectors,
    100% useful);
  - 32 lanes × 4 B scales = **128 contiguous bytes** for the same 4 rows of group
    `g` (128 B aligned; 4 sectors; reused across j leaves in L1).
- Four rows share the nibble/scale loads and the broadcast activation; the weight
  decode is branchless. Per-token FMA chains are preserved exactly; entries with
  C=3 or C=4 are split into chunks of at most 2 tokens (2+1 or 2+2) to bound VGPRs.
  Each token chain still walks its active `g` list ascending and the leaf combine is
  bit-identical to the canonical 16,8,4,2,1 tree.
- Signed-zero / NaN exactness: if any leaf accumulator is zero-magnitude and its
  active list contains a nonzero input for that token, or the accumulator is NaN,
  that lane replays the full `g=0..G-1` dense chain for the leaf. This preserves
  ±0.0 results under underflow and exact dense NaN behavior (all tested).

### Scale-normal fast path (exact slow fallback)

For E8M0 scale bytes in 1..252, every E2M1 weight is finite
(`max = 6 * 2^125 < FLT_MAX`), so no zero-scale, NaN, or overflow path or weight
error flag is needed. `v2_scale_word_bad(sw)` classifies all four scale bytes of a
4-row word with SWAR masks; when both words of a pair are normal, a fast branch
decodes weights with `v2_weight_fast_bits` (no zero-scale multiply/selects and no
weight error checks). Any scale byte 0 or ≥253 takes the exact path
(`v2_weight_bits`) with the full canonical `scale_f32_ftz_safe` behavior and error
bits. The fast path was unit-tested bit-identical to the canonical weights for all
252×16 `(sc, nib)` combinations; the classifier was tested for all byte values in
every position plus 20k random words.

### Dense control baseline (honest, same layout/tiling)

`relu2_w2_v2_dense_kernel` uses the same v2 layout, 4-row lanes, jj waves, exact
tree, and weight helper, but loops all `g=0..G-1` for every leaf (no masks). It reads
each weight byte once (70.50 MB at U=36) in 64 B nibble bursts, with 128 B scale
bursts served mostly from L1 (9.6 KiB scale working set per CTA).

### Transaction / instruction math (Flash, U=36, M=4)

| | v1 gated | v2 gated (s=0.90) | v1 dense | v2 dense |
|---|---|---|---|---|
| weight bytes (model) | 11.22 MB | 11.22 MB | 70.50 MB | 70.50 MB |
| row tile / wave | 32 rows | 128 rows | 1 row | 128 rows |
| wave leaf/`g` steps | ~456k | ~114k | 4.15M | 1.037M |
| nibble request/step | 16 B (2 lanes/byte) | 64 B aligned | 16 B/panel row | 64 B aligned |
| scale request/step | 32 B, re-read ~3.3× | 128 B, L1-reused | 1 B uniform/leaf row (4 B word) | 128 B, L1-reused |
| weights/step/wave | 32 | 128 | 32 | 128 |
| occupancy (LDS) | 8 KiB → 8 CTAs/CU | 8 KiB | 0 LDS, high CTAs | 8 KiB |
| estimate @ 243.6 GB/s | — | 0.046 ms floor | — | 0.289 ms floor |

At 2.4–2.9 GHz, v2 fast path is roughly 63–70 SIMD instructions per 4-row `g` step
(≈8 rows×2 tokens decoded per pair); dense lands around 0.32–0.42 ms (**≈170–220
GB/s** estimated), and gated around 0.06–0.10 ms (**≈110–190 GB/s** estimated). These
are estimates only; silicon measurement is pending.

### Bench fixes from `LN-REV-MICRO1`

- `relu2_w2_v2_bench.hip` reads `db.err` after `relu2_launch_bitmask_build` and before
  the parity memset; any builder error fails the point (`build_err=%u`).
- Build-kernel timing launches the 64 MiB flush kernel before every timed build and
  records events around only the build launch.
- Adds `s=1.00`, prints `dense_gbps`/`gated_gbps`, and keeps the v1 RESULT keys.

## Verification (host)

All host compiles/tests pinned to CPU 11 with `nice -n 19 ionice -c 3 taskset -c 11`;
non-ASan runs use `ulimit -v 524288`.

| Build | Command (summary) | Result | Checks | Peak RSS |
|---|---|---|---|---|
| GCC 16.2.1 | `g++ -O2 -std=c++20 -Wall -Wextra -Wpedantic -Wshadow -Werror -ffp-contract=off -fno-fast-math -mfma -I. test_relu2_w2_v2_host.cpp -o test_gcc` then `bash -c 'ulimit -v 524288; exec ./test_gcc'` | PASS | 3606/3606 | 15,864 KiB |
| Clang 23.1.8 | same flags with `clang++` | PASS | 3606/3606 | 15,476 KiB |
| Clang UBSan | same + `-fsanitize=undefined -fno-sanitize-recover=all` | PASS | 3606/3606 | 16,100 KiB |
| Clang ASan+UBSan | same + `-g -fsanitize=address,undefined -fno-sanitize-recover=all` | PASS | 3606/3606 | 43,668 KiB |

ASan reserves a ~15 TiB shadow mapping, so it cannot run under `ulimit -v 524288`
(verified: `ReserveShadowMemoryRange failed`). It was run with the same CPU/priority
pin without the virtual-memory cap; peak RSS was 43.7 MiB, well under the 250 MiB
budget. GCC, Clang, and ASan+UBSan sweep outputs matched line-for-line except the RSS
line; UBSan passed all 3,606 checks.

Full sweep output (zero diffs/errors on all four builds):

```
HOST_SWEEP M=4 U=36 s=0.00 ref_vs_v2d=0 ref_vs_v2g=0 v2d_vs_v2g=0 err_ref=0 err_v2d=0 err_v2g=0
HOST_SWEEP M=4 U=36 s=0.50 ref_vs_v2d=0 ref_vs_v2g=0 v2d_vs_v2g=0 err_ref=0 err_v2d=0 err_v2g=0
HOST_SWEEP M=4 U=36 s=0.70 ref_vs_v2d=0 ref_vs_v2g=0 v2d_vs_v2g=0 err_ref=0 err_v2d=0 err_v2g=0
HOST_SWEEP M=4 U=36 s=0.85 ref_vs_v2d=0 ref_vs_v2g=0 v2d_vs_v2g=0 err_ref=0 err_v2d=0 err_v2g=0
HOST_SWEEP M=4 U=36 s=0.90 ref_vs_v2d=0 ref_vs_v2g=0 v2d_vs_v2g=0 err_ref=0 err_v2d=0 err_v2g=0
HOST_SWEEP M=4 U=36 s=0.95 ref_vs_v2d=0 ref_vs_v2g=0 v2d_vs_v2g=0 err_ref=0 err_v2d=0 err_v2g=0
HOST_SWEEP M=4 U=36 s=1.00 ref_vs_v2d=0 ref_vs_v2g=0 v2d_vs_v2g=0 err_ref=0 err_v2d=0 err_v2g=0
HOST_SWEEP M=1 U=10 s=0.00 ref_vs_v2d=0 ref_vs_v2g=0 v2d_vs_v2g=0 err_ref=0 err_v2d=0 err_v2g=0
HOST_SWEEP M=1 U=10 s=0.50 ref_vs_v2d=0 ref_vs_v2g=0 v2d_vs_v2g=0 err_ref=0 err_v2d=0 err_v2g=0
HOST_SWEEP M=1 U=10 s=0.70 ref_vs_v2d=0 ref_vs_v2g=0 v2d_vs_v2g=0 err_ref=0 err_v2d=0 err_v2g=0
HOST_SWEEP M=1 U=10 s=0.85 ref_vs_v2d=0 ref_vs_v2g=0 v2d_vs_v2g=0 err_ref=0 err_v2d=0 err_v2g=0
HOST_SWEEP M=1 U=10 s=0.90 ref_vs_v2d=0 ref_vs_v2g=0 v2d_vs_v2g=0 err_ref=0 err_v2d=0 err_v2g=0
HOST_SWEEP M=1 U=10 s=0.95 ref_vs_v2d=0 ref_vs_v2g=0 v2d_vs_v2g=0 err_ref=0 err_v2d=0 err_v2g=0
HOST_SWEEP M=1 U=10 s=1.00 ref_vs_v2d=0 ref_vs_v2g=0 v2d_vs_v2g=0 err_ref=0 err_v2d=0 err_v2g=0
```

Additional host checks:
- All 4096 `(sc, nib)` pairs: `v2_weight_bits` and `host_table_weight` bit-equal
  `weight_from_panel` with matching error bits; fast path (1..252) bit-equal and
  error-free; explicit E2M1/E8M0 edges (0, 0xFE overflow ±Inf, 0xFF qNaN, nibble 8
  +0 canonicalization, ±2^-128 subnormal).
- Signed-zero dense-replay cases: active underflow produces leaf `-0`. With a skipped
  positive weight the dense result is `+0`, with a skipped negative weight `-0`;
  gated matches both bitwise (`0x00000000` / `0x80000000`).
- Force mask / NaN / Inf: scale 0xFF with all-zero mid forces the group active and
  yields qNaN + `kErrScaleNaN|kErrNonFiniteCompute`; scale 0xFE nibble 7 yields +Inf
  and `kErrNonFiniteCompute`; NaN/±Inf/`-0.0` inputs match dense error bits and bits.
- Special-scale fuzz (0x00/0x01/0x7E/0xFE/0xFF/random across N=64,K=96, 6 seeds):
  dense, v2 dense, v2 gated bitwise/error-equal.
- C=1..4 chunks, mixed-C route table (U=4), N=32/64/96/160/256, K=32/64/96/160/2400/8192
  (max G=256), kNoExpert entry, launch/route/dim validators, pack/unpack equivalence
  and full-geometry byte/alignment checks.

Mock HIP host-syntax check (temporary stub in `/tmp/mock_hip`, no hipcc/GPU):

```
clang++ -x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -I<tmp-mock> -I. \
  -Wall -Wextra -Wpedantic -Wshadow -Werror relu2_w2_v2_gfx1151.hip
clang++ -x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -I<tmp-mock> -I. \
  -Wall -Wextra -Wpedantic -Wshadow -Werror relu2_w2_v2_bench.hip
```

Both returned 0 with no warnings.

## Constraint status

- Wave32: compile-time guard + kernel entry check; `__shfl_xor(..., 32)` and
  `-mno-wavefrontsize64` required in build command.
- LDS: static **8 KiB** in dense/gated kernels (`4*4*128*4 B`), **4 KiB** builder;
  well under 32 KiB.
- VGPR: not measured here (hipcc forbidden). Design pressure: 3×`Acc4<2>` = 24
  accumulators for the C=2/4 chunk path + ~25–35 working registers; fast/slow branches
  share the same temporaries. Must be confirmed `<=64` by the audit command.
- Spills/scratch: no local arrays with dynamic indexing (template loops carry guarded
  `#pragma unroll`), no recursion, no dynamic stack; must be confirmed zero by audit.
- FP64: none in spec/kernel device code (`rg double` on both files = 0 hits).
- `hipLaunchCooperativeKernel`: 0; `hipDeviceReset`: 0.
- Peak host+GPU estimate for bench: GPU buffers = 138,608,468 B = **132.19 MiB**
  (`v2` weights 70.50 MB + 64 MiB flush + outputs/mid/lists), host upload vectors
  <4 MB, host test RSS 16–44 MiB ⇒ peak < ~180 MiB (<250 MiB).

## GPU build and audit commands

```bash
cd work/relu2-bitmask-w2-v2

hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off \
  -fno-fast-math -fno-gpu-flush-denormals-to-zero \
  -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
  --offload-arch=gfx1151 -I. -o relu2_w2_v2_bench relu2_w2_v2_bench.hip

python3 <repo>/kernels/tests/audit_isa.py gfx1151 relu2_w2_v2_bench -v

./relu2_w2_v2_bench --reps 10 --warmup 2 --flush-mb 64
```

Expected audit rows: wave32, `vgpr_spill_count=0`, `sgpr_spill_count=0`,
`private_segment_fixed_size=0`, builder `group_segment_fixed_size=4096`, dense/gated
`group_segment_fixed_size=8192`.

## Files

- `relu2_w2_v2_spec.hpp` — layout, packing, validators, exact weight helpers
  (branchless + normal-scale fast), canonical host reference, host v2 simulation.
- `relu2_w2_v2_gfx1151.hip` — v2 dense, gated, and bitmask builder kernels + launch
  helpers.
- `relu2_w2_v2_bench.hip` — cold-L2 AB/BA bench with parity gate, builder-error check,
  cold build timing, GB/s fields, s=1.00.
- `test_relu2_w2_v2_host.cpp` — host parity/spec/edge test (3,606 checks).
- `REPORT.md` — this report.
