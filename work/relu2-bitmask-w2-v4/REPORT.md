# relu2_w2_v4 implementation report

Status: host-verified (GCC, Clang, Clang UBSan, Clang ASan+UBSan), offline
ROCm Clang 22.0.0 host+device compiled and device-ISA audited. No `hipcc`, GPU
binary, `ssh`, `scp`, or `hw-runs/` execution was performed. All deliverables
live under untracked `work/relu2-bitmask-w2-v4/`; no tracked repo file or study
artifact was modified. Target-silicon timing is an analytic projection pending
the dev-build-host cross-compile and framework-3 run.

## Files

- `relu2_w2_v4_spec.hpp`: layout, exact weight helpers (fast normal-scale and
  exact special-scale), layout validators, route compaction, packer with
  force/safe/`all_scales_normal` metadata, host builder with balanced pair
  order, canonical native-dense reference, packed-dense reference, gated
  reference.
- `relu2_w2_v4_gfx1151.hip`: wave32 dense kernel, gated kernel, parallel
  bitmask/list/order builder, host launch helpers.
- `relu2_w2_v4_bench.hip`: two-pass CPU-vs-GPU parity gate (SPECIAL and FAST
  fixtures), dense-vs-gated bit parity on every sweep point, AB/BA interleaved
  cold-MALL timing (64 MiB flush + sync before every timed launch, 2 warmup +
  10 reps), 200 MiB peak-allocation guard.
- `test_relu2_w2_v4.cpp`: host suite (exhaustive weight/scale helpers, layout
  and metadata, route/builder/order, tree/bitonic, parity fixtures, 24-case
  shape/sparsity sweep, signed-zero guard proof, negative controls, mutation
  coverage).
- `REPORT.md`: this file.

## 1. Measured v3 bottlenecks being attacked

Source of truth: `research128/hw-runs/relu2_w2_v3_bench/run.log` and
`relu2_w2_v3/audit.log`; DRAM ceiling `243.60 GB/s`; geometry `N=1536, K=2400,
G=75, M=4, U=36` (payload `70,502,400 B`; v3 weight traffic `78,336,000 B`
because `C=2` entries replayed the weight tile).

| Point (v3 silicon) | Time | Payload BW | Traffic BW | Gap |
|---|---:|---:|---:|---|
| M=4,U=36 dense | 0.542 ms | 130.1 GB/s | 144.5 GB/s | 59.3% of 243.6 GB/s ceiling |
| M=4,U=36 gated s=0.50 | 0.635 ms | 61.7 GB/s | 70.4 GB/s | slower than dense (`0.854x`) |
| M=4,U=36 gated s=0.85 | 0.311 ms | 47.8 GB/s | 54.4 GB/s | 22.3% of ceiling |
| M=4,U=36 gated s=0.90 | 0.244 ms | 46.1 GB/s | 51.8 GB/s | 12.6 MB at 180 GB/s would be 0.070 ms |
| M=4,U=36 gated s=0.95 | 0.157 ms | 46.5 GB/s | 51.2 GB/s | 8.0 MB at 150 GB/s would be 0.053 ms |
| M=1,U=10 dense | 0.177 ms | 110.6 GB/s | 110.6 GB/s | 45.4% of ceiling |
| Builder (v3) | 0.0132-0.0172 ms | - | - | 3 mask iterations + compaction |

Root causes proved from v3 source and ISA audit (`VGPR=90/93`, `LDS=8192/8192`,
`BPERMUTE=128/128`, zero spills):

1. **Dense decode + register pressure.** v3 mapped a wave to 16 neurons x 2
   row halves (32 rows/lane, 32 accumulators). Each group loaded one uint4
   nibble word and *two* uint4 scale words per lane, then ran per-8-row
   `v3_scale_word_bad` branches and per-nibble `v3_weight_fast_bits` branch
   logic (`m==0`, `m==1`, `m>=2`) across 32 rows. Scale loads were duplicated
   across 16 neurons in the same wave (16x L1 request amplification for scales).
   High VGPR plus a branchy 32-weight inner loop capped issue efficiency.
2. **Gated divergence and C>1 replay.** v3 lanes were neurons, so each lane
   followed its own active-group list (`cnt` and `g` differed across lanes).
   At `s=0.50` the wave still executed the max active-list length under partial
   exec masks and replayed weights for `C=2` entries, making gated slower than
   dense despite 44% fewer bytes. At `s=0.85-0.95`, short lists left waves
   mostly masked while paying the same per-group decode branches.
3. **M=1,U=10 parallelism.** v3 launched 120 CTAs x 4 waves = 480 waves =
   only 6 waves/SIMD (40 CUs x 2 SIMD32). With one group load in flight per
   wave and 90-VGPR decode, LPDDR5X latency was not hidden (`110.6 GB/s`).

## 2. v4 design

### 2.1 Lossless layout (`relu2_w2_v4_spec.hpp`)

Same per-expert byte count as native MXFP4 and v3:
`N*K/2` nibble bytes + `N*(K/32)` scale bytes = `1,958,400 B` for N=1536,
K=2400.

- `kTileRows = 128`, `kRowsPerLane = 4`. Nibble chunk for
  `(group g, tile, neuron j, 32-neuron block)` is 64 bytes, 64-byte aligned:
  `off = ((g * (N/128) + tile) * 32 + j) * 64 + byte`.
  Byte `b` holds row `2b` in the low nibble and row `2b+1` in the high nibble.
  Lane `l` owns rows `4l..4l+3` and loads one aligned `uint16` at `chunk+2l`;
  32 lanes read 64 contiguous bytes (two full 32B sectors, zero waste).
- Scale layout `[g][n]` (same bytes as native). Lane `l` loads one aligned
  `uint32` at `g*N + tile*128 + 4l`; 32 lanes read 128 contiguous bytes.
- Chunk offsets are 64B aligned, so a gated load of one active `(g,j)` pair
  fetches only that neuron's two full sectors (no cross-neuron amplification).
- Extra metadata per expert (tiny, not payload): `force_masks[G]` (uint32,
  non-finite weight bits per neuron), `safe_min_exp[G*32]` (bytes, per-neuron
  underflow escalation threshold), and one `all_scales_normal` byte set by the
  packer iff every scale of the expert is in `[1, 252]`.
- Builder outputs per entry: `masks[G]`, `counts[32]`, compacted ascending
  `glists[32][G]`, and a 16-byte pair order `order[16]`.

Canonical arithmetic contract is unchanged from v3/`v3_spec.hpp`: per neuron
`j`, one strict `fmaf` chain over `g=0..G-1` (skipped zero inputs are exact
signed-zero additions protected by force/safe escalation), followed by
`tree_reduce32` with exact steps 16, 8, 4, 2, 1 (lower index first).

### 2.2 Block/wave mapping and Split-K over the 32-neuron tree

- Block = 256 threads = 8 waves; grid = `(N/128, 1, U)`.
- Wave `w` owns two neuron pair tasks `(j, j+16)`. Dense uses pairs
  `(w, w+8)`. Gated uses builder `order`: the 16 pairs are sorted by
  `pair_work = counts[j] + counts[j+16]` descending (id ascending tie-break)
  and snake-drafted across 8 waves (`d[w] + d[15-w]`), stored as
  `order[w*2+q]`.
- For each pair, two chains (`j` and `j+16`) run with all 32 lanes on the same
  neuron and same group list: **zero divergence within a wave** for gated.
- Chains combine as `a_j = add(chain_j, chain_{j+16})` (exact tree step 16) and
  store a `float4` per lane into shared memory `s_a[token][pair][128]`.
- After `__syncthreads()`, threads `0..127` load `a_0..a_15` for one row and
  reduce with steps 8, 4, 2, 1. This is bit-identical to `tree_reduce32`.
- `C == 2` fast entries decode each weight once and feed both tokens
  (`CT=2`); `C == 3/4` loop one token per pass. Checked entries always loop
  one token per pass.

### 2.3 Decode paths, exactness, error flags

- **Fast path (`expert_flags[eid] & 1`)**: all scales are in `[1,252]`.
  Weight = `E2M1_float(nibble) * 2^(sc-127)` using a 64-byte 16-entry E2M1
  table in global/L1 memory and strict GPU FP32 multiply (denorm mode 3). All
  16 E2M1 values are exact; nibble 0 and nibble 8 both map to canonical `+0`;
  `sc=1, nib=1` produces exact subnormal `0x00400000`. Host tests prove
  bit-identical output to `weight_from_panel` for all 4096 `(scale,nibble)`
  pairs in the fast domain (`1..252`). No per-word scale check in the inner
  loop; special-scale experts never take this path because the packer clears
  the flag for any scale `0` or `>=253`.
- **Checked path**: every weight uses `w4_weight_bits`, bit-identical to
  `weight_from_panel` for all 4096 pairs including scales `0,253,254,255`,
  subnormals, `-0.0`, overflow to `±Inf`, and canonical `0x7FC00000` for scale
  255. Sets `kErrScaleNaN` / `kErrNonFiniteCompute` exactly like v3.
- Both paths remember `kErrNonFiniteInput` on non-finite `mid`, and check final
  outputs for `kErrNonFiniteCompute`; `err_flag` is null/aligned-safe.
- `force_masks` (any non-finite weight at `(g,j)`) and per-neuron
  `safe_min_exp` escalation (any nonzero input with exponent field 0/255 or
  below safe threshold forces that neuron's all-group list) are carried over
  from v3, preserving signed-zero/NaN/subnormal dense-vs-gated equality.
- The builder sorts the pair order with a wave bitonic network (descending
  pair work, ascending pair id on ties; sentinel lanes 16..31) and writes
  `order[w*2+q]` in snake slots exactly matching the host builder.

### 2.4 Addressing / MLP details

- Dense `C=1` fast path (most blocks): `tile`, `neuron`, `eid`, `row` are moved
  to SGPRs via `__builtin_amdgcn_readfirstlane`; weight/x bases are uniform
  SGPR pointers and per-group addressing uses 32-bit VGPR offsets; three
  groups are prefetched per iteration to increase in-flight requests.
- Dense `C=2` fast path: SGPR weight bases + 32-bit offsets and VGPR x pointers,
  two groups prefetched; one decode feeds two token FMAs.
- Gated fast path: compacted ascending list, 3-group prefetch for `C=1`,
  2-group for `C=2`; `goff = g*N` fits in uint32 (N capped at `65536`).
- The 64-byte E2M1 LUT lives in global/L1 rather than LDS. This keeps kernel
  LDS allocation at exactly `16384 B` (no LUT init barrier) so four 8-wave
  blocks fit per CU when LDS is 64 KiB/CU.
- Per-lane loads are 2B nibble / 4B scale rather than 16B `uint4`. This is a
  deliberate trade: 32 lanes x 2B is a fully coalesced 64B (two 32B sectors)
  transaction per active neuron-group, whereas per-lane `uint4` (32 rows/lane)
  would force 32 accumulators/neuron or neuron-per-lane wave maps and bring
  back v3's VGPR pressure and gated divergence. The builder still uses one
  `global_load_b128` (`float4` mid load per 4 neurons).

## 3. Register / LDS / occupancy budget (offline ROCm Clang 22.0.0 audit)

ISA generated with:
`clang++ -O3 -DNDEBUG -std=c++20 -ffp-contract=off -fno-fast-math
-fno-gpu-flush-denormals-to-zero -Xclang -fdenormal-fp-math-f32=ieee
-mno-wavefrontsize64 --rocm-path=/usr --offload-arch=gfx1151
--offload-device-only -S relu2_w2_v4_bench.hip`

| Kernel | VGPR | SGPR | LDS (B) | Private/scratch | FP64 | Wave |
|---|---:|---:|---:|---:|---:|---|
| `relu2_w2_v4_dense_kernel` | 53 | 61 | 16384 | 0 / 0 | 0 | wave32, denorm 3 |
| `relu2_w2_v4_gated_kernel` | 59 | 52 | 16384 | 0 / 0 | 0 | wave32, denorm 3 |
| `relu2_bitmask_build_v4_kernel` | 24 | 41 | 1028 | 0 / 0 | 0 | wave32, denorm 3 |
| `relu2_flush_kernel` | 6 | 7 | 0 | 0 / 0 | 0 | wave32, denorm 3 |

Static instruction counts of the hot fast loops in final ISA (loop bodies
include all VALU/SALU/memory lines; VOPD lines count as one instruction):

| Loop | Instructions | Groups in body | Weights per wave | instr / weight |
|---|---:|---:|---:|---:|
| dense C=1 fast (uniform SGPR base) | 128 | 3 | 384 | 0.333 |
| dense C=2 fast | 114 | 2 | 256 | 0.445 |
| gated C=1 fast | 171 | 3 | 384 | 0.445 |
| gated C=2 fast | 141 | 2 | 256 | 0.551 |

Occupancy on gfx1151 (40 CU = 80 SIMD32, 16 wave32/SIMD cap = 32 waves/CU,
1536 VGPR/SIMD = 192 KiB, 64 KiB LDS/workgroup, 1024 threads/CU):

- Block = 256 threads = 8 waves; LDS = 16384 B.
- Blocks/CU limited by threads `1024/256 = 4` and (if 64 KiB LDS/CU)
  `65536/16384 = 4`: **4 blocks/CU = 32 waves/CU = 16 waves/SIMD (full wave
  occupancy)**. VGPR 53/59 rounds to <=64, and 16 waves x 64 = 1024 <= 1536
  VGPR/SIMD, so VGPR never limits occupancy.
- Waves in grid: `12 row tiles x U`.
  - M=4,U=36: 432 blocks = 10.8 blocks/CU -> resident 4 blocks/CU = 16
    waves/SIMD.
  - M=1,U=10: 120 blocks = 3 blocks/CU -> all 3 resident = 24 waves/CU = 12
    waves/SIMD (grid-limited; each block does two pair tasks per wave).
- MLP: dense C=1 depth-3 prefetch = 3 x 64 B nibble = 192 B/wave. M=4 resident
  waves = 1280 -> 246 KB in flight; M=1 = 960 waves -> 184 KB in flight. At
  500 ns LPDDR5X latency this sustains >350 GB/s, well above the 243.6 GB/s
  ceiling; C=2 depth-2 gives 128 B/wave (same 246 KB at 1280 waves).
- Builder: 256 threads, 24 VGPR, 1028 B LDS; mask stage identical to v3
  (~0.013-0.017 ms measured), plus one wave0 bitonic sort (15 shfl stages,
  ~0.1-0.2 us expected). Build timing projection ~0.016-0.018 ms.

## 4. Analytic performance projection vs targets

All values below are **projections**, not silicon measurements. They use exact
byte counts from the layout/v3 fixture generator and measured ISA instruction
counts. Actual numbers require the framework-3 run.

Exact traffic definitions used by v4 bench: `dense_bytes = U *
v4_total_bytes(N,K)`; `dense_traffic_bytes = dense_bytes + sum_z C_z*N*4`
(weights read once per entry because C=2 tokens share one pass; outputs added);
`gated_logical_bytes = act_neurons*(N/2) + act_groups*N + U*64 +
act_neurons` (same formula as v3); `gated_traffic_bytes = gated_logical_bytes +
sum_z C_z*N*4`.

| Point | Payload bytes | Actual traffic | Target | Ceiling floor @243.6 GB/s | Projection |
|---|---:|---:|---|---:|---|
| M=4,U=36 dense | 70,502,400 | 70,748,160 | >=190 GB/s payload, <=0.371 ms | 0.290 ms | ~0.32-0.37 ms (190-220 GB/s payload) |
| M=1,U=10 dense | 19,584,000 | 19,645,440 | >=175 GB/s payload, <=0.112 ms | 0.0806 ms | ~0.093-0.112 ms (175-210 GB/s) |
| M=4,U=36 gated s=0.50 | 39,182,118 | 39,427,878 | >=1.4x vs v4 dense | 0.162 ms | ~1.6-1.75x vs dense |
| M=4,U=36 gated s=0.85 | 14,875,756 | 15,121,516 | <=0.160 ms | 0.062 ms | ~0.10-0.13 ms |
| M=4,U=36 gated s=0.90 | 11,223,841 | 11,469,601 | <=0.120 ms | 0.047 ms | ~0.075-0.10 ms |
| M=4,U=36 gated s=0.95 | 7,284,658 | 7,530,418 | <=0.080 ms | 0.031 ms | ~0.05-0.07 ms |

Supporting arithmetic:

- Dense M=4,U=36 mix: 32 C=1 entries at 0.333 instr/weight + 4 C=2 entries at
  0.445 instr/weight -> ~0.346 instr/weight. Total scalar weights =
  36 x 1536 x 2400 = 132,710,400 -> ~45.9M wave instructions. At 0.371 ms
  that is ~124 G wave-instr/s (about 77% of the 80-SIMD x 2 GHz single-issue
  rate; VOPD dual-op lines are already counted as one instruction line, and
  actual clock/dual VALU issue gives headroom). The 243.6 GB/s ceiling would
  require ~159 G wave-instr/s, so dense is expected to approach, not exceed,
  the memory ceiling with this issue mix.
- Dense M=1,U=10: 10 C=1 entries -> 12.29M wave instructions; 175 GB/s target
  = 329 Gweights/s -> ~110 G wave-instr/s; 12 waves/SIMD with depth-3
  prefetch gives 184 KB in-flight, ~1.5x the bytes needed for 243.6 GB/s at
  500 ns.
- Gated M=4,U=36: 16 pair work is balanced by snake draft (host simulation of
  the actual benchmark route/pattern gives per-block max/mean wave work <=
  1.08 at s=0.85 and <=1.003 at s=0.50-0.70). Active pairs at s=0.50 are
  45,606 (32 C=1 entries ~84.2%, 4 C=2 entries ~15.8%), 70.05M active weights
  at ~0.462 instr/weight -> ~32.4M instructions; byte bound is 1.79x dense and
  issue bound at 2 GHz ~0.20-0.25 ms, giving expected speedup ~1.6-1.75x
  (target >=1.4x). At s=0.85/0.90/0.95 active weights are 21.8M / 14.6M /
  7.35M, so the <=0.16/0.12/0.08 ms targets require only ~94-96 GB/s traffic
  (39% of ceiling) with 16 waves/SIMD; fixed launch + reduction overhead
  (~10-15 us class from v3 s=1.00 0.0136 ms) remains the main risk at s=0.95.

## 5. Bench verification and sweep protocol

- Peak explicit GPU allocation: `fixed_gpu_bytes = 71,586,744 B` (includes
  36-expert nibbles/scales 70,502,400 B, force/safe/flags, 64 B LUT, mid,
  route, masks/counts/glists/order, two output buffers, err) + 64 MiB flush
  `67,108,864 B` + 8 MiB host reserve `8,388,608 B` = `147,084,216 B`
  = **140.27 MiB** (<200 MiB; guarded at runtime).
- Verification pass **SPECIAL** (`N=256, K=96, G=3, M=4, top_k=2, U=4`, route
  `{0,1,0,2,0,3,0,1}` -> C=4,2,1,1): scales include
  `0,253,254,255,1,2,120,127,252`; inputs include `+Inf`, canonical `qNaN`,
  `-0.0`, smallest subnormals, sparse zero rows; CPU canonical native-dense
  vs GPU dense vs GPU gated bit parity; GPU builder masks/counts/glists/order
  vs host builder; exact error-bit match (`err_cpu=14` expected nonzero).
- Verification pass **FAST** (same shape/route): normal scales
  `1,2,3,120,121,122,127,128,252`, all nibbles including 8/0, tiny normal and
  subnormal inputs, forced nibble 8 in group 0; checks fast path C=4/2/1,
  bounded finite outputs (`err=0`), builder parity.
- Sweep: M=4/U=36 and M=1/U=10, `top_k=10`, `s in
  {0,0.5,0.7,0.85,0.90,0.95,1.0}`; builder runs before each point; dense-vs-
  gated bit parity checked every point; AB/BA interleaved timed launches after
  a 64 MiB flush kernel + stream ordering; 2 warmup + 10 timed reps; separate
  build timing loop with flush before each rep.

## 6. Host test results

Commands (CPU 6 pinned, `nice -n 19 ionice -c 3 taskset -c 6`):

```
g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra \
  -Wpedantic -Wshadow -Werror -I. test_relu2_w2_v4.cpp -o test_gcc
clang++ -std=c++20 -O2 ... test_relu2_w2_v4.cpp -o test_clang
clang++ -std=c++20 -O1 -g -fsanitize=undefined -fno-sanitize-recover=all \
  -fno-omit-frame-pointer ... test_relu2_w2_v4.cpp -o test_ubsan
clang++ -std=c++20 -O1 -g -fsanitize=address,undefined \
  -fno-sanitize-recover=all -fno-omit-frame-pointer ... \
  test_relu2_w2_v4.cpp -o test_asan
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 ./test_asan
```

All four binaries exited 0 with empty stderr and byte-identical stdout:

```
TEST weight_combos=4096 fast_scales=252
TEST scale_words=21034
TEST pack_shapes=8 full_geometry_bytes=1958400
TEST route_builder_order entries=4 G=3
TEST tree_vectors=4096 bitonic_cases=2000
TEST parity_special diffs=0 err_cpu=14 err_dense=14 err_gated=14
TEST parity_fast diffs=0 err_cpu=0 err_dense=0 err_gated=0
TEST sweep cases=24 outputs=25600 diffs=0
TEST signed_zero_guard naive_bits=0x80000000 canon_bits=0x00000000
TEST mutation_coverage mutations=8 caught=8 mask=0xff
TEST negative_controls validators=ok err_bits=ok
TESTS_PASS
```

Coverage highlights: exhaustive 256x16 weight table vs fast and slow decoders;
21,034 scale-word bad-detection vectors; 8 pack/layout shapes plus full
`N=1536,K=2400` geometry (`1,958,400 B`, 64-byte chunk coverage/alignments);
route compaction/duplicate/OOB/reserved/mask/slot negative controls; builder
masks/counts/glists/order and pair-order permutation; 4,096 tree vectors and
2,000 bitonic-sort cases; 24 sweep cases (shapes N=128/256/384, K=32..160,
sparsities 0..1, C=1/2/3/4, normal and special scales) with 0 bit differences
and matching error bits; signed-zero proof where naive gated skipping yields
`0x80000000` while canonical+safe-guarded gated yields `+0.0`; 8 deliberate
mutations (sequential reduction, aliased LDS pair slots, wrong E2M1 decode,
cleared force mask, wrong scale shift, wrong expert flag, token overwrite,
wrong reduction order) all detected (`mask=0xff`); validator/launch/alignment/
max-N/shape error-bit controls.

Offline compiler checks (no `hipcc`, no GPU):

```
/usr/lib64/rocm/llvm/bin/clang++ -x hip -O3 -DNDEBUG -std=c++20 \
  -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math --rocm-path=/usr \
  --offload-arch=gfx1151 -c relu2_w2_v4_bench.hip -o /tmp/v4_bench_hostdev.o
/usr/lib64/rocm/llvm/bin/clang++ -x hip -O3 -DNDEBUG -std=c++20 \
  -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math --rocm-path=/usr \
  --offload-arch=gfx1151 -c relu2_w2_v4_gfx1151.hip -o /tmp/v4_kernel_hostdev.o
```

Both host+device object compiles succeeded warning-free; device-only `-S`
audit confirms 4x wave32, denorm mode 3, zero private/scratch/FP64, and the
register/LDS table above. `#if !defined(__HIP_DEVICE_COMPILE__)` is not used
to hide host helpers in the spec header, so host code in the HIP TU parses
during the device pass as in v3; destructors cast `(void)` on HIP cleanup
calls.

## 7. Exact cross-compile command (dev build host only)

```
hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror \
  -ffp-contract=off -fno-fast-math -fno-gpu-flush-denormals-to-zero \
  -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
  --offload-arch=gfx1151 -I. -o relu2_w2_v4_bench relu2_w2_v4_bench.hip
```

Run on framework-3 (never compile on compute nodes):
`./relu2_w2_v4_bench --reps 10 --warmup 2 --flush-mb 64` (peak 140.27 MiB).

## 8. Remaining risks / next levers after silicon measurement

- No silicon timing was possible under containment; all bandwidth numbers are
  projections. The closest margins are dense M=4 issue rate at >=190 GB/s and
  sparse gated s=0.95 fixed launch/reduction overhead.
- Per-lane `uint4` was intentionally traded for coalesced 64B/wave nibble
  loads; if silicon shows LSU/L1 pressure, next levers are (a) shared scale
  conversion across paired neurons in dense, (b) R=64/S=2 tiling for M=1 to get
  6 CTAs/CU, or (c) in-place LDS pair-partial reuse to lower VGPR further.
- Gated C>2 entries currently loop tokens (re-read weights); only verification
  uses C=4, benchmark M=4/U=36 uses C=1/2. Dense/gated parity for C=3/4 is
  covered on host simulation; if production routes have many C=3/4 entries,
  add a C=4 paired fast path.
- Builder adds a 15-stage wave bitonic sort to balance pair lists; host tests
  prove the order is a permutation with snake-draft placement and matches the
  host builder; actual build-time delta (~0.1-0.2 us) should be confirmed on
  silicon (v3 baseline 0.0132-0.0172 ms).
