# Fused W1 + tanh-clamped squared-ReLU + bitmask (gfx1151)

## Result

Built `w1_relu2_fused_bench`, a cold-cache AB/BA microbenchmark and bit-exact
parity harness for Mistral 5 Flash routed MXFP4 `W1` (`up_proj`, TP-3 shard
`N=2400`, `K=1536`, `1,958,400 B/expert`, `70.50 MB` across `U=36`) on
gfx1151 (RDNA 3.5, wave32).

The fused kernel computes the W1 dot product, applies the tanh-clamped
squared-ReLU and writes `mid`, then emits `active_mask` and `force_mask` with
wave32 `__ballot_sync` in the same epilogue. This removes the separate
`bitmask_build` kernel launch and its second read of `mid`.

Verified here on CPU 4 with GCC, Clang, UBSan, ASan+UBSan, mock HIP host and
device syntax checks, and an offline ROCm clang gfx1151 device-only ISA audit.
No `hipcc` build, no GPU execution and no silicon timing were run here because
the task containment rules forbid `hipcc` and GPU access. Expected bandwidth
and round savings below are modeled estimates, not measurements.

## Files

- `w1_relu2_fused_spec.hpp`: MXFP4 decode identical to `relu2_w2_v2_spec.hpp`
  (including scales `0`, `253..255`), deterministic FP32 tanh/relu2, lossless
  dense to coalesced layout pack/unpack, ABI-identical route table helpers,
  launch validators, canonical CPU reference, and the standalone
  `relu2_w2_v2` bitmask mask reference.
- `w1_relu2_fused_gfx1151.hip`: wave32 fused W1 kernel, unfused W1 kernel,
  standalone bitmask builder (unfused baseline), and launch helpers.
- `w1_relu2_fused_bench.hip`: standalone benchmark with CPU-vs-GPU and
  unfused-vs-fused bit-exact parity gate, special-scale/special-value phase,
  AB/BA cold-flush timing, standalone builder timing, and compile-time MiB
  budget.
- `test_w1_relu2_fused.cpp`: host edge, proof, negative-control, small C=1..4,
  special-scale and full Flash geometry suite.
- `mock_hip/hip/hip_runtime.h`: host/device mock HIP header for syntax checks.
- `run.sh`: one-command pinned verification (GCC, Clang, UBSan, ASan+UBSan,
  mock HIP host/device, offline gfx1151 ISA audit).
- `REPORT.md`: this report.

## Exactness contract

### Geometry and lossless layout

Per routed expert TP-3 shard:

- `N_w1 = 2400 = 75 * 32` output neurons (`NG=75`, matches W2 `K` groups).
- `K_w1 = 1536 = 48 * 32` latent input dimensions (`G=48` MXFP4 blocks).
- Nibble bytes `2400 * 1536 / 2 = 1,843,200`; scale bytes `2400 * 48 =
  115,200`; total `1,958,400 B/expert` (`36 * 1,958,400 = 70,502,400 B`).

The native MXFP4 nibbles and UE8M0 scale bytes are only permuted. For neuron
group `ng` (`0..74`), K block `b` (`0..47`), and lane `l` (`0..31`), neuron
`n = 32*ng + l` stores its 16 nibble bytes for block `b` contiguously at
`((ng*G + b)*32 + l)*16` (sequential nibbles: nibble `j` at bit `4*j`), and
its scale byte at `(ng*G + b)*32 + l`.

A wave32 task owns one `(route entry, neuron group)` pair. Each lane loads one
aligned 16 B `uint4` per block, so a wave issues one coalesced 512 B
`global_load_b128` burst per block plus a coalesced 32 B scale load. Every
loaded 16 B weight word is shared across all active tokens of the entry
(`C=1..4`). `x` is loaded as 4-float 16 B broadcast chunks (all lanes read
the same address) and reused by all 32 neurons. Offline gfx1151 assembly
contains 56 `global_load_b128` instructions, 0 LDS instructions, and 0 private
or group segment bytes.

### Decode

`w1_weight_bits`, `w1_weight_fast_bits`, `weight_from_panel` and
`decode_e2m1_f32` reproduce the `relu2_w2_v2_spec.hpp` bit patterns exactly:

- E2M1 `nibble 0` and `8` canonicalize to `+0.0f`.
- Scale `0` applies the FTZ-immune two-step `2^-64 * 2^-63` multiply.
- Scale `255` yields canonical qNaN `0x7FC00000` and sets `kErrScaleNaN`.
- Scales `253` and `254` overflow to `+-Inf` for large magnitudes and set
  `kErrNonFiniteCompute` when the decoded weight is non-finite.
- Scales `1..252` take the finite path.

Exhaustive test over all `256 * 16 = 4096` `(scale, nibble)` pairs reports
`mismatches=0`.

The hot kernel loop uses a register warp-shuffle table: each lane holds the
canonical E2M1 bits for nibble `lane & 15`, and each nibble does one
`ds_bpermute` shuffle lookup plus one strict multiply by the power-of-two
scale. If any lane in a wave sees scale `0` or `253..255`, the whole wave
takes the exact `w1_weight_bits` slow path for that block. The fast table and
multiply path were proven equal to the slow path for all nibbles and all
`1..252` scales.

### Dot reduction

Fused and unfused W1 kernels share the same templated body and both accumulate
`acc[t] = w1_fma(weight[k], x[t, k], acc[t])` in strict ascending `k` order
within one thread. The CPU reference uses the same order and strict `fmaf`.
`-ffp-contract=off -fno-fast-math` plus `__fmaf_rn` / `__fadd_rn` /
`__fmul_rn` / `__fdiv_rn` on device keep the reduction and activation
bit-identical across host and GPU. The offline device metadata reports
`amdhsa_float_denorm_mode_32 3` (IEEE), `amdhsa_ieee_mode 1`.

### Activation formula

`research128/obl/public/parent-params.json` has `"ffn_type": "squared_relu"`
and `"squared_relu_tanh_clamp_scale": 16.0`. `research128/public/official-moe.txt`
defines:

```python
clamped = clamp_scale * torch.tanh(input.float() / clamp_scale)
clamped = clamped.to(input.dtype)
return torch.relu(clamped).square()
```

The Triton path in `research128/public/official-mlp.txt` uses
`tl.maximum(0.0, clamped, tl.PropagateNan.ALL)` before squaring. This task's
`mid` contract is F32 (the W2 v2 kernels consume F32 `mid`), so no BF16 cast
is inserted. The implemented formula is:

- `c = 16 * tanh(y / 16)` (strict multiply by `0.0625f`, then strict `* 16`).
- `r = (c > 0.0f) ? c : +0.0f`, with NaN propagating as canonical `0x7FC00000`.
- `a = r * r`.

Special values are exact and covered by tests:

| `y` | `mid` result |
|---|---|
| `+0.0`, `-0.0`, negative finite | `+0.0` (`0x00000000`, never `-0.0`) |
| `NaN` (quiet, signaling, negative payload) | `0x7FC00000` |
| `+Inf`, large positive finite | `256.0f` (`0x43800000`) |
| `-Inf`, large negative finite | `+0.0` |

`tanh` is a shared deterministic FP32 implementation using a degree-17 odd
polynomial on `[0, 0.5)`, a Cody-Waite `exp(-2x)` with double-float `TwoSum`
and quotient residual correction on `[0.5, 9.02)`, and saturation to `1.0f`
for `|x| >= 9.02`. It does not call libm `tanhf`, which is required for
bit-exact CPU/GPU parity. Measured over 400,015 sampled points and boundaries,
maximum ULP difference is 1 against both double-rounded tanh and glibc
`tanhf`; special values are exact; the activation never emits `-0.0`.

### Masks and error flags

For each route entry `z` and neuron group `g in 0..74`:

- `active_mask[z][g]` is the wave32 ballot of `mid[row_t, 32*g + lane] != 0.0f`
  ORed across the entry's active tokens.
- `force_mask[z][g]` is the per-expert static force replay mask
  `force_static[eid][g]` (non-finite W2 columns) OR the ballot of non-finite
  or `-0.0f` activation values. The activation never emits `-0.0f`, so the
  `-0.0f` rule is defensive and host-tested.
- `active_mask | force_mask` is bit-identical to the
  `relu2_w2_v2` standalone `bitmask_build` mask
  `ballot(mid != 0.0f) | force_static[eid][g]`.

`d_err` uses the W2 v2 bit definitions: `kErrScaleNaN`, `kErrNonFiniteInput`,
`kErrNonFiniteCompute`, `kErrExpertOob`, `kErrLaunchContract`, `kErrRouteTable`,
`kErrInvalidDim`. Fused and unfused kernels compute the same error bits; the
unfused baseline also runs the same route/dim/launch validation in its
standalone builder.

## Kernel and benchmark structure

- Fused and unfused W1 launch geometry: `grid = (ceil_div(NG,4), U, 1)`,
  `block = 128` (4 waves). Wave task `(z=blockIdx.y, ng=blockIdx.x*4+wave)`
  handles one neuron group and one route entry.
- Each block prefetches the next block's `uint4` weights and scale byte before
  processing the current block. Inside a block, the 32 k values are processed
  as eight 4-float chunks; one `uint4` x load per token feeds four nibbles and
  FMAs per token.
- The hot chunk loop carries `#pragma unroll 1` on the 8-chunk loop. This is
  required by the VGPR budget: full unrolling of all chunk loads let the
  compiler hoist all eight x chunks and produced 248 VGPRs; capping that loop
  gives 63 VGPRs with 0 spills. This is a measured codegen trade-off, not a
  default choice.
- The fused epilogue writes `mid` for every active token, then lane 0 writes
  `active_mask` and `force_mask` from two `__ballot_sync(0xFFFFFFFFull, ...)`
  results. No extra `mid` read or second kernel launch occurs.
- Unfused baseline = `w1_relu2_unfused_kernel` + `w1_bitmask_build_kernel`,
  timed together. The builder launches one wave per route entry, scans `mid`
  per 32-neuron group, and writes `active_mask` and `force_mask` using ballots.
  Standalone builder time is also measured as `build_ms`.
- Benchmark sweep: `(M=4,U=36)` and `(M=1,U=10)` at
  `s in {0.00, 0.70, 0.85, 0.90}`. Weights are positive or negative-nibble per
  neuron with all-positive finite x so exactly `round(s*2400)` neurons per
  expert activate to `+0.0f` and the rest stay strictly positive. The bench
  verifies the exact zero count and active-mask popcount per point.
- `--flush-mb` defaults to 64 and is capped at 128 (values above 128 are
  rejected). Every timed launch, including the standalone builder timing, is
  preceded by the flush kernel and `hipDeviceSynchronize()`.
- Arms alternate AB/BA per rep. Medians and means are printed; `saved_ms` is
  `unfused_ms - fused_ms`.
- Parity gate per sweep point and per special phase:
  `mid`, `active_mask`, `force_mask`, `d_err` CPU oracle vs unfused GPU and
  fused GPU, direct unfused-vs-fused comparison, and
  `(active | force) == relu2_w2_v2` standalone mask reference. Special phase
  injects scales `0, 253, 254, 255`, overflow nibbles, canonical nibbles
  `0/8`, and x values `+0, -0, denormal, NaN, sNaN, +Inf, -Inf` for both
  `(M=4,U=36)` and `(M=1,U=10)`.
- RAII `DeviceBuffers` and `EventPair` own every `hipMalloc` and `hipEvent`,
  calling `(void)hipFree(...)` / `(void)hipEventDestroy(...)` on all exit paths.

## Host and offline verification

`bash run.sh` (all normal commands pinned to CPU 4 with
`ulimit -v 1048576 && nice -n 19 ionice -c 3 taskset -c 4`) ends with:

```
HOST_LOGS_MATCH gcc clang ubsan asan
MOCK_HIP_SYNTAX_PASS host device kernel bench
ISA_AUDIT kernels=4 wave32=4 max_vgpr=63 max_sgpr=66 spills=0 scratch=0 f64=0 lds=0 global_load_b128=56 private_segment_zero=4 group_segment_zero=4
VERIFY_PASS
```

ASan note: AddressSanitizer reserves roughly a 16 TB shadow mapping and
cannot start under the 1 GiB virtual-memory cap. ASan keeps the CPU 4, nice
and ionice pin, with `ulimit -v unlimited` when the hard limit allows it, or
through a transient user service when the parent shell hard limit is 1 GiB.
Its output is byte-identical to the GCC, Clang and UBSan logs.

Host suite output (identical across GCC 16.2.1, Clang 23.1.8, Clang UBSan and
Clang ASan+UBSan):

```
DECODE pairs=4096 mismatches=0 special_scale_flags_ok=1
ACTIVATION specials_ok=1 max_ulp_double=1 max_ulp_libm=1 neg_zero=0 hash_tanh=0x3f46d5d7f70ad7f2 hash_relu2=0x18c041085a4284cd
PACK small_mismatches=0 flash_mismatches=0 flash_bytes=1958400
SMALL N=128 K=128 U=12 mid_elems=5120 C1to4_mismatch=0 ref_dense_mismatch=0 w2_mask_mismatch=0 err=0
NEGATIVE_CONTROLS ok
SPECIAL_SCALES err=0x0e scale_nan=1 input_nf=1 compute_nf=1 mid_nan=1 mid_zero=1 no_negzero=1 mask_mismatch=0
FULL M=1 U=10 N=2400 K=1536 s=0.85 rows=10 active_bits=3600 mask_mismatch=0 err=0
FULL M=4 U=36 N=2400 K=1536 s=0.85 rows=40 active_bits=12960 mask_mismatch=0 err=0
ALL_TESTS_PASS
```

Negative controls cover reserved/empty/out-of-range/sentinel route entries,
invalid `M/N/K/U` dimensions, wrong block and grid geometry, misaligned `x`
and nibble pointers, builder grid checks, static force propagation, and
W2 mask helper `-0.0f` separation.

Offline gfx1151 device-only compile (ROCm clang 22.0.0.rocm, no `hipcc`, no
GPU; command in `run.sh`):

| Kernel | VGPR | SGPR | Wave | Spills | Scratch | Private seg | Group seg |
|---|---:|---:|---:|---:|---:|---:|---:|
| `w1_relu2_fused_kernel` | 63 | 66 | 32 | 0 | 0 | 0 | 0 |
| `w1_relu2_unfused_kernel` | 62 | 54 | 32 | 0 | 0 | 0 | 0 |
| `w1_bitmask_build_kernel` | 22 | 32 | 32 | 0 | 0 | 0 | 0 |
| `w1_flush_kernel` | 6 | 9 | 32 | 0 | 0 | 0 | 0 |

Maximum VGPR is 63 (<= 64). Device assembly has 0 f64 instructions, 0
`ds_read`/`ds_write`, 0 `scratch_` references, 42 `ds_bpermute` shuffle
lookups/reductions, and 56 `global_load_b128` loads. `#error` guards
wave64 device builds; `wave32_ok_dev()` also flags a launch-contract error
at runtime if a non-wave32 wavefront ever reached the kernel.

A temporary host harness also ran the exact benchmark fixture generator
across all eight sweep points and both special points: zero counts and active
popcounts matched the target `s` exactly, special `d_err` was `0x0e` on both
configs, `w2_ref` mismatches were 0, and no `-0.0f` appeared. The harness was
deleted during cleanup; the permanent suite and bench parity gate cover the
same contracts.

## Peak memory budget

Compile-time constants in `w1_relu2_fused_bench.hip` enforce
`kGpuTotalMax + kHostBound < 200 MiB` via `static_assert`. Worst case is
`--flush-mb 128`.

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
| **GPU total** | **205,163,840 (195.659 MiB)** |

| Host live bound | Bytes |
|---|---:|
| packed expert (nibbles + scales) | 1,958,400 |
| oracle mid + readback mid + unfused mid snapshot | 1,152,000 |
| six mask vectors (`active`/`force` x oracle/read/unfused) | 72,000 |
| static force upload copy | 10,800 |
| x | 24,576 |
| route | 320 |
| W2 mask reference | 12,000 |
| small vector/scalar slack | 4,096 |
| **Host bound** | **3,234,192 (3.084 MiB)** |

Total worst case: **208,398,032 B = 198.744 MiB**, under 200 MiB with
1.256 MiB margin. With default `--flush-mb 64`: **134.744 MiB** total.

## Expected performance (modeled, not silicon-measured here)

Reference gfx1151 measured DRAM bandwidth is about 212 to 215 GB/s. The target
coalesced uint4 kernel is memory-bound: per 4-k chunk and 4 tokens it issues
four 16 B broadcast x loads, eight nibble shuffle lookups, four scale
multiplies and sixteen FMAs, plus one coalesced 512 B weight burst per block.
Offline assembly uses `v_dual_fmac_f32` dual issue heavily. The modeled compute
issue time is below half the DRAM time at 2.5 GHz, so the expected result is
90 to 96 percent of measured DRAM bandwidth, i.e. above 190 GB/s.

| Achieved weight bandwidth | M=4,U=36 layer | M=1,U=10 layer | 36 MoE layers at M=4,U=36 |
|---:|---:|---:|---:|
| 190 GB/s (target floor) | 0.3711 ms | 0.1031 ms | 13.358 ms/round |
| 195 GB/s | 0.3616 ms | 0.1004 ms | 13.016 ms/round |
| 200 GB/s | 0.3525 ms | 0.0979 ms | 12.690 ms/round |
| 205 GB/s | 0.3439 ms | 0.0955 ms | 12.381 ms/round |
| 212 GB/s (roofline) | 0.3326 ms | 0.0924 ms | 11.972 ms/round |

Per-round W1 weight traffic at `U=36, M=4` is
`36 layers * 70,502,400 B = 2,538,086,400 B` (2.538 GB). The fused epilogue
adds only two ballots and two lane-0 stores per wave; its extra time is
negligible versus the removed pass.

Expected `bitmask_build` savings from the reference W2 run log
(`build_ms` 0.07087 to 0.07138 ms/layer at M=4,U=36):

- M=4,U=36: 0.071 ms/layer -> ~0.000 ms/layer fused, saving about
  **0.071 ms/layer and 2.556 ms/round across 36 MoE layers**.
- M=1,U=10: reference builder about 0.052 ms/layer, saving about
  **1.87 ms/round** across 36 layers if every layer is M=1,U=10.
- The bench prints measured `build_ms`, `saved_ms`, `unfused_ms`, `fused_ms`
  and `fused_gbps` on the target host so the silicon values replace these
  estimates directly.

## Trade-offs and limitations

- No `hipcc` build, link, GPU execution or silicon timing was performed here.
  The offline device-only compile and ISA audit replace only the compiler-level
  checks; the benchmark must be built and run on the separate dev build host.
- `tanh` is a deterministic shared FP32 implementation rather than libm
  `tanhf`, to make CPU-vs-GPU `mid` parity exact. It is within 1 ULP of double
  and glibc `tanhf` on the sampled sweep, but it is not claimed bit-identical
  to libm.
- Activation uses the F32 rounding point (no BF16 cast). If the production
  pipeline requires BF16 materialization of `clamped` before ReLU/square
  (compile-b LN106), that is a separate contract change and would need its own
  parity tests.
- `active_mask` carries runtime nonzero bits and `force_mask` carries static
  force replay bits plus non-finite/`-0.0f` guards. Their OR matches the W2 v2
  standalone builder mask, not `active_mask` alone.
- Maximum VGPR is 63 of 64, so any kernel edit requires rerunning the offline
  ISA audit. The 8-chunk loop uses `#pragma unroll 1` to stay under the cap.

## Target build and run

Run on the dev build host, never on a compute node:

```bash
hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off \
  -fno-fast-math -fno-gpu-flush-denormals-to-zero \
  -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
  --offload-arch=gfx1151 -I. -o w1_relu2_fused_bench w1_relu2_fused_bench.hip

./w1_relu2_fused_bench --reps 10 --warmup 2 --flush-mb 64
```

The run prints one `RESULT` line per `(M,U,s)` point, two `SPECIAL` lines,
and `SWEEP_END parity=PASS`. Any parity mismatch or nonzero `d_err` diff
returns exit code 1.
