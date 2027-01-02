# BF16 squared-ReLU W2 v2: uint4 coalesced + Split-K

## Result

Wrote the v2 dense and exact-zero gated BF16 squared-ReLU W2 kernels, host
specification, host test suite, mock HIP headers, and gfx1151 benchmark in
untracked `work/bf16-relu2-w2-v2/`. The layout is the lossless transpose
`W_col[k, n]` of native BF16 `W[n, k]` (zero bit modification). Every active
neuron row is read as 32 lanes x 16 B `uint4` = 512 contiguous bytes, widened
to FP32, and reused across T=1..4 tokens. A fixed S=16 Split-K tree order is
shared by both the dense baseline and the gated kernel.

**Verified here (host):** GCC 16.2.1, Clang 23.1.8, Clang UBSan, and Clang
ASan+UBSan all pass with identical logs: 65,536 BF16 patterns, 1,245,184
signed-zero/NaN proof probes, 732 sweep cases / 884,736 outputs with 0 bit
differences, full target parity at K=2432 (601 active) and K=7552 (1,844
active) with 0 differences, and malformed-input negative controls. Mock HIP
syntax checks pass for host and device passes.

**Additional offline device audit (no hipcc, no GPU):** ROCm Clang 22.0.0.rocm
compiled `bf16_relu2_w2_v2_bench.hip` for `--offload-arch=gfx1151
--offload-device-only` with strict flags and no warnings. All 17 emitted
kernels are wave32, FP32 denorm mode 3, zero private/group segment, zero
scratch, zero LDS, zero FP64; maximum VGPR is 51, maximum SGPR is 38. Weight
loads emit `global_load_b128 ... off slc dlc` (16 B streaming loads).

**Not run here:** `hipcc` build/link, real GPU execution, real-silicon timing,
[Local workflow details omitted.]
are modeled estimates, not measurements.

## Files

- `bf16_relu2_w2_v2_spec.hpp` - lossless layout packer and validator, active
  list builder, canonical Split-K reference, signed-zero/NaN proof helpers, and
  host simulator matching the GPU replay and reduction order.
- `bf16_relu2_w2_v2_gfx1151.hip` - dense uint4 Split-K kernel, gated uint4
  Split-K kernel, wave32 active-list builder, balanced Split-K reduction
  kernel, and launch helpers with `d_err` contract checks.
- `bf16_relu2_w2_v2_bench.hip` - standalone GPU benchmark over the required
  sweep, with cold-cache flush before every launch, AB/BA arm alternation,
  bit-exact dense vs gated gate, host Split-K oracle subset, list check, and
  `d_err` check.
- `test_bf16_relu2_w2_v2.cpp` - host edge, proof, negative-control, sweep, and
  full-shape suite.
- `mock_hip/hip/hip_runtime.h`, `run.sh` - host syntax-check mock and one-command
  pinned verification.
- `REPORT.md` - this report.

## Design

### Lossless neuron-major layout

- Native BF16 `W[n, k]` (uint16 bits copied verbatim) is stored as
  `W_col[k, n]` at `col[k * N + n]`.
- N = 5632 rows; each neuron row is `5632 * 2 = 11,264 B = 22 * 512 B`.
- A wave32 lane owns 8 contiguous output rows (`uint4` = 4 x uint32 = 8 BF16).
  One wave covers 256 rows = 512 B per neuron k; 22 row tiles cover N.
- `force_bits[ceil(K/32)]` marks each neuron column k whose 32-bit word has any
  non-finite BF16 weight (exponent bits 0xFF). Such a column is active for all
  T tokens.
- N must be a multiple of 256 and K a multiple of 128, so K is divisible by
  S=16 and all vector offsets are 16 B aligned when `W_col` is 16 B aligned.

### Fixed Split-K order and kernels

- `kSplits = 16`; split `s` covers `[s * K / 16, (s + 1) * K / 16)` ascending.
- Partial layout is `[s][t][n]`; each split partial starts at `+0.0f` and
  accumulates ascending k with strict FP32 FMA on widened BF16 weights.
- Reduction is the fixed balanced tree
  `((p0+p1)+(p2+p3)) + ...` implemented by compile-time recursion
  `splitk_reduce_tree<S>` in both host simulator and device kernel. A hardcoded
  order probe verifies that `[1e8, 1, -1e8, 1]` produces tree `0.0f` while
  sequential accumulation produces `1.0f`.
- Dense and gated projection grid: `grid = (ceil_div(N/256, 4), 16, 1)`,
  `block = 128` (4 waves). Dense walks every k in the split. Gated uses a
  binary search over the ascending active list for `[k_begin, k_end)`.
- Each loop iteration issues two independent `uint4` neuron loads (k and k+1)
  before applying them in ascending order, keeping two 512 B requests in flight
  per wave. The weight load helper uses `__builtin_nontemporal_load` on a native
  4x32 vector when available, falling back to an aligned `uint4` load.
  The offline gfx1151 assembly shows `global_load_b128` with `slc dlc` hints.
- Active-list builder is one wave32 block scanning 4 stripes (128 neurons) per
  iteration. `__ballot` and `__popc` assign ascending slots without atomics, so
  the list is ascending k and entry format is `k | (token_mask << 16)`.
- The gated kernel processes all T tokens for every active neuron entry
  branchlessly (inactive token x is exactly `+0.0`), so active columns are
  handled identically for every token. Only columns absent from the union list
  are skipped.

### Exactness contract: signed zero, subnormal, NaN, Inf

When column k is skipped for token t, the builder guarantees
`bits(x[t, k]) == 0` (positive zero, not negative zero) and the force mask
guarantees every BF16 weight in column k is finite. For finite weight w,
`fmaf(expand_bf16(w), +0.0f, acc)` preserves the exact bits of `acc` except:

1. `acc == -0.0` and sign(w) is positive (including +0.0): the exact result is
   `+0.0`, so the sign bit flips. A negative-sign w adds -0.0, which is identity
   for every finite/infinite accumulator including -0.0.
2. `acc` is NaN: NaN payload selection can change; IEEE-754 does not prescribe
   payload propagation.

The builder sets token bit t whenever `bits(x[t, k]) != 0`, which includes
`-0.0` (0x80000000), subnormals, infinities, and NaNs. Non-finite weight columns
force all token bits. Therefore skipped terms are always finite weight times
`+0.0`.

Proof invariant per split and output row: let D be the dense chain and G the
gated chain. Starting from D = G = +0.0, every active FMA maps equal states
equally and maps the only possible differing state (D = +0.0, G = -0.0) to
either equal states or back to (D = +0.0, G = -0.0); a skipped nonnegative
weight maps -0.0 to +0.0, creating only (D = +0.0, G = -0.0), never the
reverse. Hence if G is not -0.0 and not NaN, D equals G bit-for-bit. If G is
-0.0 or NaN, the kernel densely replays all k in that split for the whole 8-row
lane group using the same `apply_u4` path as the dense kernel, making partials
bit-identical to dense before the shared reduction kernel.

Host reference NaN policy is deterministic across compilers: if an operation
yields NaN, propagate the first NaN operand in (a, b, c) order with its
signaling bit quieted, else the canonical quiet NaN 0x7FC00000. Non-NaN results
are strict IEEE round-to-nearest. Device kernels use `__fmaf_rn`/`__fadd_rn`
with denorm mode 3. Cross-device NaN payload selection is outside the host
proof (same caveat as LA-DEC5); dense/gated GPU parity for NaN inputs follows
from identical replayed partial bits fed to the same reduction kernel.

Host exhaustive proof probe (all 65,536 BF16 weights x 19 accumulator patterns
= 1,245,184 pairs):

```
PROOF fma_zero_checks=1245184 safe_preserve=881280 signed_zero_flip=32640
      nan_acc=327680 nonfinite_weight=3584
```

Additional edge coverage: all +0.0 inputs, -0.0 input active bit, underflow to
-0.0 with skipped positive vs negative weights, all-splits negative-zero final
output, +0.0 final output, quiet/signaling NaN payloads, +Inf/-Inf inputs and
weights, BF16 min/max subnormals, +/-0.0 weights, and per-token masks.

## Host verification results

Run from `work/bf16-relu2-w2-v2/`:

```bash
bash run.sh
```

The script pins compilation and native/UBSan runs to CPU 5 with `ulimit -v
1048576`, `nice -n 19`, `ionice -c 3`, and `taskset -c 5`. The ASan binary is
compiled under the same cap but run without the virtual-address cap because ASan
reserves a large shadow mapping; it keeps the CPU 5 and priority pin. The four
host logs (GCC, Clang, UBSan, ASan+UBSan) match byte-for-byte:

```
== GCC 16 host build + run ==
== Clang 23 host build + run ==
== Clang 23 UBSan build + run ==
== Clang 23 ASan+UBSan build + run ==
HOST_LOGS_MATCH gcc clang ubsan asan
PATTERNS patterns=65536 mismatches=0
PROOF fma_zero_checks=1245184 safe_preserve=881280 signed_zero_flip=32640 nan_acc=327680 nonfinite_weight=3584
TREE_ORDER tree4=0 seq4=1 sum16=16 negzero_bits=0x80000000 mixzero_bits=0x00000000
EDGE signed_zero_nan_inf_subnormal=0_diffs
NEGATIVE_CONTROLS ok
HOST_SWEEP cases=732 outputs=884736 diffs=0
FULL N=5632 K=2432 T=4 s=0.85 rho=0.70 active=601 outputs=22528 diffs=0
FULL N=5632 K=7552 T=4 s=0.85 rho=0.70 active=1844 outputs=22528 diffs=0
ALL_TESTS_PASS
== Mock HIP host-pass syntax check: gfx1151.hip ==
== Mock HIP device-pass syntax check: gfx1151.hip ==
== Mock HIP host-pass syntax check: bench.hip ==
VERIFY_PASS
```

Sweeps cover N=256/K=128, N=512/K=256, N=5632/K=128, shard K values
(2304, 2432, 7424, 7552), T=1..4, s in {0.0,0.5,0.70,0.85,0.90,0.95,1.0},
rho in {0.0,0.5,0.70,0.85}, and Split-K S in {1,2,4,8,16}. Negative controls
reject malformed shapes, wrong sizes, null destinations, corrupted packed BF16
bits, missing/extra force bits, bad token counts, non-ascending/dropped/extra
active lists, invalid split counts, and force-mask bypass (demonstrating that
clearing a nonfinite column force bit changes the result).

## Offline gfx1151 device compile and ISA audit

Command run pinned to CPU 5 under `ulimit -v 1048576` (uses ROCm Clang
22.0.0.rocm device-only code generation, no `hipcc`, no link, no GPU access):

```bash
/usr/lib64/rocm/llvm/bin/clang++ -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror \
  -ffp-contract=off -fno-fast-math -fno-gpu-flush-denormals-to-zero \
  -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
  --rocm-path=/usr --offload-arch=gfx1151 --offload-device-only -S \
  bf16_relu2_w2_v2_bench.hip -o .isa_strict.s
```

17 kernels emitted: flush, builder T=1..4, dense T=1..4, gated T=1..4, reduce
T=1..4. Every kernel has `.amdhsa_wavefront_size32 1`,
`.amdhsa_float_denorm_mode_32 3`, private segment 0, group segment 0, dynamic
stack 0, no `scratch_` instructions, no `ds_`/LDS instructions, and no `f64`
instructions.

| Kernel family | T=1 VGPR/SGPR | T=2 | T=3 | T=4 |
|---|---:|---:|---:|---:|
| Build active list | 17 / 18 | 23 / 18 | 30 / 18 | 39 / 18 |
| Dense projection | 27 / 18 | 35 / 23 | 43 / 28 | 51 / 29 |
| Gated projection | 24 / 27 | 32 / 29 | 40 / 34 | 48 / 38 |
| Split-K reduction | 31 / 15 | 31 / 15 | 31 / 15 | 31 / 15 |

Maximum VGPR 51 (target <= 64), maximum SGPR 38, 0 spills, 0 scratch.
Assembly contains 28 `global_load_b128` instructions, all with `off slc dlc`
streaming cache hints, 40 `global_store_b128` partial/output stores, 306
`v_dual_fmac_f32` and 67 `v_fmac_f32` instructions.

`hipcc` build/link and real gfx1151 measurement remain pending.

## Memory and bandwidth ceiling math

Measured gfx1151 DRAM ceiling supplied in the task: **243.6 GB/s**. All model
totals use the LA-DEC5 Mistral 5 Flash geometry: 4 dense layers and 36
shared-expert layers, TP-3 sharded (7,552/7,552/7,424 dense; 2,432/2,432/2,304
shared).

Per-shard weight sizes (`N=5632`, BF16, lossless):

| Shard K | Bytes | MiB |
|---:|---:|---:|
| 7,552 | 85,065,728 | 81.125 |
| 7,424 | 83,623,936 | 79.750 |
| 2,432 | 27,394,048 | 26.125 |
| 2,304 | 25,952,256 | 24.750 |

Model totals: 4 dense layers x 3 shards = 12 dense shard matrices,
1,015,021,568 B; 36 shared-expert layers x 3 shards = 108 shared shard
matrices, 2,906,652,672 B; combined 120 shard matrices, **3,921,674,240 B**.

Weight-only ceiling at 243.6 GB/s: 12 dense shards 4.167 ms; 108 shared shards
11.932 ms; combined **16.099 ms** per round. Dense T=4 Split-K traffic per
shard is weights + partial write (16*4*5632*4 = 1,441,792 B) + reduction read
(1,441,792 B) + final output write (90,112 B) = weights + 2,973,696 B. Across
120 shards that adds 356,843,520 B, giving a combined traffic floor of
**17.564 ms** per T=4 round at 243.6 GB/s. For T=1 the extra is 743,424 B per
shard, 0.366 ms across 120 shards.

Mixed sparsity model (LA-DEC5): active union fraction
`f = rho*(1-s) + (1-rho)*(1-s^T)`. At T=4, s=0.85, rho=0.70:
`f = 0.248398125`. The deterministic fixture produces exactly 1,844 active
neurons for K=7552 and 601 for K=2432, matching LA-DEC5's measured active
counts. Active weight bytes are 20,770,816 B and 6,769,664 B; adding Split-K
traffic and builder traffic (129,152 B and 41,620 B including activation,
force, and list I/O) gives 23,873,664 B and 9,784,980 B. Weight-only model
totals for the round are
974,136,528 B active weights; with partial traffic (356,843,520 B) and builder
I/O (5,960,009 B) the sparse T=4 traffic floor is 1,336,940,057 B (**5.488 ms**
at ceiling, **5.813 ms** at 230 GB/s).

### Expected performance (estimates only)

Assuming coalesced streaming achieves 230 GB/s raw DRAM throughput (94.4% of
the 243.6 GB/s ceiling), the model predicts:

| Point (N=5632, S=16) | Traffic bytes | Expected ms | Weight GB/s proj | Weight GB/s total |
|---|---:|---:|---:|---:|
| Dense K=7552 T=4 | 88,039,424 | 0.3828 | 226.2 | 222.2 |
| Dense K=2432 T=4 | 30,367,744 | 0.1320 | 218.5 | 207.5 |
| Dense K=7552 T=1 | 85,809,152 | 0.3731 | 229.0 | 228.0 |
| Dense K=2432 T=1 | 28,137,472 | 0.1223 | 227.0 | 223.9 |
| Gated K=7552 T=4 s=.85 rho=.70 (1844 active) | 23,873,664 | 0.1038 | - | 200.1 |
| Gated K=2432 T=4 s=.85 rho=.70 (601 active) | 9,784,980 | 0.0425 | - | 159.1 |

Dense T=4 model round at 230 GB/s: projection traffic 4,094,689,280 B =
17.803 ms (220.3 GB/s weight-based); including cold reduction 4,278,517,760 B
= **18.602 ms** (210.8 GB/s weight-based). T=1 dense round at 230 GB/s is
17.439 ms (224.9 GB/s). Sparse T=4 s=.85 rho=.70 traffic floor is **5.813 ms**
at 230 GB/s; adding 360 kernel launches and cold-list/build latency gives a
rough **6.2-6.6 ms/round** expectation (dense 12-shard group 1.258 ms + shared
108-shard group 4.553 ms floor).

Dense >200 GB/s expectation sensitivity: combined T=4 dense weight-based total
bandwidth exceeds 200 GB/s once raw achieved throughput is about 218 GB/s
(201.6 GB/s at 220 GB/s raw; 210.8 GB/s at 230 GB/s raw). For K=2432 T=4 total
(including cold reduction), >200 GB/s needs raw >= ~222 GB/s; its projection
only (weights + partial write) reaches 209.0 GB/s at 220 GB/s raw and 218.5
GB/s at 230 GB/s raw. If silicon shows K=2432 reduction traffic is limiting,
an S=8 variant halves partial traffic at the cost of wave count (176 vs 352
active waves) and is the first measured tuning lever.

Versus LA-DEC5 v1 (K=7552 dense 3.303-3.339 ms ~25.8 GB/s; sparse T=4 s=.85
rho=.70 1.259 ms; K=2432 dense 1.079-1.091 ms; sparse 0.434 ms), the modeled
v2 values are roughly 8.5-9x faster dense and about 10-12x faster sparse, with
the K=7552 sparse point expected near 0.10-0.13 ms against the 0.18 ms target.
These are modeled values; silicon timing is pending.

## Explicit peak memory budget

Explicit allocations for `--flush-mb 64` (DeviceBuffers + 64 MiB flush buffer +
conservative host live bound including slab, activations, list, outputs, and
oracle partial scratch). Compile-time `static_assert`s enforce each total below
300 MiB:

| K | Device + flush B | Host bound B | Total MiB |
|---:|---:|---:|---:|
| 7,552 | 153,948,600 | 1,782,192 | 148.516 |
| 2,432 | 96,173,880 | 1,679,152 | 93.320 |

`--flush-mb` is capped at 128 MiB, keeping the K=7552 total under 213 MiB.
All device pointers are freed through `DeviceBuffers::release()` and its
destructor on every exit path; events use the `Events` destructor. Driver,
context, code, and stack memory are outside these explicit totals and require
device-side measurement.

## GPU build and benchmark (pending)

```bash
cd work/bf16-relu2-w2-v2
hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off \
  -fno-fast-math -fno-gpu-flush-denormals-to-zero \
  -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
  --offload-arch=gfx1151 -I. -o bf16_relu2_w2_v2_bench \
  bf16_relu2_w2_v2_bench.hip
./bf16_relu2_w2_v2_bench --reps 10 --warmup 2 --flush-mb 64
```

Benchmark sweeps K in {7552, 2432}, T in {1, 4}, s in {0.00, 0.75, 0.85,
0.90}, rho in {0.50, 0.70, 0.85}; flushes a 64 MiB buffer and synchronizes
before every kernel launch; alternates dense/gated arm order AB/BA each
repetition; checks dense vs gated GPU outputs bitwise via `f32_to_bits`, checks
32 host-oracle rows per point, compares the device active list/count to the host
plan, and checks `d_err == 0` after builder, parity, and timed runs. Any parity
failure prints `verdict=FAIL` and exits nonzero before timing.

Pending before silicon use: `hipcc` build/link, repeat ISA audit on the hipcc
[Local workflow details omitted.]
No `ssh`, `scp`, `hipcc`, hardware-run directory, GPU device, or model weight
file was accessed; all host and offline compiler commands were pinned to CPU 5.
No tracked repository files were modified.
