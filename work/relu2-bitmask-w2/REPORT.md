# Bitmask-gated neuron-major MXFP4 `down_proj` (W2) for `gfx1151` (wave32)

Status: dev-only host verification kit. CPU 4, `prlimit --as=536870912`, `nice 19`,
zero GPU / `hipcc` invocation, zero model bytes, zero tracked edits. All artifacts live in
`work/relu2-bitmask-w2/`.

## Verdict

1. **Bit-exact parity: 0 bit diffs, 0 ULP** against the dense unskipped LD-AA1 lane-tree
   W2 contract across every host case (201/201 checks on both `g++ 16.2.1` and
   `clang++ 23.1.8`, byte-identical test output). Skipping is proven bit-exact for finite
   weights via the force-mask/signed-zero-replay contract below; NaN / Inf / `e=0xFF` /
   `e=0xFE` overflow weights and non-finite activations propagate bit-identically and set
   the same error bits as dense.
2. **Geometry correction (verified from the read-only inputs, and the kernel uses the
   corrected values):** Flash `down_proj` is `[N_w2=1536, K_w2=7168]`, **not**
   `5632` output rows / `2992 B/neuron`, and the TP3 neuron shard is block-aligned
   **`2400 / 2400 / 2368`**, not `2390 / 2390 / 2388`. See Section 1. The kernel/spec are
   parameterized by `(N, K)` (`N%32==0`, `K%32==0`, `K<=8192`) so they still support any
   other geometry, but the verified Flash numbers are what the tests, bench, and tables use.
3. **Lossless transposition is a byte-total-preserving permutation, not re-blocking along
   N:** original MXFP4 scales are per `(output row n, 32 input neurons g)`. Re-blocking 32
   output rows with one scale per neuron (the `48 * 17 = 816 B` block picture) would change
   weight values. This kit transposes the nibble plane neuron-major and keeps the original
   scale plane group-major (`scale[g][n]`), keeping the exact original byte total
   (`5,849,088 B/expert` cluster; `1,958,400 / 1,958,400 / 1,932,288 B` per TP3 rank).
4. **Byte reduction at `s=0.90` (`M=4`, expected `U=38.84`, 36 MoE layers, cluster):**
   `8.191 GB -> 1.258 GB` W2 per round (`84.62%` reduction, `-10.88 ms/round` at
   `636 GB/s`). At `s=0.85`: `79.64%`, `-10.24 ms/round`. At `s=0.95`: `90.37%`,
   `-11.62 ms/round`. The remaining `~465 MB/round` at `s=0.90` is the E8M0 scale plane
   (37% of remaining bytes; see Section 4).
5. **Not verified here:** `hipcc` cross-build, VGPR/spill/scratch/LDS counts, wave32 ELF
   metadata, GPU parity gate, and any GPU timing. Those are the lead's cross-build /
   ISA-audit / dev-host run (Section 6).

Files:

- `relu2_bitmask_w2_spec.hpp` — ABI, compact route table, strict FP32 primitives, exact
  offline neuron-major packing, force-mask scan, active mask/list builder, host references.
- `relu2_bitmask_w2_gfx1151.hip` — `relu2_w2_gated_kernel` (bitmask-gated neuron-major),
  `relu2_w2_dense_kernel` (paired dense unskipped `SwizzlePanel16` baseline),
  `relu2_bitmask_build_kernel` (1-CTA-per-4-entries union mask + compact per-`j` g-lists),
  and launch helpers.
- `relu2_bitmask_w2_bench.hip` — cold-MALL A/B microbenchmark with parity gate.
- `test_relu2_bitmask_w2.cpp` — host verification suite.
- `mock_hip/hip/hip_runtime.h`, `run.sh` — host-syntax mock and bounded replay script.

## 1. Verified Geometry (Candor: Prompt vs Read-Only Sources)

The task prompt suggested `h_exp = 7168`, `hidden = 5632`, TP3 `2390/2390/2388`,
`5632` output rows, `176 * 17 = 2,992 B/neuron`. The read-only inputs say otherwise:

- `parallel-draft-frontier/REPORT.md:60`: Flash `squared_relu` uses `up_proj` + `down_proj`
  with `expert_hidden_dim=7168`, `expert_latent_dim=1536`; "`down_proj` is `50%` of each
  `11.70 MB` expert (`816 B/neuron` = exact `48` MXFP4 blocks)."
- `parallel-draft-frontier/frontier_model.py:55-58,65-75`: `down_proj_row_bytes =
  expert_latent * 17 // 32 = 1536 * 17 // 32 = 816 B`; `expert_bytes = 2 * 1536 * 7168 *
  17 // 32 = 11,698,176 B`.
- `flash-3rank-ledger/ledger.py:69-70,87-95`: `MOE_LATENT=1536`, `MOE_FF=7168`,
  `EXPERT_BYTES = 7168*816 + 1536*3808 = 5,849,088 + 5,849,088 = 11,698,176` (asserted).
- `flash-3rank-ledger/ledger.py:210-221` (exact replica of
  `ld320-kit/flash_ld320_harness.hpp::make_shard_layout()`): `n_rank = (2400, 2400, 2368)`,
  `k_w1 = MOE_LATENT = 1536`, `n_w2 = MOE_LATENT = 1536`, `pp2 = (n_w2//16)*(n_rank//32)`.
- `zeroscan-mxfp4/REPORT.md:150-151`: "real `n_rank=2400/2400/2368`, W2 blocks `75/75/74`."

Consequences:

| Quantity | Prompt assumption | Verified (used here) |
|---|---:|---:|
| W2 output rows `N_w2` | 5632 | **1536** (`48 * 32`, `expert_latent_dim`) |
| W2 input neurons full / TP3 local | 7168 / 2390,2390,2388 | **7168 / 2400, 2400, 2368** (`75/75/74` blocks) |
| W2 blocks per output row (dense) | 176 (if K=5632) | **224** (`7168/32`) |
| Nibble column per neuron | 5632/2 = 2816 B | **768 B** (`1536/2`) |
| Scale plane per 32-neuron group | — | **1536 B** (`1536` E8M0 bytes) |
| Bytes/neuron average | 2992 B | **816 B** (`768 + 1536/32`) |
| W2 bytes/expert cluster | — | **5,849,088 B** (50% of 11,698,176) |
| W2 bytes/expert/rank | — | **1,958,400 / 1,958,400 / 1,932,288 B** |
| `hidden = 5632` | W2 output width | residual trunk `DIM`, not expert W2 width |

`2390/2388` are not divisible by 32, so they are invalid for MXFP4 K-blocking and for the
16-row `SwizzlePanel16` tiles; `2400/2400/2368` are the block-aligned shards.

## 2. Exact Bit-Preserving Layout and Kernel Design

### Layout (`relu2_bitmask_w2_spec.hpp`)

Canonical dense MXFP4: `W2[n][k] = weight_from_panel(nibble[n][k/32][k%32],
scale[n][k/32])`, 16-B GGML split-half blocks.

Neuron-major transposition (same bytes, permutation only):

- `nm_nibbles[k * (N/2) + (n >> 1)]`: low nibble = even output row `n`, high nibble = odd.
- `nm_scales[(k / 32) * N + n]`: original per-`(n, k/32)` E8M0 scale, group-major.
- `force_mask[e][g]`: offline uint32 per 32-neuron group, bit `j` set if any of the `N`
  weights in neuron `k=32g+j` decodes non-finite (`E8M0 0xFF` qNaN, `E8M0 0xFE` nibble
  `4..7` ±Inf, etc.).
- Runtime per compact entry `z`: `active_masks[z*G+g]` (union of active tokens +
  force mask) and compact per-neuron-class lists `counts[z*32+j]`,
  `g_lists[(z*32+j)*G+i]` (`uint8_t g`, valid for `K <= 8192`, `G <= 256`).

### Arithmetic contract (bit-identical to LD-AA1 / zeroscan dense W2)

- Lane `j` owns `k = j + 32*g`, strict FMA over `g` ascending; residue reduction order
  `16, 8, 4, 2, 1` with strict adds; `CompactRouteEntry/Table` ABI matches LD-AA1/zeroscan
  (`8 B` entry, `320 B` table; static_asserts verify).
- **Gated kernel (`relu2_w2_gated_kernel`, block 128 = 4 waves):** each wave owns a 32-row
  output tile (lane = output row). For `jj = 0..3` it evaluates the 8 leaves
  `j = jj, jj+16, jj+8, jj+24, jj+4, jj+20, jj+12, jj+28` from the compact active g-lists
  and combines them with the exact dense tree sequence:
  `A0=S_jj+S_{jj+16}`, `A8=S_{jj+8}+S_{jj+24}`, `B0=A0+A8`,
  `A4=S_{jj+4}+S_{jj+20}`, `A12=S_{jj+12}+S_{jj+28}`, `B4=A4+A12`, `C_jj=B0+B4`;
  then `D0=C0+C2`, `D1=C1+C3`, `E=D0+D1`. The 4 `C_jj` partials per token per lane are
  staged in LDS `s_part[4][4][4][32]` (8 KiB/CTA). Because all 32 leaves appear exactly once
  (`j = jj + 4a + 8b + 16c`), the sum sequence and operand order are identical to the dense
  lane-tree, **not** a reassociated left-to-right sum.
- **Skipping rule:** neuron `k` is skipped only when `force_mask` bit is clear and
  `mid[row_t*K + k] == 0.0f` for every active token `t` of the entry (`NaN != 0.0f` is
  true, so NaN/±Inf activations stay active).
- **Why skipping is bit-exact for finite weights:** for an accumulator reachable from
  `+0.0f` under round-to-nearest, `fma(w, ±0.0f, acc)` is a bitwise no-op: exact product is
  ±0; adding ±0 to a nonzero `acc` is exact and sign-preserving; `+0 + (+/-0) = +0` and
  `-0` can only arise from a negative-underflowing active term. To cover that last
  IEEE corner, `w2_leaf_needs_dense_replay` detects a zero (`±0.0f`) leaf result with any
  active neuron carrying `x_t != 0.0f` for that token and replays that leaf in full dense
  `g` order (rare; tested with crafted underflow fixtures). Skipped terms are guaranteed
  finite and `x=±0`; they cannot create NaN/Inf or an error flag.
- **Non-finite propagation:** offline `force_mask` keeps columns with `E8M0 0xFF` (NaN
  scale, all 32 neurons of the group) or `E8M0 0xFE` overflow (±Inf) active even when
  `mid == 0`; the per-step checks `sc == 0xFF -> kErrScaleNaN`,
  `sc != 0xFF && !finite(w) -> kErrNonFiniteCompute`,
  `!finite(x) -> kErrNonFiniteInput`, and final total finite check (`kErrNonFiniteCompute`)
  match dense.
- **Build kernel (`relu2_bitmask_build_kernel`):** block 128, `grid=(ceil(U/4),1,1)`. One
  wave per compact entry. Weighted `act |= (mid != 0.0f)` per neuron, wave OR-reduce
  (`__shfl_xor` width 32), OR `force_mask[g]`, write `masks[z*G+g]` and compact per-`j`
  `g` lists after `__syncthreads()` using 4 KiB shared masks.
- **Dense baseline (`relu2_w2_dense_kernel`):** block 128, `grid=(ceil(N/4),1,U)`, one output
  row per wave, lane `j` owns `k = j + 32g`, reads original row-major `SwizzlePanel16`,
  exact zero-scan/LD-AA1 arithmetic and error checks (no relu2 on W2).

### Signed-zero, NaN payload, and reassociation notes

- Host tests confirm 0 bit diffs including all-`+0`, all-`-0`, mixed signed zeros, and the
  negative-underflow-to-`-0.0f` corner: with all 32 leaves `-0.0f`, both dense and gated
  emit `0x80000000`; with a trailing skipped positive weight, both emit `+0.0f` after the
  replay (`retries > 0` asserted).
- NaN payloads: dense and gated execute the same strict ops with the same operand order;
  injected `e=0xFF` NaN weights and NaN activations compare bitwise equal on host. The GPU
  parity gate sweeps finite weights/activations; GPU NaN-payload bit equality is not
  separately gated there (host-verified only, see Section 7).
- No left-to-right reassociation was used. A host negative control verifies that
  left-to-right differs from the exact `16,8,4,2,1` tree on the
  `1.0 + 2^-24 + 2^-24` witness, so max ULP vs dense lane-tree is **0** (exact 0-bit
  diffs), not merely within a few ULP.

### Compile-time / portable FP32 and wave32 guards

- `relu2_bitmask_w2_spec.hpp` puts `#if defined(__HIP_DEVICE_COMPILE__) &&
  defined(__GFX11__)` inline asm (`v_mul_f32` / `v_add_f32` / `v_fma_f32`) inside each
  `strict_f32_*`. Inspected ROCm 7.2 clang headers/binary: clang does **not** define
  `__GFX11__` (only `__AMDGCN__`, `__AMDGCN_CUMODE__`, `__AMDGCN_UNSAFE_FP_ATOMICS__`), so
  the `#elif defined(__HIP_DEVICE_COMPILE__)` branch uses HIP's noncontracting RN
  intrinsics `__fmul_rn` / `__fadd_rn` / `__fmaf_rn` (in `__clang_hip_math.h`) instead of
  a `volatile` local that could allocate private scratch. Host tests use the `volatile` /
  `fmaf` branch. Build flags also pass `-ffp-contract=off -fno-fast-math`.
- Wave32: `kLanes == 32`, all 32-lane trees use `__shfl_xor(..., 32)` (width pinned to 32),
  `#error` if `__AMDGCN_WAVEFRONT_SIZE__` is ever defined != 32, `static_assert` on 32-lane
  layout, and every kernel fails closed at entry if the constant-folded
  `__builtin_amdgcn_wavefrontsize() != 32` (`kErrLaunchContract`). Cross-build with
  `-mno-wavefrontsize64`.

## 3. Host Verification Results

Replay: `CPU_ID=4 bash work/relu2-bitmask-w2/run.sh` (CPU 4, nice 19, 512 MiB AS, core 0).

```
== test g++:    RELU2W2_TEST checks=201 fails=0 verdict=PASS
== test clang++: RELU2W2_TEST checks=201 fails=0 verdict=PASS
RELU2W2_COMPILER_PARITY PASS
RELU2W2_FP64_CHECK PASS
RELU2W2_MOCK_HIP_SYNTAX PASS
== RELU2W2_RUN PASS
```

Coverage (201 checks, 0 fails, identical output on both compilers):

- ABI/geometry static checks: `CompactRouteEntry` 8 B offsets, `CompactRouteTable` 320 B,
  `SwizzlePanel16` 272 B/align 16, Flash shard constants, dense vs neuron-major byte totals.
- All 4096 `(E8M0, E2M1 nibble)` decodes; canonical `+0` for nibbles 0/8; signed zero
  decode; `0xFF -> 0x7FC00000`; `0xFE` nibble 7 -> `+Inf`, nibble 15 -> `-Inf`; strict
  noncontracted FMA witness (`(1+2^-23)(1-2^-23)-1 == -2^-46`, not 0).
- Exact pack parity across every `(n,k)` dense vs neuron-major (scales, nibbles, decoded
  weights bitwise); force masks on finite fixture zero; injected `0xFF` group forces all
  32 bits; injected `0xFE` nibble-7 forces exactly neuron `j=7`.
- Mask/list builder: NaN/Inf active, `+0`/`-0` inactive, force bits injected, token union,
  sentinel zero lists, per-`j` sorted compaction; sweep check that compacted list length
  equals exact mid nonzero count for a C=1 entry.
- Sweeps `s in {0.0, 0.5, 0.7, 0.85, 0.9, 0.95, 1.0}` with exact per-row zero counts,
  route entries with C=1 (7), C=2, C=3, C=4; 0 bit diffs and 0 error bits every point;
  at `s=1.0`, zero retries and zero weights read; explicit cross-token union check.
- Non-finite propagation: `e=0xFF` NaN scale with zero mid, `e=0xFE` Inf weight with zero
  mid (force mask saves it), NaN activation, `+Inf` activation: bitwise output parity and
  identical error bitmasks (`kErrScaleNaN`, `kErrNonFiniteInput`, `kErrNonFiniteCompute`).
- Signed-zero corners: all `+0`, all `-0`, mixed; negative underflow to `-0.0f` with
  clearing skipped `+1` weight (replay triggered, parity 0); all 32 lanes `-0.0f` producing
  `-0.0f` output (`0x80000000`) on both dense and gated; mixed signed zeros with active
  values.
- Full Flash geometry parity: rank0 `(1536x2400)`, M=4 C=4 at `s=0.90`; rank0 `(1536x2400)`,
  M=1 4xC=1 at `s=0.85`; rank2 `(1536x2368)`, M=2 2xC=2 at `s=0.85` — all 0 diffs, 0 err.
- Negative controls (all deliberately fail parity): drop one active neuron from a compact
  list; drop force bits for `0xFF` NaN column (misses NaN + error); drop a token from a C=2
  route; corrupt a `g` list entry; left-to-right tree reassociation witness.
- Validators: dim/alignment/block/grid/pointer checks for all three launches; route entry
  errors (reserved, sentinel dirty, OOB, zero mask, mask beyond M, slot OOB); compact table
  duplicate-same-token flag, `-1` padding, OOB expert.

Note: `grep` FP64 check covers `relu2_bitmask_w2_spec.hpp` and
`relu2_bitmask_w2_gfx1151.hip` (0 hits). `relu2_bitmask_w2_bench.hip` uses host `double`
only for timing medians/means and byte-model printing, never in kernels.

## 4. Exact Byte Savings vs `s`

Per-neuron accounting for one expert (rank0 `N=1536, K=2400, G=75`, dense W2
`1,958,400 B`): active neuron reads `N/2 = 768 B` nibbles; active 32-neuron group reads
`N = 1536 B` scales; list metadata = `64 B` counts + `active_neurons B` g-list bytes +
`4*G = 300 B` masks (written by the build kernel; W2 kernel reads counts + g-lists).
Analytical expectation for independent per-neuron zero rate `s`:
`P(neuron active) = 1 - s^C`, `P(group active) = 1 - s^(32C)` for an entry with `C` tokens.

### C=1, one expert rank0 (`N=1536, K=2400, G=75`)

| s | active neurons | nibble+scale B | reduction % | +metadata B | reduction % (+meta) |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 2400.0 | 1,958,400.0 | 0.00 | 1,961,164.0 | -0.14 |
| 0.50 | 1200.0 | 1,036,800.0 | 47.06 | 1,038,364.0 | 46.98 |
| 0.70 | 720.0 | 668,158.7 | 65.88 | 669,242.7 | 65.83 |
| 0.85 | 360.0 | 391,044.9 | 80.03 | 391,768.9 | 80.00 |
| 0.90 | 240.0 | 295,564.4 | 84.91 | 296,168.4 | 84.88 |
| 0.95 | 120.0 | 185,044.4 | 90.55 | 185,528.4 | 90.53 |
| 1.00 | 0.0 | 0.0 | 100.00 | 364.0 | 99.98 |

### M=4 expected (512 experts, top_k=10, `U=38.84`) and M=1 (`U=10`), cluster W2 per 36-layer round

Dense cluster W2 per round: M=4 `8.1791 GB` (`12.86 ms` @ 636 GB/s); M=1 `2.1057 GB`
(`3.31 ms` @ 636 GB/s). (`s=0.00` is 0.14% above dense due to list/mask metadata.)

| s | M=4 cluster W2 GB/round | reduction % | saved ms @636 | M=1 U=10 cluster W2 GB/round | reduction % | saved ms @636 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 8.1907 | -0.14 | -0.02 | 2.1086 | -0.14 | -0.00 |
| 0.50 | 4.3937 | 46.28 | 5.95 | 1.1164 | 46.98 | 1.56 |
| 0.70 | 2.8431 | 65.24 | 8.39 | 0.7196 | 65.83 | 2.18 |
| 0.85 | 1.6655 | 79.64 | 10.24 | 0.4212 | 80.00 | 2.65 |
| 0.90 | 1.2580 | 84.62 | 10.88 | 0.3184 | 84.88 | 2.81 |
| 0.95 | 0.7880 | 90.37 | 11.62 | 0.1995 | 90.53 | 3.00 |

M=4 U=36 bench fixture (32 entries C=1 + 4 entries C=2, rank0, from `test` printout):
reductions `0.00 / 44.44 / 63.69 / 78.70 / 83.95 / 89.95%` at
`s = 0.00 / 0.50 / 0.70 / 0.85 / 0.90 / 0.95` (weights only; dense `1,958,400 B/entry`).

At `s=0.90` M=4 cluster round breakdown: nibbles `790.4 MB`, scales `465.1 MB`, list/mask
metadata `2.55 MB` (total `1,258.0 MB`). The E8M0 scale plane is now 37% of remaining W2
bytes because almost every 32-neuron group has >=1 active neuron (`1 - 0.9^32 = 96.6%` for
C=1; `1 - 0.9^64 = 99.88%` for C=2). The frontier model's `0.90` cache-line efficiency
penalty does not apply to our 768-B columns / 1536-B scale tiles (exact 32-B sector
multiples), which is why the exact model saves slightly more (`10.24..10.88 ms` at
`s=0.85..0.90`) than the prompt's `9.8..10.6 ms` estimate. Lossless E8M0 compression (HMU2
is already live in `HaloMesh-dspine2`) could cut the remaining scale plane by ~74%, worth
roughly another `~0.5 ms/round` at `s=0.90` (not implemented here).

## 5. gfx1151 VGPR / LDS Estimate (unmeasured; hipcc not run)

| Kernel | block / grid (U=36) | LDS/CTA | Estimated VGPRs | Scratch |
|---|---|---:|---:|---|
| `relu2_w2_dense_kernel` | 128 (4 waves) / `(384, 1, 36)` | 0 B | ~14–22 (C=1..4) | 0 expected |
| `relu2_w2_gated_kernel` | 128 (4 waves) / `(12, 1, 36)` | 8,192 B (`s_part[4][4][4][32]`, 512·C B/wave live) | ~14–20 (C=1) .. ~28–36 (C=4), target <=40 | 0 expected (no dynamic-index local arrays) |
| `relu2_bitmask_build_kernel` | 128 (4 waves) / `(9, 1, 1)` | 4,096 B (`s_masks[4][256]`) | ~12–20 | 0 expected |
| `relu2_flush_kernel` | 256 / `min(ceil(flush_u32/256), 1024)` | 0 B | tiny | 0 expected |

Actual VGPR/spill/scratch/LDS counts are unverified; the lead's `hipcc` build + ISA audit
must confirm `0` spills/scratch, wave32, and the VGPR budget.

## 6. Cross-Build, Run, and ISA Audit Commands (dev build host only)

```bash
set -euo pipefail
cd work/relu2-bitmask-w2
export PATH="/usr/lib64/rocm/llvm/bin:$PATH"
export HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1

HIP_FLAGS=(
  -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror
  -ffp-contract=off -fno-fast-math
  -fno-gpu-flush-denormals-to-zero -Xclang -fdenormal-fp-math-f32=ieee
  -mno-wavefrontsize64 --offload-arch=gfx1151
)

# Standalone kernel object compile (optional)
hipcc "${HIP_FLAGS[@]}" -I. -c relu2_bitmask_w2_gfx1151.hip -o relu2_bitmask_w2_gfx1151.o

# Benchmark binary (save temps for ISA audit)
hipcc "${HIP_FLAGS[@]}" -I. -save-temps -o relu2_bitmask_w2_bench \
  relu2_bitmask_w2_bench.hip

# Standard repo ISA audit (point at a checkout containing kernels/tests/audit_isa.py)
python3 -IB <checkout>/kernels/tests/audit_isa.py -v gfx1151 relu2_bitmask_w2_bench

# Extra static disproof scans on the saved gfx1151 assembly
BENCH_S="$(echo *-gfx1151.s)"
grep -nE '\b(v_mac_f32|v_fma_mix|scratch_|_f64\b|global_load_.*f64)' "$BENCH_S" || echo CLEAN
grep -nE 'amdhsa_wavefront_size32|amdhsa_wavefront_size|amdhsa_next_free_vgpr|amdhsa_group_segment_fixed_size' "$BENCH_S"

# Dev-host GPU run: 12 parity points (2 configs x 6 s values), cold 64 MiB flush,
# AB/BA order alternates per rep; exit 0 only if every parity gate passes.
./relu2_bitmask_w2_bench --reps 10 --warmup 2 --flush-mb 64
```

Expected bench output (format): `BENCH_DEVICE ...`, then for each `(M, U, s)` one
`RESULT M=.. U=.. s=.. zero_frac=.. dense_ms=.. gated_ms=.. speedup=..
dense_mean=.. gated_mean=.. build_ms=.. dense_bytes=.. gated_bytes=..
byte_reduction=.. parity_diffs=0 err=0 verdict=PASS`, ending
`SWEEP_END parity_points=12 parity=PASS`. `dense_bytes`/`gated_bytes` are computed on host
from the device-built masks/counts (`act_neurons*768 + act_groups*1536 + 64*U +
act_neurons`), so the printed reduction reflects the actual zero pattern, not just the
target `s`.

## 7. Limitations / Not Verified Here

- No `hipcc` compile, no device assembly inspection, no GPU execution, no timing: device
  VGPR/LDS/spill/scratch numbers, wave32 ELF metadata, the GPU parity gate, and speedup are
  all pending the lead's cross-build and dev-host run.
- No real Mistral 5 Flash activation sparsity measured; sweeps use synthetic exact-zero
  rates `s` with positive finite activations. Bitmask metadata cost is included in the
  tables (`~0.14%` at `s=0`).
- The kernel is a single-layer W2 microbenchmark/reference, not wired into runtime W1
  epilogue or combine; the build kernel is the standalone per-layer bitmask/list scan.
- GPU NaN-payload bit equality is not separately gated in the bench (bench weights/mid are
  finite); host tests cover NaN/Inf/`0xFF`/`0xFE` bitwise parity.
- Wave32 enforcement: ROCm 7.2 clang exposes no wavefront-size preprocessor macro, so the
  compile-time guard is `#error` when such a macro exists with non-32 value + 32-lane
  `__shfl_xor` width + constant-folded entry check + documented `-mno-wavefrontsize64`.
