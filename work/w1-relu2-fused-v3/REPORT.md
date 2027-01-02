# LD-DEC12 v3: Fused W1 + squared-ReLU + bitmask with byte-pair LDS LUT (gfx1151)

## Result

`w1_relu2_fused_v3` replaces the pure-VALU E2M1 bit decode of the current
silicon winner (`v2`, `94.9 GB/s`, `0.743 ms` at `M=4, U=36`) with a 2 KiB
read-only LDS byte-pair table: one `ds_load_b64` decodes **two** packed E2M1
nibbles at once into exact FP32 values, then the unchanged strict RN scale
multiply and strict ascending-k FMA chain run per active token. The exact
slow path, layout, ABI, epilogue, masks, and error contract are unchanged, so
parity with v2 is bit-for-bit by construction and is checked on host and in
the paired parity gate.

Offline `gfx1151` ISA (ROCm Clang 22.0.0, no `hipcc`, no GPU run here):

| Kernel | VGPR | SGPR | LDS B/CTA | WMMA | BPERMUTE | Spills / scratch / FP64 |
|---|---:|---:|---:|---:|---:|---|
| `w1_relu2_fused_v3_kernel` | 39 | 96 | 2048 | 0 | 0 | 0 / 0 / 0 |
| `w1_relu2_unfused_v3_kernel` | 39 | 87 | 2048 | 0 | 0 | 0 / 0 / 0 |
| `w1_bitmask_build_v3_kernel` | 22 | 32 | 0 | 0 | 0 | 0 / 0 / 0 |
| embedded v2 fused baseline (Arm A) | 42 | 96 | 0 | 0 | 0 | 0 / 0 / 0 |
| flush kernel | 6 | 9 | 0 | 0 | 0 | 0 / 0 / 0 |

All kernels are wave32, `wmma=0`, `bpermute=0`, `f64=0`, zero spills, zero
private scratch, `16 waves/SIMD` occupancy (`<= 96` VGPR, SGPR not
occupancy-limiting on RDNA). The embedded Arm A baseline reports exactly the
v2 register signature (`42 VGPR / 96 SGPR / 0 LDS`).

Per-block instruction counts from the device-only assembly (one 32-nibble
block per lane):

| Loop | v2 lines / VALU issue slots | v3 lines / VALU issue slots (+ LDS) | Reduction |
|---|---|---|---:|
| CT=1 full block (dominant in both sweep points) | 329 / 270 | 145 / 86 (+16 `ds_load_b64`) | 2.27x lines, 3.14x VALU slots |
| CT=2 per 8-nibble word (x4 per block) | 105 / 76 | 57 / 33 (+4) | 1.84x lines |
| CT=3 per 8-nibble word (x4 per block) | 106 / 82 | 68 / 39 (+4) | 1.56x lines |
| CT=4 per 8-nibble word (x4 per block) | 117 / 90 | 77 / 47 (+4) | 1.52x lines |

Raw vector ops (VOPD dual halves expanded) in the CT=1 block loop fall
`293 -> 105` (`2.79x`). v3 has `16 s_delay_alu` and `13 s_waitcnt` lines vs
v2's `42` and `3`; total issue lines are still `329 -> 145`. The benchmark's
RESULT verdict gates on **strictly lower v3 median than v2 median** as well
as bit-exact parity, so a silicon regression cannot quietly report PASS.

Per containment rules, no `hipcc`, `ssh/scp`, GPU execution, or model weights
were used here. The silicon timing/parity run on the target gfx1151 node is
the remaining step and is **not** claimed as measured below. Static evidence
supports the requested target (`243.6 GB/s` DRAM floor = `0.289 ms` at
`M=4, U=36`; a `2.27x` total-line reduction from `0.743 ms` predicts
`~0.33 ms` / `~215 GB/s`, capped by DRAM and LDS bank behavior on silicon).

## Files

- `w1_relu2_fused_v3_spec.hpp`: v3 contract, identical layout/validators/
  reference/tanh/slow-path helpers as v2 plus the exact byte-pair table
  helper `w1_e2m1_pair_from_byte` and `kLutEntries = 256` / `kLutBytes = 2048`.
- `w1_relu2_fused_v3_gfx1151.hip`: wave32 fused and unfused kernels, LUT
  initializer, byte-pair fast block path, unchanged slow path, standalone
  bitmask builder, host launch helpers.
- `w1_relu2_fused_v3_bench.hip`: cold-cache AB/BA benchmark and parity gate
  comparing embedded v2 fused baseline (Arm A), v3 fused (Arm B), and v3
  unfused + bitmask builder baseline; includes Stage-4 hardening.
- `test_w1_relu2_fused_v3.cpp`: host verification suite (exhaustive decode +
  LUT proof, activation specials/hashes, pack roundtrip, references, negative
  controls, special scales, v3 fast/slow emulation, full geometry).
- `REPORT.md`: this report.

## Why this is the right lever (and one correction to the premise)

The prior `M=4` route fixture is **not** 4 tokens sharing every expert: it has
`U=36` entries, `32` entries with `C=1` active token and only `4` entries with
`C=2` (40 active token-expert pairs). `v2` already specializes `CT = 1..4`
and shares each decoded weight across all active tokens of the entry. For
`M=1, U=10` all 10 entries are `C=1`. Therefore multi-token amortization
cannot deliver a 2.5x-4x cut on this workload: the real cost is decoding
`~132.7M` weight nibbles at `9` raw vector ops per nibble (the measured `270`
VALU issue slots per 32 nibbles).

Hardware approaches evaluated:

- **Pure VALU bit decode (v2)**: branchless, no memory lookup, but `~270`
  VALU issue slots / `329` lines per 32 nibbles, VALU-issue/latency bound.
  *Used as Arm A baseline.*
- **`ds_bpermute` nibble table (v1)**: one shuffled 4-bit lookup per nibble
  still needs an extract + byte-address shift plus a crossbar lookup, and
  `ds_bpermute` occupies the LDS/crossbar path (measured v1 silicon `80-83
  GB/s`, slower than v2). Not used.
- **Global/L1 byte/nibble LUT (W2 v4 style)**: L1 lookup per weight competes
  with weight streaming and collapses to `51 GB/s` in W2 v4 silicon. Not
  used (v3 has zero global/L1 LUT traffic).
- **FP16/`v_dot2_f32_f16` decode**: E2M1 alone is exact in FP16, but the
  contract requires a strict FP32 FMA chain over arbitrary FP32 `x`; rounding
  `x` or pairing two products would break bit-exact parity. Rejected.
- **Packed 16-bit W16 table (4 B entries)**: `ds_load_b64` is replaced by
  `ds_load_b32` + 2 unpack ops; offline ISA was 173 lines vs 145 for CT=1
  (more issue pressure) even though it cuts LDS bank pressure. Kept as a
  fallback if silicon is LDS-bank-bound.
- **Per-lane scaled nibble table**: rebuilds 16 entries per lane per block
  (`16` FMUL + `16` STS + wait + `32` LDS + extract/add per nibble), more
  issue slots than the shared byte-pair table. Rejected.
- **Selected: shared 256-entry byte-pair FP32 LDS table (2 KiB)**. A packed
  byte contains two sequential nibbles (low = even k, high = odd k). One
  `ds_load_b64` returns both exact FP32 E2M1 values; 16 lookups cover 32
  nibbles. Address generation is 2 VALU ops per byte; the strict scale
  multiply and FMA remain exact. Table init is once per CTA (128 threads x 2
  entries, one `s_barrier` after `s_waitcnt lgkmcnt(0)`).

## Exactness and parity contract

- Layout is unchanged from v2 (`tile[ng][b][lane]` 16 B per neuron/block,
  scale byte per neuron/block), so the same packed expert buffer runs v2,
  v3 fused, and v3 unfused. No new uploads or buffers.
- LUT entry for byte `q`: `pair.x = w1_e2m1_valu_f32(q & 15)`,
  `pair.y = w1_e2m1_valu_f32(q >> 4)`. Nibble 0 and nibble 8 both map to
  canonical `+0.0f`; all 16 values are exact FP32 (`0, +-0.5, +-1, +-1.5,
  +-2, +-3, +-4, +-6`).
- Fast path applies `w1_mul(pair.x/y, bits_to_f32(sc << 23))` (strict RN
  FP32, exact power-of-two scale) for `sc in 1..252`, then `w1_fma` in strict
  ascending k order. This is the same operand bit pattern and same operation
  order as v2's `w1_e2m1_valu_f32(nib) * scl` path, including scale `1`
  (subnormal `0.5 * 2^-126 = 0x00400000`) and signed zero behavior.
- If any lane in the wave has scale `0` or `253..255` (`__any(scale_bad)`),
  the whole wave takes the byte-for-byte copied v2 `w1_block_slow` path via
  `w1_weight_bits`; `kErrScaleNaN` / non-finite compute / input flags and
  masks are unchanged.
- CT=1 is fully unrolled over 4 words (x merges to two scalar
  `s_load_b512` loads into SGPRs). CT>=2 uses a 4-iteration rotation loop per
  block so only 8 x floats per token are live in SGPRs; this keeps SGPR at 96
  with zero spills (the first fully-unrolled CT>=2 version hit 107 SGPR with
  37-50 SGPR spills to VGPR lanes and was fixed before this delivery).
- Unfused baseline uses the same LUT fast path for W1 and the unchanged
  bitmask builder; its output must equal fused v3 bit for bit.

## Verification run here (all on CPU 4, no GPU execution)

### Host test suite: GCC 16.2.1, Clang 23.1.8, Clang UBSan

Commands (from this directory):

```bash
COMMON="-std=c++20 -Wall -Wextra -Wpedantic -Wshadow -Werror -ffp-contract=off -fno-fast-math"
taskset -c 4 g++ -O2 $COMMON test_w1_relu2_fused_v3.cpp -o test_gcc
taskset -c 4 ./test_gcc > out_gcc.txt
taskset -c 4 clang++ -O2 $COMMON -fdenormal-fp-math=ieee test_w1_relu2_fused_v3.cpp -o test_clang
taskset -c 4 ./test_clang > out_clang.txt
taskset -c 4 clang++ -O1 -g $COMMON -fsanitize=undefined -fno-sanitize-recover=all \
  -fno-omit-frame-pointer test_w1_relu2_fused_v3.cpp -o test_ubsan
taskset -c 4 ./test_ubsan > out_ubsan.txt
cmp out_gcc.txt out_clang.txt
cmp out_gcc.txt out_ubsan.txt
```

Result: all three exits `0`; both `cmp` byte-identical; stderr empty. Exact
stdout:

```
DECODE pairs=4096 mismatches=0 special_scale_flags_ok=1 v1_weight_mismatches=0 v1_fast_mismatches=0 v1_nibble_mismatches=0 lut_pair_mismatches=0 lut_scaled_mismatches=0
ACTIVATION specials_ok=1 max_ulp_double=1 max_ulp_libm=1 neg_zero=0 hash_tanh=0x3f46d5d7f70ad7f2 hash_relu2=0x18c041085a4284cd
PACK small_mismatches=0 flash_mismatches=0 flash_bytes=1958400
SMALL N=128 K=128 U=12 mid_elems=5120 C1to4_mismatch=0 ref_dense_mismatch=0 w2_mask_mismatch=0 err=0
NEGATIVE_CONTROLS ok
SPECIAL_SCALES err=0x0e scale_nan=1 input_nf=1 compute_nf=1 mid_nan=1 mid_zero=1 no_negzero=1 mask_mismatch=0
FAST_PATH_EMULATION N=64 K=64 C=4 mismatches=0 lut_bytes=256 wave_slow_mismatches=0 wave_err=0xa
FULL M=1 U=10 N=2400 K=1536 s=0.85 rows=10 active_bits=3600 mask_mismatch=0 err=0
FULL M=4 U=36 N=2400 K=1536 s=0.85 rows=40 active_bits=12960 mask_mismatch=0 err=0
HOST_TESTS_PASS
```

Coverage includes: exhaustive 4096 `(scale, nibble)` proof vs independent
v1 decoder; exhaustive `256 bytes x 252 normal scales` LUT proof; scale 0,
253, 254, 255 and nibble 0/8 canonical `+0`; scale 1 subnormal; deterministic
tanh/relu2 specials and ULP hashes; layout roundtrip at Flash geometry;
negative launch/route/misalignment controls; host emulation of v3 byte-pair
word/byte order with strict ascending FMAs (`C=1..4`); wave-gated slow path
with mixed bad scales (`wave_err=0xa`, bit-exact vs reference); full Flash
geometry (M=1 U=10 and M=4 U=36).

### Offline ROCm Clang 22 device+host build and ISA audit (no hipcc)

```bash
/usr/lib64/rocm/llvm/bin/clang++ -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror \
  -ffp-contract=off -fno-fast-math -fno-gpu-flush-denormals-to-zero \
  -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
  --rocm-path=/usr --offload-arch=gfx1151 -I. --hip-link \
  w1_relu2_fused_v3_bench.hip -L/usr/lib64 -lamdhip64 -o bench_obj
PATH=/usr/lib64/rocm/llvm/bin:$PATH python3 <audit_isa.py> -v gfx1151 bench_obj
```

Result: exit `0`, no warnings; audit output matches the table above and ends:
`bench_obj gfx1151 wave32, zero spills, scratch and FP64
{'kernels': 5, 'images': 1, 'wmma': 0, 'bpermute': 0, 'bfi': 30}`.

Device-only `.s` inspection was also run on the v2 copy and v3 kernel for the
loop line/slot counts; v3's table build emits two `ds_store_b64` per thread
covering `tid` and `tid+128`, followed by `s_waitcnt lgkmcnt(0)` +
`s_barrier`. Embedded Arm A baseline's CT=1 loop compiled to 332 lines with
the same v2 instruction mix (`32` base-compose, `32` compare, `32`
`v_mul_lo_u32`, `32` `v_lshl_add_u32`, `28` `v_bfe_u32`, `32` select, `32`
`v_mul_f32`, `32` FMA count); the 3-line delta from the standalone v2 object
is compiler TU context, not a semantic change.

### Mock HIP syntax, CLI parser, and mock control-flow checks

A temporary `mock_hip/hip/hip_runtime.h` stub (deleted before delivery) was
used for host-only checks:

```bash
COMMON="-x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -Imock_hip -I. -O1 \
  -Wall -Wextra -Wpedantic -Wshadow -Werror"
clang++ $COMMON w1_relu2_fused_v3_gfx1151.hip
clang++ $COMMON -D__HIP_DEVICE_COMPILE__ -D__AMDGPU__ -D__AMDGCN__ \
  -D__AMDGCN_WAVEFRONT_SIZE__=32 w1_relu2_fused_v3_gfx1151.hip
clang++ $COMMON w1_relu2_fused_v3_bench.hip
clang++ $COMMON -D__HIP_DEVICE_COMPILE__ -D__AMDGPU__ -D__AMDGCN__ \
  -D__AMDGCN_WAVEFRONT_SIZE__=32 w1_relu2_fused_v3_bench.hip
```

All four `-Werror` syntax passes exited `0`. The bench was also linked against
the mock and exercised for `parse_args` and output formatting:

- `--help`: exit `0`, usage printed.
- `--reps 0`, `--reps -1`, `--reps 4097`, `--reps abc`, `--warmup 4097`,
  `--flush-mb 129`, `--flush-mb 128x`, `--bogus 5`, missing values, empty
  values: all exit `2` with `BENCH_ARG_*` diagnostics.
- One mock run (`--reps 1 --warmup 0 --flush-mb 1`) executed all 8 RESULT +
  2 SPECIAL lines and printed `size_budget_gpu_mib=195.66
  size_budget_host_mib=3.52 size_budget_total_mib=199.18`, exit `1` because
  mock kernels are no-ops (parity/poison and speed gate correctly FAIL).

## Red-flag scan triage

`ml_redflag_scan.py` and `perf_redflag_scan.py` were run on the deliverables.
All hits are host test/bench or intentional kernel structure:

| Scan category | Disposition |
|---|---|
| `NAN_MASK` (test_w1_relu2_fused_v3.cpp) | **Justified**: activation special-value and fixture assertions intentionally test `isnan`/`isfinite` handling; no rows are dropped. |
| `SEED` (bench lines 1121, 1382) | **Justified**: fixed deterministic fixtures copied from v2 bench; all sweep points and both seeds are reported, no seed cherry-picking. |
| `LOGGING_IN_PATH` / `ALLOC_IN_PATH` / `FP64_IN_KERNEL` in bench/test | **False positive**: hits are host-side `printf`, benchmark setup allocations, and host-side double timing/bandwidth arithmetic; kernel audit confirms zero FP64 instructions and zero allocations/logging in device code. |
| `WAVE64` | **False positive**: hits are the explicit `-mno-wavefrontsize64` flag and the `#error` guard requiring wave32. |
| `ATOMIC_OR_VOLATILE` (kernel line 76) | **Justified**: `atomicOr` only in the rare error flag path (`flag_error_dev`), guarded by `bits != kErrNone`; not in the hot loop. |
| `UNROLL_OFF` (kernel lines 190, 260; embedded baseline lines 156, 175) | **Justified**: kernel line 190 caps live x SGPRs at 8/token for CT>=2 (measured without it: 107 SGPR + 37-50 SGPR spills); line 260 and embedded v2 lines mirror v2's slow-path/rotation loops. |
| `BARRIER_ADDED` (kernel line 424) | **Justified**: single CTA-start `__syncthreads()` after the 256-entry LDS table build; required for cross-wave visibility, amortized over 4 waves x 48 blocks x CT work; no barrier in the hot loop. |

## Stage-4 hardening

- `parse_args`: robust parser with range checks (`--reps 1..4096`,
  `--warmup 0..4096`, `--flush-mb 0..128`), missing/empty/non-numeric/unknown
  argument rejection, `--help`, no `atoi`/partial-parse acceptance.
- `poison_parity_outputs`: before every parity arm, `mid`, `active_mask`, and
  `force_mask` are filled with `0xFF` (NaN/poison) via `hipMemset` and synced;
  `err` is zeroed. A no-op/partial kernel cannot pass on stale bytes. The
  mock run confirms poison produces nonzero diffs.
- `sat_add_u32`: saturating diff accumulation (`0xFFFFFFFF` sentinel) used for
  all parity diff counters, preventing wrap-to-zero PASS.
- AB/BA timing: per rep, even reps run `v2 -> v3`, odd reps `v3 -> v2`; 64 MiB
  MALL/L2 flush + `hipDeviceSynchronize()` before every timed launch, warmup
  2, reps 10 default; unfused+bitmask timed separately each rep; builder timed
  separately. RESULT lines include spread fields `a_min/a_max/b_min/b_max`
  (Arm A = v2, Arm B = v3) and `u_min/u_max`, plus medians/means and
  `v2_gbps/v3_gbps/fused_gbps/unfused_gbps`.
- Verdict gate: each sweep point prints `speed_ok=1` only when
  `v3_median < v2_median` (both > 0) and `verdict=PASS` only when parity AND
  the strict speed gate pass; `SWEEP_END parity=PASS` requires all 10 parity
  points and both special phases.
- Parity arms per point: v2 fused vs oracle; v3 unfused + builder vs oracle;
  v3 fused vs oracle AND vs v2 snapshot (`v2v3_diffs`, 4 fields) AND vs
  unfused (`uf_v3_diffs`, 4 fields); `(active_mask | force_mask)` equals
  `build_w2_v2_masks_host` for all arms; no `-0.0f` in readback.
- No absolute user-home paths, personal names, hostnames, or private IPs in
  the deliverables.

## Memory budget (`--flush-mb 128`, `--reps 4096` worst case)

| GPU live allocation | Bytes |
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
| 4 mid vectors (oracle, readback, v2 snapshot, unfused snapshot) | 1,536,000 |
| 9 mask vectors (oracle/read/v2/unfused active+force + W2 ref) | 108,000 |
| static force upload copy | 10,800 |
| x | 24,576 |
| 2 route table copies | 640 |
| ids vector (`40 * 4`) | 160 |
| timing vectors (`3 * 4096 * 4`) | 49,152 |
| allocator slack | 64 |
| **Host bound** | **3,687,792 (3.517 MiB)** |

Total worst case at `--flush-mb 128`: **208,851,632 B = 199.176 MiB**
(`< 200 MiB` enforced by `static_assert`; printed budget `195.66 + 3.52 =
199.18`). At default `--flush-mb 64`: **141,742,768 B = 135.176 MiB**.
The 2 KiB LDS table is static shared memory per CTA, not a global allocation.

## Target build and run commands

Build on the dev build host (never on a compute node):

```bash
hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off \
  -fno-fast-math -fno-gpu-flush-denormals-to-zero \
  -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
  --offload-arch=gfx1151 -I. -o w1_relu2_fused_v3_bench \
  w1_relu2_fused_v3_bench.hip -lamdhip64
```

Run on the isolated target node (default 64 MiB flush):

```bash
./w1_relu2_fused_v3_bench --reps 10 --warmup 2 --flush-mb 64
```

Expected acceptance output on silicon: 8 `RESULT` lines (M=4 U=36 then
M=1 U=10, s in 0.00/0.70/0.85/0.90) with all parity diff fields zero,
`v2v3_diffs=0/0/0/0`, `uf_v3_diffs=0/0/0/0`, `err_oracle=0 err_v2=0 err_v3=0
err_unfused=0`, `speed_ok=1`, `verdict=PASS`; 2 `SPECIAL` lines with
`err_oracle=0x0e err_v2=0x0e err_v3=0x0e err_unfused=0x0e err_bits_ok=1 ...
verdict=PASS`; `SWEEP_END parity_points=10 parity=PASS
size_budget_gpu_mib=195.66 size_budget_host_mib=3.52
size_budget_total_mib=199.18`; exit code 0. If ANY point reports
`speed_ok=0` or a nonzero diff, the run exits nonzero and must be treated as
a failure, not shipped.

## Trade-offs, risks, and next levers

- **No silicon timing/GPU parity here** (containment). Offline ISA, mock
  HIP, host parity/emulation, and the embedded v2 baseline are verified; the
  target run is still required before any cluster deploy.
- **LDS bank conflicts** are the main new uncertainty: random byte lookups on
  a 256-entry 8 B table hit ~3.5 cycles per `ds_load_b64` on 64 banks or
  ~4.8 cycles on 32 banks (per-CU LDS). This is why the design also keeps the
  packed W16 4 B table (1 KiB, fewer conflicts, 173 lines) as the next
  experiment if silicon is LDS-bound.
- **13 `s_waitcnt lgkmcnt` waits** in the CT=1 loop (vs v2's 3) are
  compiler-scheduled around 4-load batches and include scalar x loads in the
  same counter; 16 resident waves should hide them, but if silicon shows wait
  stalls the next lever is explicit LDS load batching / prefetch depth 2.
- **SGPR 96 of 102 max** (zero spills) and VGPR 39 leave headroom; any kernel
  edit must rerun the offline ISA audit because SGPR headroom is 6.
- **Scale-exactness**: LUT fast path is proven bit-identical to
  `w1_weight_bits` for all 256 byte values x 252 normal scales (including
  scale 1 subnormal) on host; scales 0/253/254/255 take the unchanged slow
  path. x finite/non-finite scan and route/launch error contracts are copied
  from v2 unchanged.
- Weight loads remain plain aligned `global_load_b128`; no nontemporal cache
  hint was added without silicon measurement.
