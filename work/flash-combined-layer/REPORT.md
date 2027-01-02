# LD-DEC11: combined Mistral 5 Flash full-layer `gfx1151` benchmark + bit-exact gate

Status: host-verified and offline HIP syntax/device-assembly checked only. No
`hipcc` build, no GPU binary execution, no SSH, no cluster access, and no model
weight access were performed here. All deliverables are untracked files under
`work/flash-combined-layer/`; no tracked repo file or study file was modified.

## Deliverables

- `flash_combined_layer_spec.hpp`: canonical host references, deterministic
  fixtures, the W1 -> W2 bridge reference, A32 schedule copy, residual
  reference, memory budget calculator, and negative controls.
- `flash_combined_layer_gfx1151.hip`: cleanly namespaced `gfx1151` wave32
  combined kernels (Q/O materialization, prep, bridge, residual add), legacy
  DSA M1/M4 baseline kernels, and launch wrappers.
- `flash_combined_layer_bench.hip`: cold-MALL AB/BA interleaved benchmark and
  parity gate with bounded CLI and enforced memory budget.
- `test_flash_combined_layer.cpp`: GCC, Clang, and Clang UBSan host suite.
- `REPORT.md`: this file.

## Memory budget (explicit allocations, default `--flush-mb 64`)

`flash_combined_layer_spec.hpp` defines the budget as a compile-time sum and
enforces `gpu + host_bound <= 240 MiB` and `< 256 MiB` with `static_assert`.
`DeviceBuffers::alloc_all()` separately rejects any drift where actual
`hipMalloc` bytes exceed `kGpuBytes` (actual allocated bytes here are
`212,504,020`, 4,100 B under the conservative budget).

| Item | Bytes | MiB |
|---|---:|---:|
| Q/O shared slot: max(raw BF16 5632x5632 = 63,438,848; BF12+CSR packed = 47,624,448) | 63,438,848 | 60.500 |
| Routed MXFP4 W1 arena: 10 experts x 1,958,400 B | 19,584,000 | 18.677 |
| Routed MXFP4 W2 v3 arena: 10 experts x 1,958,400 B | 19,584,000 | 18.677 |
| Shared BF16 W2 `[5632, 2432]` rank-0/1 shard | 27,394,048 | 26.125 |
| 64 MiB MALL/L2 flush buffer | 67,108,864 | 64.000 |
| DSA: 8196-row F16 KV 8,392,704; split states 2,641,920; q/out 131,072 each; merged 132,096; ranks 396,288; entries 65,536; bounds 128; counts 320; A32 KV 9,216; err 4 | 11,900,356 | 11.349 |
| GDP rank-0 (14 heads): state+hist 577,024; cache 172,928; raw 157,696; norm 3,584; out 14,336 | 925,568 | 0.883 |
| Stage/scratch/metadata: proj 90,112; hid 90,112; latent 24,576; shared input 38,912; mid 384,000; active/force 6,000; bridge masks/counts/glists 27,640; slot out 245,760; shared partial 1,441,792; shared out 90,112; layer out 90,112; shared list 9,728+4; keep bits 1,216; shared force 304; v3 force 3,000; v3 safe 24,000; routes 640; QO inv 256; error words 64; slack 4,096 | 2,572,436 | 2.453 |
| **GPU total (worst case, flush included)** | **212,508,120** | **202.663** |
| **Conservative host live bound (allocator/slab, KV host 8.0 MiB, DSA refs, readback, W1/W2 temp, GDP)** | **33,554,432** | **32.000** |
| **Peak explicit GPU + host** | **246,062,552** | **234.663** |

The budget is under `< 240 MiB` and `< 256 MiB`. It does **not** meet the
earlier `< 200 MiB` parenthetical. That is mathematically unreachable with the
explicit 5632x5632 Q/O shape and all listed stages: the GPU allocations alone
are 202.66 MiB before any host parity scratch (64 MiB flush + 60.5 MiB Q/O slot
+ 37.35 MiB W1/W2 + 26.125 MiB shared W2 + 11.35 MiB DSA alone exceed 199 MiB).
Lowering Q/O to one TP3 rank projection shard (for example 2816x5632) would
bring the total near 196 MiB, but would change the explicitly requested
`N=5632, K=5632` Q/O shape. The code keeps the requested shape and the later
hard `< 256 MiB` / `<= 240 MiB` limits. The `--flush-mb` parser is bounded to
`1..64` so the budget cannot be exceeded at runtime.

## What is measured

For each configuration the benchmark runs both arms on the real `gfx1151`
device, verifies every stage against the canonical CPU reference (`diffs=0`,
`d_err=0`), then performs paired AB/BA timing. Before **every** timed layer
launch it runs a 64 MiB MALL/L2 flush kernel and `hipDeviceSynchronize()`.

- **Layer Type 1 (DSA + MoE FFN)**
  - A: raw BF16 Q/O GEMV (`bf12_csr::raw_bf16_gemv`) -> legacy M4 DSA (`U=2048`
    and `U=8192`) -> unfused W1 + standalone `bitmask_build` -> dense MXFP4 W2
    v3 -> dense shared BF16 W2 v2 (+ fixed Split-K reduce) -> residual add.
  - B: BF12+CSR Q/O GEMV (`bf12_csr_gemv`) -> 40-CU Split-K DSA (attn + merge,
    `U=2048` and `U=8192`) -> fused W1 with active/force masks -> bridge kernel
    -> bitmask-gated MXFP4 W2 v3 -> gated shared BF16 W2 v2 (builder + reduce)
    -> residual add.
  - M=4 and M=1. M=1 uses the verified legacy M1 DSA kernel in both arms because
    the verified Split-K kernel is M=4-only. `U=8192` is skipped for M=1: one
    query is limited to `K=2048` keys by the verified DSA specification.
- **Layer Type 2 (GDP + MoE FFN)**
  - A: raw BF16 Q/O projection -> four sequential `gdp_m1_kernel` launches
    (M=4) or one launch (M=1) -> unfused W1 + builder -> dense MXFP4 W2 v3 ->
    dense shared BF16 W2 v2 -> residual add.
  - B: BF12+CSR Q/O projection -> fused `gdp_m4_fused_kernel<final_state>`
    (M=4) or the same single `gdp_m1_kernel` (M=1) -> fused W1 -> bridge ->
    gated MXFP4 W2 v3 -> gated shared BF16 W2 v2 -> residual add.
  - M=4 and M=1, rank-0 GDP geometry (`14` heads), all `s in {0.85,0.90,0.95}`.
- **W1 -> W2 v3 bridge** is a real kernel, launched inside the combined (B)
  timed window. W1 fused emits `mid + active_mask + force_mask`; the bridge
  seeds masks from `active | force | W2 force`, scans only active neuron chunks
  for `safe_min_exp` underflow/nonfinite escalation, ORs any escalated neuron
  across all groups, and compacts ascending group lists/counts. The shared BF16
  W2 builder (`launch_build_active_t`) is also inside the B timed window.
- **Per-stage breakdown** is a separate cold-flushed stage-marked pass after the
  un-instrumented AB/BA timing, so the total median comes from a single
  start/stop event pair around the complete layer.
- The output prints `RESULT`, `STAGES`, `PARITY`, `PARITY_AB`, `SKIP`,
  `ROUND_PROJECTION` lines. The projected sum is explicitly labeled:

  `[40-layer single-rank layer sum; excludes RDMA collectives & LM head]`
  with formula `12 * DSA_layer + 28 * GDP_layer`.

### Routing and fixture choices required by the memory cap

- Route fixture uses the real `top_k=10` and TP3 rank-0/1 FFN shard shapes
  (`W1 [2400,1536]`, `W2 [1536,2400]`, shared W2 `[5632,2432]`). To fit the
  full layer plus 64 MiB flush under 256 MiB, all tokens select the same 10
  experts (`U=10`; C=4 entries for M=4, C=1 for M=1). A full M=4 union route
  `U=36` would add `26 * 1,958,400 B` each for W1 and W2 (~97 MiB), exceeding
  both 240 and 256 MiB even before scratch. The kernels support any compact
  route; this benchmark does not claim hostile `U=36` coverage.
- The Q/O projection is one `[N=5632, K=5632]` TP3 rank-0/1 stage (the total
  weight bytes/work of the rank's Q/O pair). Only one representation (raw BF16
  or BF12+CSR) is resident at a time in one shared slot. Before each arm the
  synthetic fixture is materialized into that slot **outside** the timed
  window, then the 64 MiB flush + sync runs, so timed projections read cold HBM
  weights. This is fixture setup, not free in-layer computation.
- Shared BF16 W2 input is a synthetic sparse projection of the Q/O output at
  zero rate `s`; there is no shared-expert W1/up-projection stage in this
  benchmark.
- The final residual add is a deterministic synthetic layer close-out:
  `residual + shared_w2 + mixer_contribution + sum_routed_slots`, with DSA
  mixer dims mapped token-wise and GDP dims repeated modulo `14*64`, routed
  slots summed modulo `1536`; exact order is fixed by `residual_add_reference`
  and the matching GPU kernel.

## Parity contract alignment with A32

- **BF12+CSR**: raw BF16 and packed BF12+CSR projections use the verified
  `bf12_csr` strict lane-tree arithmetic and must match bit-for-bit (`proj`
  diffs=0). The full-size fixture has one deterministic CSR outlier per row and
  15 LUT exponents; host tests round-trip sampled decode8 rows and exercise
  encode/validation/corruption controls on a small tensor.
- **W1**: unfused W1 + standalone builder and fused W1 must both match the
  canonical `w1_entry_reference_host` `mid`, `active_mask`, and `force_mask`
  bit-for-bit (`diffs=0`).
- **Bridge / MXFP4 W2 v3**: the bridge reference is checked against the
  verified `relu2w2::build_entry_masks_lists_host` (`bridge_builder_mismatch=0`
  in host tests), including stress underflow escalation. GPU dense and gated W2
  v3 outputs must both equal the canonical packed dense reference bit-for-bit;
  split states, counts, merged state, and output are checked in the DSA parity
  gate. Scales include normal values only in the combined fixture (special
  scales are covered by the upstream v3 host tests).
- **Shared BF16 W2 v2**: dense and gated GPU outputs must both equal the
  canonical fixed S=16 Split-K tree reference bit-for-bit; the gated active
  list/count must equal `build_active_list_host` (`diffs=0`).
- **GDP**: M1x4 sequential baseline and fused M4 final-state kernel must match
  `gdp_step_m4` output and the sequential M1 final state/history bit-for-bit;
  M=1 matches `gdp_step_m1(b, base, 0)`.
- **DSA / A32**: `A32Schedule` in `flash_combined_layer_spec.hpp` reproduces
  `lab/a32-flash-parity-unification`'s fixed `past=5, splits=3` schedule. The
  parity probe requires CPU `M1 == M4` bit-exact for both dense and controlled
  fixtures, and requires the GPU 40-CU Split-K M4 path (3 splits per rank +
  CP3 merge) to match CPU `M4` bit-for-bit. For each `U=2048/8192` config, the
  GPU Split-K path's split states/counts/merged/output must equal
  `splitk_attn_emu` + `splitk_merge_emu` bit-for-bit and stay within the
  canonical `2e-5` max-abs tolerance versus `splitk_ref_fp32`; legacy M4 and
  legacy M1 outputs/states must equal their host emulators bit-for-bit.
  As noted in A32, the requested FP64 `5.38e-8` bound is impossible on combined
  fixtures with FP32 output; the gate uses the bit-exact canonical emulators +
  the `2e-5` FP32 envelope and A32 M1==M4 exactness instead.
- Every parity run checks all 16 error words are zero; any mismatch prints
  `PARITY ... FAIL` and exits 1.

## Host verification (CPU 7 pinned)

Commands (run from the worktree root, with `ulimit -v 1048576`):

```sh
STUDY_ROOT=/path/to/HaloMesh-DSpine-study-20261228
flags=(-std=c++20 -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror \
       -D_GLIBCXX_ASSERTIONS -march=native)
incs=(-I"$STUDY_ROOT/research128/flash/round-aa-cross" \
      -Iwork/flash-combined-layer)
nice -n 19 ionice -c 3 taskset -c 7 g++   "${flags[@]}" "${incs[@]}" work/flash-combined-layer/test_flash_combined_layer.cpp -o /tmp/fc_test_gcc
nice -n 19 ionice -c 3 taskset -c 7 clang++ "${flags[@]}" "${incs[@]}" work/flash-combined-layer/test_flash_combined_layer.cpp -o /tmp/fc_test_clang
nice -n 19 ionice -c 3 taskset -c 7 clang++ "${flags[@]}" -O1 -g -fsanitize=undefined -fno-sanitize-recover=all \
  "${incs[@]}" work/flash-combined-layer/test_flash_combined_layer.cpp -o /tmp/fc_test_ubsan
nice -n 19 ionice -c 3 taskset -c 7 /tmp/fc_test_gcc   > /tmp/fc_gcc.log
nice -n 19 ionice -c 3 taskset -c 7 /tmp/fc_test_clang > /tmp/fc_clang.log
nice -n 19 ionice -c 3 taskset -c 7 /tmp/fc_test_ubsan > /tmp/fc_ubsan.log
cmp /tmp/fc_gcc.log /tmp/fc_clang.log && cmp /tmp/fc_gcc.log /tmp/fc_ubsan.log
```

Result: GCC 16.2.1, Clang 23.1.8, and Clang UBSan all exit 0 with **byte-identical**
stdout (576 bytes, SHA-256 `7fdf1c5b96ef79ab84366c115e24c1c1948eefda28548db4b86b8d186c0ebfdb`):

```text
FLASH_COMBINED_LAYER_HOST_TESTS
BUDGET gpu_bytes=212508120 host_bound=33554432 total_bytes=246062552 total_mib=234.66
QO lut_head=122 inv130=15 layout_bytes=47624448 csr=1 small_raw_pk_diffs=0
W1W2 U=10 zeros=86400 active_pop=2400 w2_hash=d72f2fc591e4269d bridge_mismatch=0 underflow_groups=4
SHARED_W2 active=365 zeros=2067 hash=5528ce742625c028 sample_rows=4 parity=0
RESIDUAL hash=17a2dc6deaac2b45 negative_control=1
A32 dense=0 M1_M4_diffs=0 hash=2dc8fe567a0772d4
A32 dense=1 M1_M4_diffs=0 hash=364a716c96ae58e6
GDP h=4 M1_M4_diffs=0 hash=7c0a889594cf466e
HOST_TESTS_PASS
```

Coverage includes: full memory calculation; Q/O metadata, sampled full-row
decode8 + CSR outlier round-trip, small BF12 encode/decode/raw-vs-packed matmul
and malformed/truncated corruption controls; full-geometry W1/W2 v3 fixture
oracle parity, exact `s=0.90` zero count, bridge vs v3 builder, underflow
escalation ON/OFF and invalid-top-k negative controls; shared BF16 W2 sampled
full reference rows and active-list count; residual add reference plus mutation
negative control; A32 dense/controlled M1==M4 bit-exact; GDP M1==M4 bit-exact.
A separate host smoke check also verified all six `(M,s)` StageRef fixtures,
the 10-expert W2 fixture has zero force masks, and DSA U=2048/8192 host
references stay at `2.01e-7` / `2.46e-7` max-abs vs FP32 (both <= `2e-5`).

## HIP syntax and offline device-assembly check (no hipcc, no GPU)

Using ROCm clang 22.0.0 (`/usr/lib64/rocm/llvm/bin/clang++`) with the mandatory
flags, both passes completed with zero warnings/errors:

```sh
CLANG=/usr/lib64/rocm/llvm/bin/clang++
INC="-I$STUDY_ROOT/research128/flash/round-aa-cross -Iwork/flash-combined-layer"
$CLANG -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math \
  -x hip --offload-host-only --rocm-path=/usr -nogpulib -fsyntax-only $INC work/flash-combined-layer/flash_combined_layer_bench.hip
$CLANG -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math \
  -fno-gpu-flush-denormals-to-zero -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
  -fhip-fp32-correctly-rounded-divide-sqrt -x hip --offload-device-only \
  --offload-arch=gfx1151 --rocm-path=/usr -nogpulib -fsyntax-only $INC work/flash-combined-layer/flash_combined_layer_bench.hip
```

An offline `--offload-device-only -S` audit of the new combined kernels showed:
Q/O fill kernels 44-46 VGPR, `prep_kernel` 44, `v3_bridge_kernel` 45 VGPR /
1028 B LDS, `residual_add_kernel` 44; all with zero private segment/scratch and
zero FP64 instructions. Legacy/split-K/GDP/FFN kernels are included unchanged
from their verified sources; a full `hipcc` ISA audit remains a Stage 4 gate.

## Exact target build and run command (dev build host, not a compute node)

The upstream DSA report requires correctly-rounded FP32 division for its `/`
paths; the flag is included here even though the short prompt list omitted it.
Substitute the read-only `round-aa-cross` include path for your build host.

```sh
hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off \
  -fno-fast-math -fno-gpu-flush-denormals-to-zero \
  -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
  -fhip-fp32-correctly-rounded-divide-sqrt \
  --offload-arch=gfx1151 \
  -I"$STUDY_ROOT/research128/flash/round-aa-cross" \
  -Iwork/flash-combined-layer \
  -o flash_combined_layer_bench work/flash-combined-layer/flash_combined_layer_bench.hip
./flash_combined_layer_bench --reps 10 --warmup 2 --flush-mb 64
```

CLI bounds: `--reps 1..1000`, `--warmup 0..1000`, `--flush-mb 1..64`. Any
parity mismatch or nonzero stage error exits 1; the device must report
`gfx1151`, wave32, and at least 1024 threads/block.

## Boundaries: measured vs excluded

Measured in the timed combined layer: the listed Q/O projection, DSA attention
or GDP recurrence fixture, routed MXFP4 W1, bridge (B) / standalone builder (A),
routed MXFP4 W2, shared BF16 W2, shared W2 builder (B), and synthetic residual
close-out. Timing is single-stream, cold-MALL, AB/BA paired, with per-stage
breakdown from a separate cold pass. Projected 40-layer sums are single-rank
layer sums only and exclude RDMA collectives and LM head.

Excluded: gate/router logits and top-k routing; `routed_expert_down_proj` /
`routed_expert_up_proj`; slot combine weights and `routed_expert_norm`; shared
expert W1/up-projection; RMSNorm/input norms and wide residual streams; DSA
indexer/KV cache management/top-k selection; GDP projections and state
commit/sampling; CP3/RDMA all-reduce; model weight loading; rank-1 GDP (`13`
heads; rank-0 `14` heads is used); full M=4 `U=36` expert union; M=1 Split-K
DSA; real-model parity, TTFT/prefill/decode tok/s, and device RSS/driver memory
accounting. No production code, engine config, or target node was touched.
