# A36 Grouped-MoE BM128 — standalone gfx1151 verification and microbenchmark spec

Target: `gfx1151` (wave32), one grouped-prefill call per process variant.
Scope: validate the opt-in `HALOMESH_GROUPED_BM128=1` kernel path against the
default BM16/32/64 path shipped at `db0143abed1c91c5c69f984f0cd69f7df934949d`.

## 1. Build inputs and constraints

- Apply `a36_grouped_bm128_vs_b8.patch` from the repository root.
- Build on the dev/build machine with `--offload-arch=gfx1151`; never compile on
  compute nodes.
- Keep the existing official tests and runtime thresholds unchanged:
  `HALOMESH_MOE_GROUPED_MIN_M`, routing, CSR generation and scratch sizing are
  not modified by the patch.
- The gate is read once per process. Run the baseline and candidate in separate
  processes (A/B/A/B process interleaving), or compare two binaries built with
  the same flags; do not expect `setenv` inside one process to switch the path.

## 2. Build and static/resource checks (build host)

From the repository root, with the patch applied:

```bash
cmake -S kernels -B build-a36 -DTARGET_GPU_ARCH=gfx1151 -DTARGET_WGPS=20 \
      -DHALOMESH_TIER1_EAGER_FUSIONS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-a36 -j
ctest --test-dir build-a36 --output-on-failure
python3 kernels/tests/audit_isa.py gfx1151 \
        build-a36/libhalomesh_kernels.so build-a36/halomesh_kernel_bench -v
```

Direct device-object syntax/resource compile (equivalent to the CMake custom
command, for a single-object audit):

```bash
hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -Wall -Wextra -fPIC \
      -fvisibility=hidden -Ikernels/include -DHM_TARGET_ARCH="gfx1151" \
      -DHM_TARGET_WGPS=20 -DHM_TIER1_EAGER_FUSIONS=0 \
      -c kernels/hip/linear.hip -o /tmp/linear-a36.o
```

Required ISA/resource gate for the four new kernels
(`grouped_project_bm128<First,Shared>` for `(true,false)`, `(true,true)`,
`(false,false)`, `(false,true)`, plus `grouped_schedule_bm128`):

- `wavefront_size: 32`;
- `vgpr_spill_count: 0`, `sgpr_spill_count: 0`, `uses_dynamic_stack: false`,
  `private_segment_fixed_size: 0`;
- no `*_f64*` instructions and no `scratch_*` symbols in the linked images;
- `group_segment_fixed_size` for each `grouped_project_bm128` kernel is
  `26112` bytes (<= 32 KiB); two concurrent CTAs would use 52224 bytes;
- `VCC`/WMMA instructions remain `v_wmma_f32_16x16x16_bf16_w32` (wave32);
  `grouped_schedule_bm128` uses 132 bytes of static shared state.

Existing device checks with the gate off (regression gate):

```bash
build-a36/halomesh_kernel_bench --grouped-check
build-a36/halomesh_kernel_bench --v16b-check
env -u HALOMESH_GROUPED_BM128 build-a36/halomesh_kernel_bench --grouped-check
```

Do not use `HALOMESH_GROUPED_BM128=1 halomesh_kernel_bench --grouped-check`
as the primary A36 parity check: its legacy `grouped_tails` descriptor assertion
expects the old BM16/32/64 descriptor layout and was not changed by this
opt-in kernel patch. Use the standalone parity harness below for A36 device
parity.

## 3. Standalone parity harness

The harness is a small HIP executable (or two binaries from the same source)
using only the public API and `kernels/hip/grouped.hpp` for scratch layout:

1. Allocate BF16 `x[M,K]` with a fixed seed; allocate `E=384` raw MXFP4 experts
   plus one shared FP8 expert (`K=5120`, `H=768`, top-k 6), with finite packed
   weights (avoid scale code 255 and FP8 NaN encodings). For the U2 run, upload
   the same expert data bytes and a valid `hm_scales2` (`codes`, `lut`, `pages`,
   `exceptions`, `values`) that decodes to the same raw scales; verify
   `hm::valid_u2` on every expert.
2. Build deterministic route traces using real
   `hm_moe_route_topk6_fp32` or the fixed A33/A36 trace generator. Cover at
   least:
   - `M = 1, 6, 16, 17, 32, 33, 48, 64, 65, 72, 81, 128, 129, 512, 1024,
     1025, 2048, 4096`;
   - uniform random routing and three-hot-expert skew routing;
   - the ragged `v9::tail_counts` fixture
     `{65,1,15,16,17,31,32,33,47,48,49,63,64,0,5}` (M=81), including empty
     experts and every partial-band boundary 1..129;
   - raw MXFP4 and HMU2 paths via `hm_moe_grouped_prefill` and
     `hm_moe_grouped_prefill_u2`.
3. Run the same input twice in separate processes with
   `HALOMESH_GROUPED_BM128=0` and `HALOMESH_GROUPED_BM128=1` on the same build.
   Check before timing:
   - zero `device_error` and `HM_OK` return for valid requests;
   - bit-exact FP32 output (`memcmp` over `y[M,K]` words) between the two
     variants for every shape, skew and weight encoding;
   - bit-exact route/quantization/mid behavior is implied by equal outputs; also
     verify invalid CSR, duplicate/out-of-range IDs, nonfinite input/route and
     scale 255 / FP8 NaN requests return the same error codes in both variants;
   - descriptor count readback (via `hm::GroupedScratch`) is nondecreasing with
     expert route count, uses rows <= 128, never spans experts, and never
     exceeds `hm::tile_limit(M, 384)` / `tile_capacity`; the A36 shared path
     uses the arithmetic one-expert descriptor mapping.
4. Timing: after 4 warmups, collect 10+ timed launches per variant per shape
   with HIP events on the same stream; report median, min/max or spread, and
   interleave baseline/candidate process runs to cancel drift. Record GPU clock,
   temperature/power profile and `HM_TARGET_ARCH`/`TARGET_WGPS`. Keep the host
   CPU quiet and pinned if the test machine requires it.
5. Report useful TFLOP/s using the bench's existing `42*M*H*K` prefill
   operation count (six routed experts plus shared, three matrices each) and
   bytes/sweep for the HMU2/raw paths. Log logical panel/sweep counts per expert
   and the observed number of `grouped_bm128_worker` task IDs for attribution;
   actual DRAM bytes require hardware counters and must be labeled as measured
   only if collected.

Acceptance gates:

- immediate failure on any bit mismatch, device error, launch status mismatch,
  out-of-range descriptor, spill/scratch/FP64 ISA finding, or LDS > 26112 B;
- default (`0`) output/behaviour must remain identical to the base binary;
- A36 (`1`) must show no statistically real regression (> 1% beyond noise) on
  any measured shape; expected gains are concentrated in skewed/multi-band
  prefill shapes (especially `M >= 512` uniform and hot-expert skew) where
  repeated column sweeps collapse;
- keep a rollback path: unset `HALOMESH_GROUPED_BM128` (or revert the patch).

## 4. Reporting template

For each shape/config record:
`M, skew, K, H, encoding(raw/U2), variant, median_ms, spread, TFLOP/s,
out_bits_equal, device_error, descriptor_count, tasks, LDS_bytes, VGPR/SGPR,
spills, wave_size`. State explicitly that hardware decode/kernel time is not
inferred from logical sweep counts alone.
