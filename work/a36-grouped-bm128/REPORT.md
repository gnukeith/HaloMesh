# A36 Grouped-MoE BM128 — production patch report

Base: `HaloMesh-dspine2` at `db0143abed1c91c5c69f984f0cd69f7df934949d`.
Work is confined to untracked `work/a36-grouped-bm128/`; no tracked repository
file, global config, model weight or remote host was touched. No `hipcc`, GPU
execution, `ssh`/`scp`, or writes outside this worktree (other than temporary
`/tmp` patch-apply/compile extracts, removed immediately) were used.

## Deliverables

- `a36_grouped_bm128_vs_b8.patch` — production patch against `db0143ab`.
- `test_a36_grouped_bm128_host.cpp` — C++20 host verification suite.
- `microbench_gfx1151_spec.md` — standalone gfx1151 parity/performance spec.
- `REPORT.md` — this report.

## Patch summary

Exact diffstat:

```
 kernels/hip/grouped.hpp |  59 +++++++
 kernels/hip/linear.hip  | 439 ++++++++++++++++++++++++++++++++++++++++++++++++
 2 files changed, 498 insertions(+)
```

No existing kernel body, routing, dedup, quantization, scratch layout, launch
threshold (`HALOMESH_MOE_GROUPED_MIN_M` in the runtime) or compact benchmark
queue was modified. New code is additive and gated behind
`HALOMESH_GROUPED_BM128=1`; any other value or unset is the original BM16/32/64
path. The gate applies to padded grouped prefill (public raw and HMU2 calls);
`hm::bench::grouped` compact panel modes stay on the baseline path.

## Design notes

**Schedule.** `grouped_schedule_bm128` keeps the existing CSR validation,
expert ordering and `expert_order` duplicate check, but emits one descriptor
per consecutive 128 jobs of an expert (never spanning experts) using
`grouped_bm128_expert_tiles`. A per-expert unit count (two units per full
128-row descriptor plus 1/2 units for a remainder of <=32 / >32 rows) is
prefix-scanned in the same 512-thread block with a second `scan_wave`; inclusive
unit ends are written into `s.ids` only after all ID readers finish. The A36
queue never uses or resets the atomic `s.cursor(...)` path: `s.ids` holds the
dense unit ends for the subsequent W13/W2 routed launches. The descriptor
count fits the existing `tile_limit`/`tile_capacity` (new count <= old
`ceil(h/BM)` count, <= 6M) and error paths still publish `count=0` and reject
with `HM_INVALID_ARGUMENT`. Shared work uses arithmetic one-expert descriptors
(`unit/2`, `first=2*i`, `rows=min(128, m-128*i)`) and leaves routed ends
untouched for the W2 launch.

**Geometry (A36 spec).** Rounded live rows `R in {16,32,64,128}`; `BN=128` for
`R<=32` and `BN=64` for `R>=64`; `D=1` only when `R!=64 && projections==2`,
otherwise `D=2`; `wave_cols=16` at R16 and 32 otherwise; `fragments=1` at R16
and 2 otherwise; two passes only at R128. Thus W13 (N=768) uses 6×128 or
12×64 column tiles and W2 (N=5120) uses 40×128 or 80×64; both BN widths are
handled for both projections. Wave ownership is
`A=BN/wave_cols`, `base=16*(w/A)+64*pass`, `bc=wave_cols*(w%A)`; each live
16-row band is shared by the weight loaders and skipped bands are never read.

**Task queue.** Each projection launches 80 persistent 256-thread workers
(`4*HM_TARGET_WGPS`, default 20 WGPs = 80). Total tasks are
`ends.back()*ceil(N/128)`. Each task binary-searches the unit ends, derives
`x=(id-first*S)*BN`, and skips zero-row or `x>=N` starts uniformly before any
fetch. Each descriptor owns `S*units` consecutive tasks; padding starts are
skipped and every live 16-column fragment has exactly one owner. A CTA barrier
runs at task turnover before reusing the arena.

**LDS arena and pipeline.** One `__align__(16)` static arena of 26,112 B
overlays every shape. Per depth slot it holds activation `BfTile<R>` plus
`scale[2][R/2]` (68·R bytes) and Q weight panels `BfTile<BN>` plus `BN` scales
(68·BN bytes), with no padding arrays. Compact scale indexing is
`c ^ (16*slot)` for D=2 and `c` otherwise. R16 W13 adds 512 B for paired
activation peaks (`wave`/`wave^1`), including shared route=1/unshifted scale
and offset 6M. Static asserts enforce the exact arena size and per-shape LDS
formulas.

The K pipeline preloads packed z=0, synchronizes after prior LDS reads, stages
weights with explicit `(c,b,half)` indices (U2 unpack uses the absolute
`col*blocks+b` index; FP8 scales use `col/32`; scale 255 and FP8 NaN are
rejected; only half 0 writes a weight scale), stages activations over
`4*D*16*ceil(rows/16)` strips in `(row,b,strip)` order (live rows only, final
partial 16-row band zero-filled, scales on strip 0), synchronizes, prefetches
`z+D`, then consumes b in ascending order for all owned passes. The K loop has
`2*ceil(blocks/D)-1` barriers before the epilogue (R128 W13=319, W2=23 for
K=5120/H=768). Weight staging is never conditioned on active bands/waves; only
empty 16-row LDS activation bands are skipped. All barriers are outside
wave-only predicates.

Math reuses the existing `grouped_dot<Shared>`: Bf16 WMMA low half from zero,
high half into that part, `rintf` once only for routed, multiply by activation
scale, `fmaf` with weight scale into the running total. W13/W2 epilogues keep
the production route indexing, peak reduction, E4M3/BF16 rounding, clipping,
shared expert fold (six BF16 slots in packed order, shared BF16 value added
last in FP32), and nonfinite checks. Both raw MXFP4 and HMU2 routed weights use
the same packed decode helpers; shared FP8 uses the existing FP8 decode.

## LDS / VGPR budget

| R | BN | D W13/W2 | LDS B W13/W2 | Accumulators W13/W2 |
|---:|---:|---:|---:|---:|
| 16 | 128 | 1 / 2 | 19,008 / 19,584 | 16 / 8 |
| 32 | 128 | 1 / 2 | 19,584 / 21,760 | 32 / 16 |
| 64 | 64 | 2 / 2 | 26,112 / 17,408 | 32 / 16 |
| 128 | 64 | 1 / 2 | 17,408 / 26,112 | 64 / 32 |

- Maximum LDS/CTA: **26,112 B** (two CTAs/WGP = 52,224 B, below the stipulated
  64 KiB/WGP design budget; below 32 KiB/CTA).
- Packed lookahead is at most 10 logical 32-bit words per lane (W13: 2
  projections × (4 data + 1 code); W2 shared R16/32: 2 load entries), with no
  activation lookahead retained across barriers.
- Accumulator arrays and lookahead arrays are indexed only by compile-time
  template/unrolled indices; no runtime-indexed local arrays, no FP64 types or
  instructions, no scratch/out-of-line device calls, and wave32 WMMA intrinsics
  are used. Source-level checks are clean; actual VGPR count/spills/scratch and
  ISA metadata must be confirmed by the build-host `audit_isa.py` gate below
  (containment forbids `hipcc`/GPU execution here).

## Host verification

`test_a36_grouped_bm128_host.cpp` includes the patched `grouped.hpp` and
production `packed.hpp`/`formats.hpp`. It verifies:

- descriptor helper edge cases for 0..129 jobs, empty experts, 128/129/256
  boundaries, unit thresholds and capacity bounds;
- named plans `M=65, 72, 128, 512, 1024, 4096` uniform + three-hot skew, plus
  `M=1, 17, 33, 129, 1025`; full-width CSR row × 16-column fragment ownership
  for W13 (N=768), W2 (N=5120), shared, and clipped N=96/160/32 tiles;
- all A36 shapes `R=16/32/64/128` with full and partial bands, cell ownership,
  loader entry coverage, activation-strip coverage, empty-band skip counts, LDS
  table/formula static asserts, scale-row bijections and scale/data index
  bounds;
- HMU2 `unpack_scale2` round-trip over LUT/exception pages and scale-255 hazard;
- validation controls (duplicate/out-of-range routes, invalid spans, capacity);
- bit-exact accumulation parity against a baseline BM16/32/64 model (raw
  FP32 gate/up/down, quantized mid groups/scales, BF16 slots, FP32 Y) for
  `M=65,72,128` K=160/H=96, `M=512` K=64/H=32, `M=1025` (BM32 region) and
  `M=1024,4096` K=32/H=32, full K=5120/H=768 at `M=1`, partial R32/R64/R128
  fixtures (`M=24,40,129`), and HMU2-vs-raw scale path parity;
- negative controls: k64 merge fault, band-swap fault, reversed route-sum order
  fault, and suppressing weight loaders belonging to inactive waves (R64
  rows=40 shared path) all produce nonzero diffs.

All three host builds ran pinned to CPU 9 with
`-std=c++20 -O2 -march=native -fno-fast-math -ffp-contract=off -Wall -Wextra
-Werror -D_GLIBCXX_ASSERTIONS` and identical stdout:

- GCC 16.2.1: pass (1.80 s)
- Clang 23.1.8: pass (0.70 s)
- Clang 23.1.8 UBSan (`-fsanitize=undefined -fno-sanitize-recover=all`):
  pass (1.29 s)
- stdout SHA-256 (all three identical):
  `b0d9af0141b3ea5884f30e2a1e0855c07c93bd26a8ded399b8106fd96b4104f0`
- Last line: `OK host cases=18`

Host-test command used (relative paths; repository root):

```bash
flags=(-std=c++20 -O2 -march=native -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror
       -D_GLIBCXX_ASSERTIONS -Ikernels/hip -Ikernels/include)
g++ "${flags[@]}" work/a36-grouped-bm128/test_a36_grouped_bm128_host.cpp -o /tmp/a36_gcc && /tmp/a36_gcc
clang++ "${flags[@]}" work/a36-grouped-bm128/test_a36_grouped_bm128_host.cpp -o /tmp/a36_clang && /tmp/a36_clang
clang++ "${flags[@]}" -fsanitize=undefined -fno-sanitize-recover=all \
  work/a36-grouped-bm128/test_a36_grouped_bm128_host.cpp -o /tmp/a36_ubsan && /tmp/a36_ubsan
```

The scalar host model checks schedule/ownership/staging/math-order parity at
the WMMA K16 call boundaries and does not model the silicon WMMA internal dot
tree, `expf`, barriers or device timing. Those remain build-host gates.

## Build-host verification commands

Run on the dev/build machine with the patch applied from the repository root.
No command above or below uses the owner's local paths or remote nodes.

```bash
# Patch integrity (forward and reverse) on a clean tree at db0143ab
git apply --check -C3 --whitespace=error work/a36-grouped-bm128/a36_grouped_bm128_vs_b8.patch
git apply -C3 --whitespace=error work/a36-grouped-bm128/a36_grouped_bm128_vs_b8.patch

# Device build (gfx1151, configurable WGPS; default target has 20 WGPs -> 80 workers)
cmake -S kernels -B build-a36 -DTARGET_GPU_ARCH=gfx1151 -DTARGET_WGPS=20 \
      -DHALOMESH_TIER1_EAGER_FUSIONS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-a36 -j

# Single-object hipcc verification (same flags as CMake, no device required)
hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -Wall -Wextra -fPIC \
      -fvisibility=hidden -Ikernels/include -DHM_TARGET_ARCH="gfx1151" \
      -DHM_TARGET_WGPS=20 -DHM_TIER1_EAGER_FUSIONS=0 \
      -c kernels/hip/linear.hip -o /tmp/linear-a36.o

# Existing CPU/math and device gate with opt-in default OFF (zero-regression)
ctest --test-dir build-a36 --output-on-failure
env -u HALOMESH_GROUPED_BM128 build-a36/halomesh_kernel_bench --grouped-check
env -u HALOMESH_GROUPED_BM128 build-a36/halomesh_kernel_bench --v16b-check

# ISA/resource audit: wave32, zero spills/scratch/FP64, LDS metadata (no GPU needed)
python3 kernels/tests/audit_isa.py gfx1151 \
        build-a36/libhalomesh_kernels.so build-a36/halomesh_kernel_bench -v
```

For A36 device parity/timing use `microbench_gfx1151_spec.md` (A/B/A/B separate
processes with `HALOMESH_GROUPED_BM128=0` vs `=1`, bit-exact output comparison,
U2/raw, uniform/skew/ragged traces). Note: `halomesh_kernel_bench
--grouped-check` with the gate set to `1` will hit its legacy
`grouped_tails` descriptor-layout assertion (it was intentionally not changed
by this kernel-only patch); run that legacy check with the gate off and use the
standalone harness for A36.

## Verification status

Verified here:
- Host test compiles/runs cleanly under GCC 16.2.1, Clang 23.1.8 and Clang
  UBSan on CPU 9; bit-exact parity, geometry/LDS/loader/activation-strip
  coverage, descriptor/CSR edge cases, U2 scale round-trip and all four fault
  controls pass.
- Patch forward and reverse `git apply --check -C3 --whitespace=error` clean on
  a fresh `/tmp` extract of `db0143ab`; scratch removed; worktree `git status
  --short` shows only `?? work/`.
- Static source scan of the added code: no FP64/double, no runtime-indexed
  local arrays, no external allocation/shared extra buffers; arena size
  enforced by `static_assert`.

Not run here (forbidden containment / build host required):
- `hipcc`/CMake device compile and `ctest` device tests;
- `audit_isa.py` VGPR/SGPR/spill/scratch/FP64/wave32/LDS metadata confirmation;
- GPU bit-exact parity, error-path device tests, timing, L2/HBM traffic,
  occupancy and end-to-end prefill/decode gates.

Rollback: leave `HALOMESH_GROUPED_BM128` unset/`0`, or `git apply -R` the patch.

## SHA-256 digests

- Patch `a36_grouped_bm128_vs_b8.patch`:
  `cfa57e81561db468874740cdb16f418917b0ba11a45fa7fd4384a557ae65e705`
- Host test `test_a36_grouped_bm128_host.cpp`:
  `cbe28db8b2dba9f548300fa09bac8b7cfe80a4ac5ebfd083f6754e726c89bf54`
- Microbenchmark spec `microbench_gfx1151_spec.md`:
  `3ed339dd5ee30de36dec0bb778374f8c4c60a45fde8e5ebcd456d31894924c29`
- Host test stdout (GCC/Clang/UBSan identical):
  `b0d9af0141b3ea5884f30e2a1e0855c07c93bd26a8ded399b8106fd96b4104f0`
- Base commit: `db0143abed1c91c5c69f984f0cd69f7df934949d`
