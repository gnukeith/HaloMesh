# A36 Grouped-MoE BM128 v2 — zero VGPR spills

Base: `HaloMesh-dspine2` at `db0143abed1c91c5c69f984f0cd69f7df934949d`.
Supersedes `a36_grouped_bm128_vs_b8.patch`
(`cfa57e81561db468874740cdb16f418917b0ba11a45fa7fd4384a557ae65e705`).
All work is untracked under `work/a36-grouped-bm128-v2/`; zero tracked files,
global configs, weights, remote hosts, `hipcc`, or GPU executions were used.
CPU compiles/tests ran pinned to CPU 9.

## Deliverables

- `a36_grouped_bm128_v2_vs_b8.patch` — cumulative production patch vs `db0143ab`.
- `test_a36_grouped_bm128_host.cpp` — updated C++20 host verification suite.
- `REPORT.md` — this report.

## Patch summary

Exact diffstat vs `db0143ab`:

```
 kernels/hip/grouped.hpp |  66 +++++++
 kernels/hip/linear.hip  | 496 ++++++++++++++++++++++++++++++++++++++++++++++++
 2 files changed, 562 insertions(+)
```

Additive only; `HALOMESH_GROUPED_BM128=1` gate and all pre-existing kernels are
untouched. Maximum LDS remains `26,112 B`/CTA; wave32; exact accumulation order.

## Exact root cause of v1 spills

Reproduced on the build-host compiler toolchain (ROCm clang 22.0.0, device-only
compile with the exact CMake `hipcc` flags; direct clang, no `hipcc`/GPU):

| v1 kernel | VGPR | private B | scratch ops (store/load) |
|---|---:|---:|---:|
| `grouped_project_bm128<true,false,hm_moe_grouped>` | 256 | 40 | 25 (9/16) |
| `grouped_project_bm128<true,true,hm_moe_grouped>` | 256 | 100 | 63 (24/39) |
| `grouped_project_bm128<true,false,U2<hm_moe_grouped>>` | 256 | 96 | 67 (23/44) |
| `grouped_project_bm128<false,false,hm_moe_grouped>` | 234 | 0 | 0 |
| `grouped_project_bm128<false,true,hm_moe_grouped>` | 247 | 0 | 0 |
| `grouped_project_bm128<false,false,U2<hm_moe_grouped>>` | 241 | 0 | 0 |

The 25/63/67 counts match the build-host audit exactly. `scratch_store_b32` is
not local-array lowering here: the optimized LLVM IR for all six kernels had
**zero `alloca`s** (`result[...]`, `next_w[...]` and `mid` were fully
scalarized). The spills are register-allocator VGPR spills, driven by:

1. **Four shape instantiations in one persistent kernel.** `R in {16,32,64,128}`
   was a runtime branch calling four inlined `grouped_bm128_tile` bodies. Lane/
   wave-derived LDS addresses and shape constants were hoisted across the task
   loop and shape branches, inflating live VGPRs.
2. **R=128 W13 accumulator + fragment live set.** `result[2][2][2]` is eight
   `Acc` values = 64 accumulator VGPRs held across the K loop, plus activation
   `lo`/`hi` fragments, weight fragments and WMMA temporaries. LLVM's scheduler
   overlapped adjacent `grouped_dot` calls so multiple weight-fragment sets were
   live simultaneously, reaching the 256-VGPR cap and spilling.
3. **U2 expert descriptor held in VGPRs.** The compiler loaded the used U2
   matrices' `data` + `hm_scales2` fields (`codes`, `lut`, `pages`, `exceptions`,
   `values`) as 22 VGPRs per task (raw `hm_expert` only needs 8), kept live for
   the whole K loop. That descriptor set was the largest U2-specific live range:
   scalarizing it cut U2 W13 by ~21 VGPRs in the fixed variants, whereas raw
   needed only the pointer scalarization.

There was no dynamic array indexing in the v1 IR; the fix targets live ranges,
not indexing.

## Fix

1. **R=128 W13 runs two sequential 64-row passes.** `grouped_bm128_tile<...,64>`
   (BN=64, depth=2) executes once for rows `[0,64)` and once for
   `[64,rows)`, with `sync_lds()` between passes. Per thread the accumulator set
   drops from 8 `Acc` (64 VGPRs) to 4 `Acc` (32 VGPRs), and per K panel the live
   weight-fragment set halves. `grouped_bm128_pass_rows(128,2)=64`,
   `grouped_bm128_depth(128,2)=2`, `grouped_bm128_lds_bytes(128,2)=26112`;
   `static_assert(!(First && Rows == 128))` guards the combined-pass template.
   Both passes iterate K blocks in identical ascending order with identical
   `grouped_dot` arithmetic, so output is bit-exact to v1/baseline. Weight
   bytes/decoding are performed once per 64-row pass (the second pass re-reads
   the same weight tile; an L1/L2 hit is expected but was not profiled). Total
   activation staging and total barrier count are unchanged (R=64 depth=2 does
   159 barriers/pass vs R=128 depth=1's 319/tile). This is the explicit v2
   trade-off; GPU timing was not measurable under containment.
2. **Per-pass lane-address recompute.** `unsigned t = threadIdx.x;
   asm volatile("" : "+v"(t));` at tile entry (same constraint already used by
   `grouped_tile`/`attention_prefill`) prevents hoisting lane-derived LDS
   constants across the persistent task loop and shape branches.
3. **Scalar-uniform expert descriptors.** `tile.id`/`tile.begin` and the
   `hm_weights`/`hm_weights_u2` pointer fields plus `lut` are passed through
   `__builtin_amdgcn_readfirstlane` (`bm128_expert`, `bm128_uniform_ptr`,
   `bm128_uniform_matrix`). Tile selection is CTA-uniform and all lanes are
   active at tile entry, so this is value-preserving; descriptors stay in SGPRs
   instead of holding up to 22 VGPRs across the K loop.
4. **W13 fragment live-range barrier.** `if constexpr (First)
   __builtin_amdgcn_sched_barrier(0);` after each `grouped_dot` caps overlapping
   fragment/accumulator live ranges in the dual-projection path; W2 is
   untouched. Waves supply cross-warp latency hiding.
5. **Geometry helpers updated.** `grouped_bm128_depth` returns 1 only for
   `rows <= 32 && projections == 2`; new `grouped_bm128_pass_rows`; LDS formula
   uses the pass row count. All shapes remain `<= 26,112 B` LDS:
   R16 W13/W2 19,008/19,584; R32 19,584/21,760; R64 26,112/17,408;
   R128 26,112/26,112.

## Verification

### Device ISA / resource audit (no GPU)

ROCm clang 22.0.0, `--cuda-device-only`, exact CMake flags
(`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -fPIC -fvisibility=hidden
-Ikernels/include -DHM_TARGET_ARCH="gfx1151" -DHM_TARGET_WGPS=20
-DHM_TIER1_EAGER_FUSIONS=0`), device ELF unbundled and checked with
`kernels/tests/audit_isa.py` (`inspect_image`; wave32, zero spills, no
`scratch_*`, no `*_f64*`, private segment 0):

| Kernel variant | VGPR | SGPR | LDS B | vgpr_spill | sgpr_spill | private B | wave32 | dyn stack |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `grouped_schedule_bm128<hm_moe_grouped>` | 30 | 53 | 132 | 0 | 0 | 0 | 1 | false |
| `grouped_project_bm128<true,false,hm_moe_grouped>` | 154 | 71 | 26112 | 0 | 0 | 0 | 1 | false |
| `grouped_project_bm128<true,true,hm_moe_grouped>` | 163 | 59 | 26112 | 0 | 0 | 0 | 1 | false |
| `grouped_project_bm128<false,false,hm_moe_grouped>` | 150 | 60 | 26112 | 0 | 0 | 0 | 1 | false |
| `grouped_project_bm128<false,true,hm_moe_grouped>` | 155 | 60 | 26112 | 0 | 0 | 0 | 1 | false |
| `grouped_schedule_bm128<U2<hm_moe_grouped>>` | 30 | 53 | 132 | 0 | 0 | 0 | 1 | false |
| `grouped_project_bm128<true,false,U2<hm_moe_grouped>>` | 168 | 87 | 26112 | 0 | 0 | 0 | 1 | false |
| `grouped_project_bm128<false,false,U2<hm_moe_grouped>>` | 157 | 69 | 26112 | 0 | 0 | 0 | 1 | false |

- 0 `scratch_*` instructions and 0 `*_f64*` instructions in the whole object.
- WMMA instructions remain wave32 `v_wmma_f32_16x16x16_bf16` (60 W13, 36 W2
  static instructions per kernel).
- Maximum VGPR is 168, below the 192 VGPR/8-waves-per-SIMD occupancy threshold;
  maximum SGPR is 87.
- System Clang 23.1.8 device-only compile: W13 143/144/157 VGPR, W2 148/159/155
  VGPR, schedule 30; LDS 26,112, private 0, zero scratch instructions.
- Host-side syntax pass with `--cuda-host-only -fsyntax-only` clean.

### Host test

Ran on the freshly applied patch tree, pinned to CPU 9, flags:
`-std=c++20 -O2 -march=native -fno-fast-math -ffp-contract=off -Wall -Wextra
-Werror -D_GLIBCXX_ASSERTIONS -Ikernels/hip -Ikernels/include`.

- GCC 16.2.1: pass
- Clang 23.1.8: pass
- Clang 23.1.8 UBSan (`-fsanitize=undefined -fno-sanitize-recover=all`): pass
- Identical stdout SHA-256 (all three):
  `4e2a4810822228ab7cd555bf9287286884616a646dfb1e8888426595a4b5c8d5`
- Last line: `OK host cases=18`
- New coverage: R=128 W13 `depth=2`/`pass_rows=64`/`lds_bytes=26112` assertions,
  sequential row-pass geometry checks, per-pass loader/activation-strip
  coverage, and `u2-parity-r128 M=72 S K=96 H=64 tiles=171 units=174` (raw and
  U2 bit-exact parity through the two sequential 64-row passes).

### Patch integrity

Fresh tree at `db0143ab`:

- `git apply --check -C3 --whitespace=error` forward: pass
- `git apply -C3 --whitespace=error` forward: pass
- `git apply --check -R -C3 --whitespace=error` reverse: pass
- Applied `grouped.hpp`/`linear.hip` byte-identical to the tree used for the
  device and host verification above; `git diff --check` clean.

### Not verified here

- `hipcc` CMake build, `ctest`, GPU bit-exact parity/error-path device tests,
  timing, L2/HBM traffic, and occupancy (containment forbids `hipcc`/GPU
  execution). The final 64-row-pass weight re-read (expected L1/L2 reuse) and
  `sched_barrier` ILP trade-off must be measured on the build/GPU host with the
  A36 microbenchmark.

## Rollback

Leave `HALOMESH_GROUPED_BM128` unset/`0`, or `git apply -R` the v2 patch.

## SHA-256 digests

- Patch `a36_grouped_bm128_v2_vs_b8.patch`:
  `bfebcb81db5c5329bf29c0231602c19825ec5bd4fb83d8f1a958719c3d416a49`
- Host test `test_a36_grouped_bm128_host.cpp`:
  `5518c1f5b307313c07b11050980649e5089df007fe97015ba29b076b4e82fba8`
- Host test stdout (GCC/Clang/UBSan identical):
  `4e2a4810822228ab7cd555bf9287286884616a646dfb1e8888426595a4b5c8d5`
- Base commit: `db0143abed1c91c5c69f984f0cd69f7df934949d`
- Superseded v1 patch:
  `cfa57e81561db468874740cdb16f418917b0ba11a45fa7fd4384a557ae65e705`
- Superseded v1 host test:
  `cbe28db8b2dba9f548300fa09bac8b7cfe80a4ac5ebfd083f6754e726c89bf54`
