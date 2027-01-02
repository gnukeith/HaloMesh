# Stage 4 Pre-Deploy Review — Reviewer B (independent review)

**Target:** `cand-c-v5-cross` (`cand-c-v4b` + `LD-DEC16` A36 Grouped-MoE BM=128 v2)
for pairing with `halomesh-control-plane-cand-c-v3c` (`b865cba1...`)

## Verdict: APPROVE

All required checks pass. No blocking defect found. Two expected caveats:
the A36 path is env-gated (`HALOMESH_GROUPED_BM128=1`) and therefore the ctest
run exercised baseline paths with the gate unset; GPU timing/parity of the A36
path remains for the build/GPU host (as designed for this containment).

## 1. Artifacts, drift, ABI

Start and end SHA-256 identical for all five pinned artifacts:

| Artifact | SHA-256 (start = end) | Mode |
|---|---|---|
| `a36_grouped_bm128_v2_vs_b8.patch` | `bfebcb81db5c5329bf29c0231602c19825ec5bd4fb83d8f1a958719c3d416a49` | 0644 |
| `test_a36_grouped_bm128_host.cpp` | `5518c1f5b307313c07b11050980649e5089df007fe97015ba29b076b4e82fba8` | 0644 |
| `runtime/libhalomesh_runtime.so` | `68e70a0455eaca1793ccb2f9bd76ecc9edd79565cd5c83ad26a69b9247a6d759` | 0555 (`555`) |
| `kernel/libhalomesh_kernels.so` | `16dcc3967ed37c08d697705506071a0a17ce03479397f22610a21048846b0c20` | 0555 (`555`) |
| `kernel/halomesh_kernel_bench` | `445e4a5dd6a1c7cb1f0182950fe80c5331a355ca2980e86b83bc9cf5ddbfa917` | 0555 (`555`) |

- `sha256sum -c artifacts.sha256` in `cand-c-v5-cross`: all 4 OK (incl. `.a` `e5739f1c...`).
- `diff -rq cand-c-v4b-cross/src cand-c-v5-cross/src`: only
  `kernels/hip/grouped.hpp` and `kernels/hip/linear.hip` differ (zero drift).
- Copied `cand-c-v4b-cross/src` to `/tmp`, applied the patch (`patch -p1`, clean),
  then diffed the whole tree against `cand-c-v5-cross/src`: zero differences.
  Patch is additive-only: 543 `+` content lines, 0 `-` lines (2 files).
- `nm -D --defined-only` excluding random per-TU `__hip_cuid_*`:
  - runtime: 22 symbols, identical (`hm_engine_*`).
  - kernels `.so`: 57 symbols, identical (`hm_*`, `_Z26index_513...`).
    Only six BSS `__hip_cuid_*` UIDs differ (normal hipcc TU rebuild).
  - bench: 0 exported defined symbols both.
  - `--undefined-only` sets identical for all three.

## 2. Deep kernel audit (`grouped.hpp` + `linear.hip`)

- **Opt-in + isolation:** `grouped_bm128_enabled()` caches exact `"1"` from
  `HALOMESH_GROUPED_BM128`; branch only when `gate == Panel::padded &&
  down == Panel::padded`. Baseline `grouped_schedule`/`grouped_quant`/
  `grouped_project` path untouched (patch additive). Same 4-kernel order:
  routed W13, shared W13, routed W2, shared W2 (W2 shared reduction reads routed
  W2 `s.out` after it is written; stream-ordered).
- **Geometry/LDS:** static_assert ties `used_bytes` to
  `grouped_bm128_lds_bytes`: R16 19,008/19,584; R32 19,584/21,760;
  R64 26,112/17,408; R128 26,112/26,112 (W13/W2). Max = 26,112 B arena,
  `align(16)`, every panel offset 16B-aligned. Peaks scratch 512 B accounted at
  `arena + depth*slot_bytes` (R16 W13 only).
- **W13 R=128:** split into two sequential `grouped_bm128_tile<...,64>` calls
  (`[0,64)` then `[64,rows)`) with `sync_lds()` between; `static_assert(!(First
  && Rows==128))`; W2 R=128 uses `passes=2` (`base = 16*(wave/A)+64*PSS`).
  K-block order ascending per pass; accumulators disjoint rows; exact parity.
- **Barriers:** `sync_lds()`/`__syncthreads` always outside wave-guarded code
  (`if (col<n)` contains no barriers; R16 peaks `sync_lds` unconditional after
  first d-loop; task-loop and split-pass syncs unconditional). Staging→sync→
  consume→next-z sync ordering prevents panel overwrite races; `fetch_panel`
  touches registers only.
- **Weight loader safety:** `entries = bn*depth*halves`, `loads<=2`,
  `i=(c*depth+b)*halves+h` inverse verified; `loads`/lanes inactive or
  `gcol>=n`/`block>=blocks` skipped at fetch and stage; panels for inactive
  depth slots never consumed (`if (z+b>=blocks) break`). Full loader/strip
  coverage checked for live rows 1..pass_rows, staged=16*ceil(live/16), empty
  padding bands written zero. No row-dependent loader drops (fault control
  `drop_loaders` catches one).
- **Bounds:** descriptor cap 128 (`expert_tile(...,128)`), rows>128 splits via
  `pos+=128` (129→128+1); unit ends stored per descriptor in reclaimed `s.ids`
  (≤6M entries, after order scan + barrier); consumer binary-searches ends and
  maps 1-unit (bn128, R≤32) vs 2-unit (bn64) tiles; x = `(id-first*stripes)*bn`
  with `x>=n` skip; partial N multiple32 cannot split a 16-col fragment;
  `s.order`/`s.out`/`mid_scale`/`p.y` indices match baseline formulas. Scratch
  sizing unchanged; descriptor count ≤ baseline tile_limit/capacity.
- **Parity:** indices match baseline exactly (FP4 `col*blocks+block`, FP8
  `(col/32)*blocks+block` + data `2i+half`, U2 `codes[si/16]` then
  `unpack_scale2`), `decode_weight<true>` FP8 vs `decode_weight<false,true>`
  MXFP4, `grouped_dot<Shared>` rint/FMA order identical, scale row permutation
  `c^(16*slot)` collision-free per slot and read/write symmetric.
  `bm128_uniform_matrix` fields match `hm_scales2` order
  (`codes,lut,pages,exceptions,values`); readfirstlane applied only to
  CTA-uniform descriptors/tile id/begin (tile id/begin already readfirstlane'd).
- **Errors:** schedule invalid expert/span/CSR/route duplicates sets `count=0`
  and `reject(HM_INVALID_ARGUMENT)`; `grouped_quant` unchanged; project rejects
  scale 255 (raw + unpacked U2), NaN FP8 flags in `decode_weight<true>`,
  nonfinite hidden/mid/down/store values; all via atomicCAS into same err.

## 3. ISA, linkage, hygiene, ctest log

`audit_isa.py -v gfx1151` re-run on all 3 ELFs (ROCm LLVM from
`/usr/lib64/rocm/llvm/bin`):

- `runtime/libhalomesh_runtime.so`: **1073 kernels**, 7 images, wave32, 0 spills/scratch/FP64 (wmma 2392).
- `kernel/libhalomesh_kernels.so`: 837 kernels, 6 images, wave32, 0 spills/scratch/FP64.
- `kernel/halomesh_kernel_bench`: 848 kernels, 7 images, wave32, 0 spills/scratch/FP64.

New kernels (same in all 3 ELFs): `grouped_schedule_bm128` 30 VGPR/53 SGPR/
132 B LDS/0 spills; projects 150–168 VGPR, 59–87 SGPR, **26,112 B LDS**,
0 private/spills, wave32; WMMA 60 (W13) / 36 (W2). `private_segment_fixed_size=0`.

- `ldd`: only `libamdhip64.so.7`, `libibverbs.so.1`, `libcrypto.so.4`,
  `libstdc++`, `libm`, `libgcc_s`, `libc` (no unresolved, no RPATH/RUNPATH).
- `strings` scan: no `/home/`, `user`, private LAN IPs, keys, or worktree
  paths in any ELF. Patch itself has no PII.
- `cand-c-v5-cross.log`: kernel ctest **15/15 passed (0 failed, 24.89 s)**
  incl. `abi`; runtime ctest **10/10 passed (0 failed, 13.36 s)**; log's
  audit counts match (1073 runtime) and final artifact hashes match current
  files; ends `CAND_C_V5_CROSS=PASS`. `HALOMESH_GROUPED_BM128` unset during run.

## 4. Host test (fresh patched tree, CPU 3 via taskset)

Flags: `-std=c++20 -O2 -march=native -fno-fast-math -ffp-contract=off
-Wall -Wextra -Werror -D_GLIBCXX_ASSERTIONS -Ikernels/hip -Ikernels/include`.

- GCC 16.2.1: pass, `OK host cases=18`
- Clang 23.1.8: pass, `OK host cases=18`
- Clang 23.1.8 UBSan (`-fsanitize=undefined -fno-sanitize-recover=all`): pass
- Identical stdout SHA-256 all three:
  `4e2a4810822228ab7cd555bf9287286884616a646dfb1e8888426595a4b5c8d5`
  (matches producer REPORT).
- Covers geometry/LDS asserts, full/partial wave+loader+strip coverage for all
  R=16/32/64/128 x First/Shared, partial descriptors 0..129, clipped N/tail
  depth, HMU2/MXFP4/FP8 bit-exact baseline parity incl. R=128 two-pass case
  (`M=72 tiles=171 units=174`), and 4 negative fault controls.

## Notes / follow-ups (non-blocking)

- GPU execution/bench of A36 path was out of containment; opt-in default leaves
  current optimal path unchanged until enabled on build/GPU host.
- Patch and host-test sources are 0644; the three binaries are pinned 0555.
