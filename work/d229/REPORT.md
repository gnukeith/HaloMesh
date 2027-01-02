# d229 — exact one-fork tree-mask attention positions and sibling isolation

**Decision for coordinator A.** The existing `hm_attention` predicate is exact
for a one-fork `1+2x3` tree (7 rows) **if and only if** the host supplies a
bank with the 7 tree rows in the last `<=16` rows, per-row absolute positions
`p0+depth`, per-row `uint16_t` ancestor masks, and ordered index lists whose
visible prefix/ancestor/compressed keys are contiguous in serial order with
non-ancestor tree rows appended as trailing masked columns. Under that layout
all 7 rows of both branches match the serial branch reference bit-for-bit
(visible key sequence, denominator FP bits, peak bits, BF16 output, packed
E4M3 window bytes) on 18 primary configs (`p0=127/128`, layers 2/20/0, 3
prefix histories), the seam sweep, `heads=16/24`, and poisoned-sibling tests.
The missing pieces are host-side interface/plumbing, not a new attention
predicate. One exact kernel guard is justified (`d229.patch`): `p.tree` with
`p.kv==nullptr` cannot isolate siblings because packed pages index by absolute
position/group and siblings share one record.

No speed, device timing, or model claim is made. Evidence level: **L1 math +
L2 simulation + L3 host** (not L4).

## 1. Source ground truth (read-only)

Paths are under `V = review/reference-v8/kernels` unless noted.

| Fact | Source |
|---|---|
| `hm_attention`: `q[M,H,512]` pre-rotation, `kv[N,512]` rotated, `indices[M,width]` ordered selected rows, `positions[M]`, `sink[H]`, `tree[M]` bit `j` permits key `tree_start+j` (<=16 draft rows), `tree_start`, `layer`, packed `pages/gather` path | `include/halomesh_kernels.h:308-327` |
| Validation: `tree` needs 2-byte align, `tree_start<=n`, `n-tree_start<=16`, `m<=16` | `hip/attention.hip:380-389` |
| Predicate: `k=indices[r*width+i]`; reject `k<-1` or `k>=n`; if `k>=0 && tree && k>=tree_start` require bit `(k-tree_start)` in `tree[r]`; else return `k` or `-1` masked | `hip/pages.hpp:56-65` |
| Dispatch: `heads>=16`, `m<16` -> `attention_heads<32>`; `m>16 && heads>16 && width>=256` -> prefill | `hip/pages.hpp:12-15`, `hip/attention.hip:397-410` |
| `attention_heads` is one independent block per query row (`blockIdx.y=r`); no cross-row sharing; tree mask applied via `visible()` | `hip/attention.hip:119-310`, `hip/attention_tile.hpp:12-18` |
| RoPE uses absolute `positions[r]` for Q and inverse output; KV rows already rotated at their absolute position | `hip/attention.hip:39-43,152-155`; `hip/formats.hpp:288-294`; `runtime_ops.hip:411-417` |
| `attention_denom`: `sum=fmaf(previous,change,probability[0]); for i=1..63 sum+=probability[i]` over unrounded FP32 exp values; `prob` stored BF16 for value accumulation | `hip/pages.hpp:29-36`; `hip/attention.hip:245-268` |
| Arithmetic: 64-key online tiles, `score=dot/sqrt(512)`, `high`, `change`, `prob=bf16(exp(score-high))`, sink normalization `delta=sink-high`, dominant `delta>80`, `(acc*s)*s/div`, inverse RoPE, BF16 round, E4M3 window pack | `hip/attention.hip:119-310`; `hip/formats.hpp:166-231` |
| Local heads in V: `16` or `24` (`group_alloc`, `n_groups*kHeadsPerGroup`) | `runtime/src/loader.cpp:127-128,302-303`; `runtime/src/math.cpp:28-40` |
| Compressed window: ratio 2 for layers 2..19, ratio 1 for 20..39, 0 for 0/1; group completes on odd position for ratio 2; page record `64*source + g%rows_per_page` | `runtime/src/runtime_internal.hpp:327-331`; `hip/pages.hpp:77-90`; `runtime_ops.hip:1054-1075` |
| Existing verify attention path sets `pa.tree=nullptr`, `pa.tree_start=0`; `forward_execute` requires `abs_pos == run.p0+k-i` | `runtime/src/forward.cpp:1351-1368,2822-2828` |
| Plan builder creates linear rows `abs_pos=start_pos+k`; ABI has only 64-bit `tree_mask_lo/hi` | `runtime/src/engine.cpp:1513-1514,1610-1611,1737-1738,1879-1925`; `include/halomesh_engine.h:66-71` |

Inputs verified before and after (`sha256sum -c inputs.sha256`): key V hashes
`attention.hip=10993d99...`, `forward.cpp=49c99a73...`,
`runtime_internal.hpp=aeea9068...`, `runtime_ops.hip=891af0af...`,
`hip/pages.hpp=f4058ff1...`; all Q `ma13`, `d179`, `d197`, `a154` manifests
verified.

## 2. Exact one-fork interface built

`d229.cpp` implements the extracted predicate and logical arithmetic replay
(`DotMode::HeadsLayout` = four-wave 128-channel dot split + rotated channels
last as in `test_v9.cpp`; `DotMode::Scalar` = sequential source-oracle dot;
explicit `fmaf` for the first denominator term; exact BF16 rounding and E4M3
window pack).

Tree shape: root row 0 at depth 0; branch A rows 1,3,5 at depths 1,2,3;
branch B rows 2,4,6 at depths 1,2,3 (BFS). `abs_pos[r] = p0 + depth[r]`;
siblings share positions. Masks (16-bit): `0x01, 0x03, 0x05, 0x0b, 0x15,
0x2b, 0x55` for rows 0..6.

Bank layout (`n = P + C + 7`, `tree_start = P + C`):

1. `P = min(p0, 127)` prefix window rows, positions `p0-P .. p0-1`, in
   ascending position order.
2. `C` compressed rows for all groups up to the deepest row:
   - shared groups (completed at position `<=p0` for ratio 2, `g<=p0` for
     ratio 1): one row;
   - sibling-private groups (any group covering a position `>p0`): two rows,
     branch A then B.
   For `p0=127` ratio 2: 64 shared (`g0..63`, group63 = prefix126+root127) +
   2 private (`g64` = A1+A2 / B1+B2) = 66 rows. For `p0=128`: 64 shared +
   4 private (`g64` = root128+child1, `g65` = child2+child3) = 68 rows.
   For `p0=127/128` ratio 1: shared 128/129 rows plus 3 private groups per
   branch (6 rows).
3. 7 tree rows last, in BFS order `0..6`, so `n-tree_start=7<=16` and
   `m=7<=16`.

Per-row ordered index list:

1. prefix window rows for that row's own 128-token window (`lo..p0-1`);
2. visible tree ancestors in depth order (root + own branch to self);
3. visible compressed groups `0..avail-1` in ascending group order, selecting
   the branch-private row for this row and `-1` for a missing page;
4. **trailing** non-ancestor tree rows in BFS order, masked off by `tree[r]`;
5. `-1` padding to the common `p.width`.

The trailing placement matters: putting masked sibling rows between visible
window keys and compressed keys shifts compressed keys across 64-key tile
boundaries and changes online-softmax `high`/`change`/`attention_denom`
order (NC6). Appending them after all visible keys preserves the serial
visible column layout and tile boundaries; all-masked trailing tiles are exact
arithmetic identity (`high=old`, `change=exp(0)=1`, `a=0`, `denom=fma(denom,1,0)+0=denom`,
`acc*=1`), confirmed by exact parity at `width=198/134`.

## 3. Exactness results (`CHECKS total=58 failures=0`, exit 0)

- **Primary matrix**: `p0 in {127,128}`, layers `{2 (cr2), 20 (cr1), 0 (cr0)}`,
  3 prefix histories (18 configs), both branches and all 7 rows, both
  `DotMode::HeadsLayout` and `DotMode::Scalar`, `heads=24`. Every row matched
  the serial branch reference in: visible key ID sequence, denominator FP
  bits, peak FP bits, all 512 BF16 output values, all 528 packed bytes.
- **Seam sweep**: `p0 in {0,1,2,63,64,126,129,255,256}` exact parity.
- **Heads=16** (the other real V local-head value) at `p0=127/128` exact.
- **Multiple histories**: A -> B -> A gives identical A outputs (no hidden
  state/cross-history contamination).
- **Poisoned sibling** at `p0=127/128`: poisoning branch B tree KV and
  branch-B private compressed rows leaves branch A rows and root bit-identical;
  poisoning branch A leaves branch B bit-identical; poisoning each branch
  changes that branch's own rows (canary live).
- **Negative controls all detected**:
  - NC1 chain mask (`0xffff`) leaks siblings and changes denominator bits.
  - NC2 64-bit ABI mask truncation (rows 4..6 lose bits) fails parity; needed
    mask is `7*16=112` bits vs ABI 64 bits (`tree_lo/tree_hi`).
  - NC3 row-index positions `p0+row` fail RoPE parity.
  - NC4 position-indexed shared tree bank (siblings overwrite by position)
    fails parity vs serial A/B and leaks poisoned sibling.
  - NC5 wrong `tree_start` (`P+C+1`) fails mask parity.
  - NC6 reordered selected rows (reversed tree ancestor order) fail ordered
    output parity and change denominator FP bits.
  - NC7 wrong compressed branch mapping fails parity.
  - NC8 compressed group off-by-one at `p0=128` fails parity.
  - NC9 missing page-1 zero key included instead of masked `-1` fails parity;
    correct builder masks it (`-1`).
  - NC10 root window lower bound used for depth rows fails 128-key window
    parity.
  - NC11 packed-pages `p.kv==nullptr` path cannot isolate siblings: siblings
    at one position share one group id/page record.
- **Predicate bounds**: valid returns key, `-1` padding preserved, `k>=n`
  rejected (`-2`), tree bit 0 masks (`-1`).
- **Dispatch conditions**: `m=7<16`, `heads=16/24>=16` selects
  `attention_heads<32>`; `attention_prefill` unreachable for `m<=16`.
- **Device arithmetic note**: CPU replay matches source logical arithmetic and
  the four-wave reduction layout, not WMMA's internal accumulator rounding.
  Device output parity is argued structurally: for `m<16`, `heads>=16`,
  `attention_heads<32>` runs one independent block per row; identical
  per-row `q`, `positions`, `sink`, and ordered visible KV list produce
  identical operations. No device execution or fabricated device math.

## 4. Counters (per layer per step, source-grounded; no device timing)

| p0 | layer/cr | rows tree/branch | gather/unpack bank rows tree/branch/V-contig-7 | comp rows tree/branch | mask bytes vs ABI | width tree/compact/serial | bank bytes tree/branch | tiles tree/compact/serial | LDS barriers/block tree/serial | attention blocks h24 tree/branch | LDS total h24 tree/branch |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 127 | 2/cr2 | 7/4 | 200/196/201 | 66/65 | 14 vs 8 | 198/193/193 | 204,800/200,704 | 4/4/4 | 30/30 | 14/8 | 420/240 |
| 127 | 0/cr0 | 7/4 | 134/131/134 | 0/0 | 14 vs 8 | 134/128/128 | 137,216/134,144 | 3/2/2 | 23/16 | 14/8 | 322/128 |
| 128 | 2/cr2 | 7/4 | 202/197/201 | 68/66 | 14 vs 8 | 198/194/194 | 206,848/201,728 | 4/4/4 | 30/30 | 14/8 | 420/240 |
| 128 | 0/cr0 | 7/4 | 134/131/134 | 0/0 | 14 vs 8 | 134/128/128 | 137,216/134,144 | 3/2/2 | 23/16 | 14/8 | 322/128 |

Additional counted items:
- Planned rows: 7 tree rows vs 4 rows for one serial branch (+3); vs two
  independent serial branches 8 rows, the shared root saves 1 row.
- Bank rows/gathers/unpacks: +4 (p0=127 cr2) or +5 (p0=128 cr2) vs one
  serial branch; vs V contiguous 7-row run: -1 at p0=127, +1 at p0=128.
  Window rows `P+7=134` vs branch `P+4=131` (+3); compressed rows extra
  `+1` at p0=127, `+2` at p0=128 for ratio 2.
- State: per-row positions 7*4=28 B; masks 14 B (`7*2`) vs 8 B ABI (+6 B,
  112 bits needed vs 64); indices 5,544 B vs 3,088/3,104 B branch; bank KV
  +4,096 B (p0=127) / +5,120 B (p0=128) per layer vs branch.
- Synchronization: V single-run shared verify path uses 3 launches/layer
  (`attention_kv_build_direct` + `ring_update_and_shared_indices` +
  `hm_sparse_mla`). Minimal fused tree integration can keep 3 launches if the
  tree bank/index builder replaces the first two; otherwise +1 launch
  (4 total) for a separate tree index/mask kernel. No new host sync or
  readback; extra mask H2D is 14 B/step (positions are already uploaded per
  row). Attention blocks/barriers scale with 7/4 rows at equal width
  (14 vs 8 blocks at heads=24; 420 vs 240 LDS barriers/layer). For cr0
  layers 0/1, the full mask-exercising layout adds one 64-key tile
  (134 vs 128 width, 23 vs 16 barriers/block); the compact ancestor-only
  index list would restore width 128 and 2 tiles if mask filtering of
  trailing siblings is not required.
- No journal/rollback accounting here; D228 owns that. Siblings must not be
  written to the ring during evaluation (D228's suffix journal/promotion).

## 5. Minimal source patch

`d229.patch` (dry-run checked on a private copy of `hip/attention.hip`,
applies cleanly at offset 1; pinned V untouched):

- `hm_sparse_mla` rejects `p.tree && !p.kv` with `HM_INVALID_ARGUMENT` and
  documents why: packed pages index keys by absolute position/group, so
  siblings at one position share one record and cannot be isolated. Existing
  tree tests use `p.kv != nullptr`; no test uses tree with packed pages.
- No larger HIP patch is justified by this host evidence: the existing
  16-bit predicate and `attention_heads<32>` row independence are sufficient
  once the host supplies the exact bank/indices/masks; wiring the engine plan
  and journal belongs to coordinator integration with D228.

## 6. Exact integration point for coordinator A

1. **Plan/row metadata**: `runtime/src/engine.cpp:1879-1925` currently emits a
   linear chain `abs_pos=start_pos+k`; `forward.cpp:2822-2828` rejects
   duplicate `abs_pos`. For one-fork rows, allow BFS rows with
   `abs_pos=p0+depth`, and carry per-row `uint16_t` masks (112 bits for
   `1+2x3`); the existing 64-bit `StepPlan.tree_lo/hi` and
   `hm_step_batch_t.tree_mask_lo/hi` are insufficient (NC2).
2. **Attention bank/index builder**: in `runtime/src/forward.cpp` single-run
   shared-bank verify branch `1330-1373` (and `1351-1368` where
   `pa.tree=nullptr`, `pa.tree_start=0`), replace the position-indexed
   `attention_kv_build_direct`/`ring_update_and_shared_indices` path for tree
   rows with a tree-aware bank builder:
   prefix window rows, shared/private compressed rows (branch-private groups
   from `p0` onward), 7 tree rows last at `tree_start=n-7`; ordered indices as
   in §2; `pa.positions` = per-row absolute positions; `pa.tree` = 7 `uint16_t`
   masks; `pa.m=7`, `pa.n=tree_start+7`, `pa.width=198` (or compact
   `193/194`).
3. **Compressed rows**: for ratio-2 layers, group parity and page record
   mapping must follow `p0` parity: at `p0=127` private group64 per branch;
   at `p0=128` private groups64 and65 per branch; missing page -> index `-1`,
   never a zero key. D228 owns compressed-state/private state and ring/journal
   promotion; do not write sibling rows into the ring during attention.
4. **Kernel guard**: apply `d229.patch` to reject `p.tree && !p.kv`.

**One falsifier:** If any tree row's ordered visible key list, denominator FP
bits, BF16 output bits, or packed window bytes differs from the serial branch
reference for the same prefix/branch/position, or poisoning a sibling changes
the other branch, the integration is not exact. Run:

```sh
cd work/d229 && ./run.sh
```

Expected: `CHECKS total=58 failures=0` (exit 0), inputs verified before/after,
`results.txt` regenerated; `sha256sum -c manifest.sha256` passes. The patch
dry-run was checked separately against a private copy of `hip/attention.hip`.

## 7. Limits and gaps

- Host only; no HIP build, device execution, model, weights, network, or
  timing. No throughput/speed claim.
- CPU replay models logical scalar arithmetic and the four-wave reduction
  layout; it does not simulate WMMA internal rounding. Device parity is
  structural (per-row independent `attention_heads<32>` blocks with identical
  inputs/order), not measured on silicon.
- Compressed KV rows are synthetic bank rows with shared/private identity and
  page mapping; compressor projection arithmetic is not simulated (D228/state
  path owns it).
- Only one-fork `1+2x3` (7 rows); general multi-fork trees up to 16 rows are
  not claimed. `m<=16` and `n-tree_start<=16` are the real kernel limits.
- The full mask-exercising layout appends trailing masked sibling rows; compact
  ancestor-only indices reduce width/tiles but rely on index construction
  rather than mask filtering. Both are counted above.
- No journal, rollback, pages allocation or promotion implemented; D228 owns
  those. Pinned V and all inputs untouched; only `work/d229` written.

## 8. Scanner notes and cleanup

- `integrity/scripts/ml_redflag_scan.py --files d229.cpp`: 5 CHECK SEED
  hits; all are deterministic synthetic fixture seeds for the reported matrix
  (variants/histories/seam cases), all executed and reported, none
  cherry-picked. **Justified.**
- `performance/scripts/perf_redflag_scan.py --files d229.cpp`: 8
  CHECK LOGGING_IN_PATH hits; all are standalone host test-harness `printf`
  output, no engine/kernel/hot-path code, no device changes. **Justified /
  false positive.**
- No build directory, debug file, or scratch outside `work/d229` remains; all
  pinned inputs and tracked files untouched; no commit made.
