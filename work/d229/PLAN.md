# PLAN d229 — exact one-fork tree-mask attention positions and sibling isolation

Assignment D229, core 8, work dir `work/d229` (this worktree only). Lock:
`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/8 taskset -c 8`.
Inputs read only: `V = review/reference-v8/kernels` (`hip/attention.hip`,
`hip/attention_tile.hpp`, `hip/attention_prefill.hpp`, `hip/pages.hpp`,
`hip/formats.hpp`, `hip/bench_history.hpp`, `runtime/src/forward.cpp`,
`runtime/src/runtime_internal.hpp`, `runtime/src/runtime_ops.hip`,
`runtime/src/engine.cpp`, `runtime/src/spec.cpp`, `include/halomesh_kernels.h`,
`include/halomesh_engine.h`, `tests/oracle.hpp`, `tests/test_v3.cpp`,
`tests/test_v9.cpp`, `runtime/tests/test_runtime.cpp`) and
`Q = review/cycle/compare-v1/{ma13,d179,d197,a154}`. All four Q manifests verified
before work. No network, model, hardware, HIP/Cargo build, service, upstream
execution, tracked edit, or commit. Dev CPU only, one job, bounded memory/scratch.

## 1. Decision this study serves

Can one fork with a shared root and two length-3 branches (`1+2x3`, 7 rows) be
evaluated exactly by V's real `hm_attention` tree-mask interface (per-row
`uint16_t tree[M]`, `tree_start`, `m<=16`, `n-tree_start<=16`) at positions
`127/128`, varying prefix offsets and multiple histories, without sibling
cross-talk, and what is the exact missing interface + counted cost?

D228 owns journal/state rollback. This study owns only attention positions,
masking, ordered selected rows, page/compressed-window binding and the CPU
predicate/arithmetic replay.

## 2. Source ground truth read from V

- `hm_attention` (`include/halomesh_kernels.h:308-327`): `q[M,H,512]` pre-rotation,
  `kv[N,512]` already rotated, `indices[M,width]` ordered selected rows, `positions[M]`,
  `sink[H]`, optional `uint16_t *tree` bit `j` permits key `tree_start+j`
  (up to 16 draft rows), `tree_start`, `layer`, packed pages path.
- Validation (`hip/attention.hip:380-389`): `tree` requires 2-byte alignment,
  `tree_start <= n`, `n-tree_start <= 16`, `m <= 16`.
- Predicate (`hip/pages.hpp:56-65`): `k = indices[r*width+i]`; reject `k < -1`
  or `k >= n`; if `k >= 0 && tree && k >= tree_start` require bit
  `(k-tree_start)` in `tree[r]`; else return `k` (or -1 masked).
- Dispatch (`hip/pages.hpp:12-15`, `attention.hip:397-410`): for `heads>=16`
  and `m<16`, `attention_heads<32>` is used. Each query row is one independent
  block (`blockIdx.y=r`); no cross-row sharing. Row output parity is therefore
  exact iff row inputs (`q`, `positions`, `sink`, ordered visible KV rows) are
  identical. `attention_prefill` requires `m>16`, so it is unreachable for the
  tree limit.
- RoPE (`hip/attention.hip:39-43,152-155`; `hip/formats.hpp:288-294`;
  `runtime_ops.hip:411-417`): query uses `positions[r]`; KV rows are already
  rotated at their absolute position; output is inverse-rotated at `positions[r]`.
  Position is absolute, not row index.
- Arithmetic (`hip/attention.hip:145-274`; `hip/pages.hpp:29-36`):
  `attention_heads<32>` computes QK with WMMA, divides by `sqrt(512)`, online
  softmax per 64-key tile, `prob=bf16(exp(score-high))`, ordered denominator
  `attention_denom` (first term fused with `previous*change`, then sequential
  `+=`), value accumulation with WMMA, output `bf16((acc*s)*s/div)`, inverse
  RoPE, BF16 round, E4M3 window pack. `attention_heads` uses ordered FP32
  denominator over the 64-key tile; `attention` scalar uses `sum_wave(a+b)`.
  Local heads in V are `16` or `24` (`group_alloc`, `loader.cpp:127-128`), so
  the `attention_heads` path applies.
- Existing runtime verify path (`forward.cpp:1330-1373`): single-run `cnt>1`
  shared bank is position-indexed (`attention_kv_build_direct` /
  `ring_update_and_shared_indices`), sets `pa.tree=nullptr`, `pa.tree_start=0`,
  and `forward_execute` enforces `abs_pos == run.p0+k-i` (`forward.cpp:2826`).
  No host builder builds a tree bank/mask/ordered indices.
- Compressed window (`runtime_internal.hpp:327-331`, `runtime_ops.hip:1054-1075`,
  `hip/pages.hpp:77-90`): ratio-2 layers 2/8/14 complete a group on odd absolute
  positions; group `g` maps page `g/64`, record `64*source + g%64`; layer 20 is
  ratio 1. For a fork, groups covering sibling-private positions differ per
  branch; shared prefix/root groups do not.
- ABI (`include/halomesh_engine.h:66-71`, `engine.cpp:1513-1514,1610-1611,1737-1738`):
  `StepPlan.tree_lo/tree_hi` and `hm_step_batch_t.tree_mask_lo/hi` carry only
  64 bits total, while the device interface needs `16*16 = 256` bits worst case
  (112 bits for `1+2x3`). `flags` bit2 says tree mask valid; nothing reads it.

## 3. Hypothesis, rival, falsifiers

- **H:** The existing `hm_attention` predicate is sufficient for exact
  `1+2x3` sibling isolation if and only if the host builds a bank with all
  prefix window rows, shared/private compressed rows and the 7 tree rows in the
  last `<=16` bank rows (`tree_start = n-7`), per-row absolute `positions`,
  ordered index lists whose visible prefix/window rows precede tree ancestors
  and compressed groups, and per-row 16-bit ancestor masks. The missing piece
  is that host/engine interface, not a new device predicate.
- **Rival:** V's position-indexed shared bank/`shared_kv_index`/row-index
  positions or the packed-pages (`p.kv==nullptr`) gather path can carry the
  tree; or the 64-bit ABI mask is enough.
- **Falsifiers (must fail if H/rival is wrong):**
  1. Any tree row output differs (bits, denominator, or packed bytes) from the
     serial reference for the same branch/prefix/position.
  2. Poisoning a sibling's window KV, compressed KV, or mask bits changes the
     other branch's output.
  3. The tree mask needs more than 16 bits per row or more than 16 masked rows,
     or validation rejects a valid layout.
  4. Position-indexed/row-index or chain-mask negative controls fail to break
     parity (then the test is not exercising the gap).
  5. Packed-pages path can isolate siblings without a bank (would falsify the
     claimed exact failure of `p.tree && !p.kv`).

## 4. Work to build

Standalone C++20 CPU executable `d229.cpp` + `bind.py` + `run.sh`:

1. **Exact extracted predicate replay**: transcribe `attention_index`/`visible`
   (16-bit mask width, `tree_start`, bounds), `attention_denom` (FMA first term
   + sequential order), scalar attention arithmetic (RoPE BF16, QK dot, online
   softmax, BF16 probabilities, value accumulation, inverse RoPE, window pack)
   from V source; no upstream execution.
2. **One-fork interface builder**: for `1+2x3` rows BFS (root, A1, B1, A2, B2,
   A3, B3), `abs_pos=p0+depth`; bank = prefix window rows `[prefix_start,p0)`
   + shared compressed rows + branch-private compressed rows + 7 tree rows
   last; per-row `uint16_t` ancestor mask; per-row ordered index list
   (row-specific prefix window, all 7 tree rows in BFS order with mask hiding
   non-ancestors, row-specific compressed groups); `tree_start`, `n`, `width`,
   `positions`.
3. **Serial reference**: for each branch A/B and depth 0..3, build the exact
   serial visible key list from the same prefix/branch/compressed rows and
   compare denominator bits, output bits, packed BF16/E4M3 bytes. Also compare
   tree-vs-serial visible key sequence and row-independent kernel conditions.
4. **Matrix**: `p0 in {127,128}` primary, seam sweep `{0,1,2,63,64,126,129,255,256}`;
   multiple synthetic prefix histories (varied content/canaries, prefix offsets);
   both branches; page-1 present/missing at the 127/128 seam; compressed
   ratio-2 parity/group cases; `1+2x3` and page table/record mapping.
5. **Negative controls / strongest competitors**:
   - original unchanged V predicate with chain mask (all bits set) -> sibling leak;
   - original V position-indexed shared bank (siblings share row by position);
   - row-index positions `p0+row` instead of `p0+depth` (RoPE mismatch);
   - 64-bit ABI mask truncation of the 112-bit `1+2x3` mask;
   - wrong `tree_start`/mask width >16 -> validation failure or leak;
   - reordered selected rows (tree/compressed order swapped) -> denominator/output bits;
   - wrong compressed group parity/branch mapping at 127/128;
   - missing page-1 record -> zero-key vs masked key;
   - packed-pages `p.kv==nullptr` sibling collision exact failure.
6. **Cost counters**: planned rows (7 vs serial branch 4), bank window rows,
   shared/private compressed rows, bank KV bytes per layer, mask bytes
   (7*2=14 B vs ABI 8 B), indices bytes, extra gathers/unpacks, additional
   state, prep launches and synchronization (source-grounded, no device timing).
7. **Minimal source patch** (`d229.patch`): only if justified by a demonstrated
   exact failure; likely the `hm_sparse_mla` guard rejecting `p.tree && !p.kv`
   (packed-pages sibling ambiguity). Dry-run check on a private copy only, never
   edit V.

## 5. Exactness / evidence levels

- **L1 math**: tree depth/positions, compressed group parity and page mapping,
  mask/ancestor counts, byte/launch counts.
- **L2 simulation**: deterministic CPU replay of V predicate and arithmetic.
- **L3 host**: standalone compiled C++20 test executable, negative controls,
  hashes. Not L4; no device timing, no WMMA instruction rounding claim, no model
  or weights, no speed claim. Device output parity argument is source-structural
  (per-row independent block, identical ordered inputs), not measured device
  output; WMMA internal rounding vs scalar oracle is explicitly not fabricated.

## 6. Minimal disproof

One executable run in which (a) every tree row A/B at every tested `p0`/history
matches its serial branch in visible key sequence, denominator bits, output bits
and packed bytes; (b) poisoning sibling window/compressed rows or flipping mask
bits changes the sibling output (leak detected); (c) every negative control
breaks the expected invariant and is reported. Any failed assertion voids the
result.

## 7. Retention / fallback

All artifacts under `work/d229`: `PLAN.md`, `REPORT.md`, `d229.cpp`, `bind.py`,
`d229.patch`, `run.sh`, `results.txt`, `inputs.sha256`, `manifest.sha256`.
Fallback is V unchanged; D228 remains the owner of journal/state promotion.
Next consumer: coordinator A.
