# A02 — frontier tree verification: PLAN

[Local workflow details omitted.]
Inputs read (read-only): `../reference-v8` (proposed v8 kernels), `cycle/upstream/{DeepInfer,gufo,atlas}`.

## 1. Current full path and cost (what v8 actually does today)

Speculative verification in reference-v8 is **linear chains only**, one chain per sequence slot:

- `kernels/runtime/src/spec.cpp:202` `spec_verify_plan` builds `V = min(K+1, kSpecMaxRows, ctx_rem, out_rem)` rows: `V-1` draft
  tokens plus one bonus row. Row `k` is absolute position `start_pos + k`.
- `kernels/runtime/src/forward.cpp:2766` hard-requires `plan.rows[k].abs_pos == run.p0 + k - i` — a run's rows must be
  **contiguous and increasing**. A tree violates this by construction (siblings share a position).
- `kernels/runtime/src/runtime_internal.hpp:728` `DraftGroup::Slot::key(column)` maps columns `[0,n)` to the window ring
  `(pos-n+column)%kWindow` and columns `[n,n+count)` to `kWindow+column-n`, i.e. **one contiguous private arena range**.
  The chain assumption is baked into the key mapping, not the mask.
- Rollback is a **contiguous suffix** operation: `forward.cpp:3245` `window_restore_span(ring, snap, p0, valid_rows,
  count-valid_rows, row0)`, `runtime_internal.hpp:1697` `journal_restore_count(rejected)=min(rejected,kWindow)`,
  `forward.cpp:3248-3262` comp_state snapshot restore + `compression_step` replay over `valid_rows`,
  `SpecPages::rollback` (`runtime_internal.hpp:1710`) releasing pages past `keep`.
- Row-indexed saves: `forward.cpp:1167` ring journal at `(layer, base+r0)`; `forward.cpp:1209` `spec_comp_save` at
  `(compressor, base+r0)`; `forward.cpp:1316` `dfly_topk_save` at `(stage, first)`.
- DSpine predecessor saves: `forward.cpp:3285` `dspine2_save_predecessor(e, *s, run.row0, valid_rows)` /
  `dspine2.cpp:1250` batched, both keyed by `(first row, valid_rows)`.
- Exactness machinery: greedy `greedy_commit_count` (`runtime_internal.hpp:1668`), one-hot
  `verify_one_hot` (`runtime_internal.hpp:1636`), full-q accept/residual (`forward.cpp:3150-3210`), sharded q slabs
  (`spec.cpp:47-68`, `kSpecQSlabRows=64` x `kSpecQMaxHeadRows=43104`), sparse q (`kDspine2Pass1TopK=1024`).

**Dead hook found:** `tree_mask_lo/hi` ("speculative parent/child mask", `kernels/include/halomesh_engine.h:70-71`)
exists in the ABI, is plumbed to `StepPlan::tree_lo/tree_hi` (`runtime_internal.hpp:852`), serialised
(`engine.cpp:1513,1610`), assigned (`engine.cpp:1737`) and zeroed by the gateway (`control-plane/src/ffi.rs:254`) —
and is **never read by any kernel or forward path**. Grep over the whole v8 tree returns only declarations,
copies and the zeroing. A batch-wide 64-bit pair cannot encode a per-row ancestor set for `kSpecMaxRows=513` rows anyway.

Cost today (structure, not a measured breakdown): every verified token costs one row of attention arena
(`kAttnBatchWidth = kSpecSlots*(kWindow-1) + kSpecBatchRows*(1+kIndexTopK)`, `runtime_internal.hpp:150`), plus for
sampled chains a q distribution per draft row — either `K x kVocab` doubles on the host or a sharded slab gather.

## 2. Work to remove

Replace "one contiguous chain per slot" with a **compact branch layout** that keeps every v8 invariant that
matters (window ring, compressed state, DSpine saves, page table, exact correction) and removes the chain
assumption from exactly three places: the `abs_pos` contiguity check, the single-range key mapping, and the
suffix-shaped rollback.

Proposed layout (spine-major):
- rows `[0, D)` = the spine (highest-probability path), each side branch = one contiguous block;
- every row's ancestor key columns are **two contiguous ranges**: spine prefix `[0, s_v)` and its own block prefix
  `[b_v, v)`. No per-row private slice for draft keys; the top-k private slice stays as-is;
- RoPE/absolute position of a node = `p0 + depth`, **shared by siblings** — only the arena row id differs;
- the persistent ring/page table is **not written during the pass**; a commit pass scatters the accepted path's
  rows (D rows) and replays the compressor and top-k saves over that path, exactly as v8 already replays over
  `valid_rows`.

## 3. Assumptions

1. A tree node's KV must be computed with RoPE at `p0+depth` and must see only its ancestors plus the window.
2. The compressor (`comp_state`, 3 compressors x kv/gate, `runtime_internal.hpp:1359`) is a prefix function of the
   token stream, so replaying the accepted path from the pre-step snapshot is exact.
3. The drafter's predecessor save (`dfly_topk_save`, `save_predecessor`) is per row and replayable in path order.
4. Sibling rows never both need to survive: at most one node per depth is committed.
5. The task's "row budget" means rows per slot are bounded by `kSpecMaxRows` (513) solo / `kSpecBatchRows` (576)
   shared, and arena width by `kAttnBatchWidth`.

## 4. Conditional end-to-end opportunity, and the counterargument

Opportunity (conditional, unmeasured): a tree of k candidates per node with the **q-free sample-and-match** rule
accepts with probability `sum_i p(c_i)` instead of `p(c_1)`, and needs **no q distribution at all** — no
`K x kVocab` host array, no sharded slab gather, no sparse q. That converts q memory into rows.

Counterargument (real, and it is the whole trade): for a **chain** the q-based rule accepts with probability
`1-TV(p,q)`, which for a good drafter is far above `p(d)`; a one-hot chain is a *bad* chain. Breadth must pay for
the missing q. Under a fixed row budget R, a chain of depth R-1 with q may beat a tree of width k and depth
R/k. Which wins depends on (a) how much probability mass the top-k children actually carry, and (b) the real cost
of the q gather — neither of which I can measure here. Treat the direction as a hypothesis, not a win.

## 5. Minimal disproof

A single-file CPU prototype that (i) models the v8 persistent structures at small scale, (ii) computes each row's
logits from **ancestor state only**, (iii) walks greedy and sampled verification, (iv) commits via row-indexed
saves, and (v) compares the committed state and the emitted token stream against a serial one-token-at-a-time
target. Disproof = any token or state divergence, or any distributional divergence of the emitted marginals.

## 6. Exactness

- Greedy: emit the argmax at each node; follow the child with that token; stop when no child matches. The emitted
  token at depth d is always the argmax given the ancestors — exact by construction.
- Sampled: draw `y ~ p(.|ancestors)` at each node, follow the child equal to `y`, else emit `y` and stop. The
  emitted token at every depth is a draw from the target given the accepted ancestors, so the stream law is
  exactly the target law. **This needs no q**, and the "correction on rejection" is simply the emitted `y`.
- I will also test the tempting **unsafe** variant (per-child sequential q acceptance) and expect it to fail;
  if it does not fail, my exactness claim is wrong and must be withdrawn.

## 7. Independent validation

The serial target is the oracle; the prototype never shares code with it on the verify path. Read-only reviewers
should re-derive the sample-and-match exactness argument and re-run the prototype with a different seed/vocab.
All claims are L1/L2 (math + host simulation). No hardware number is claimed.

## 8. Future isolated hardware protocol (not run here)

On a dev machine with the v8 kernels: (1) add a per-row ancestor table to `StepPlan` and relax the `abs_pos`
check to `p0 + depth`; (2) add a tree verify walk next to `greedy_commit_count`/`verify_one_hot`; (3) defer the
ring write to commit; (4) A/B chain-vs-tree at equal row budget with identical prompts, greedy and temp>0,
measuring TTFT / decode tok/s / slowest stream / p99 and native memory; (5) ISA audit and the full pre-deploy
review gate before any cluster push. Nothing here may touch a node.

## 9. Retention and fallback experiment

Keep the chain path intact and add the tree as an explicit, off-by-default mode (the dead `tree_mask_lo/hi`
field is the natural enable). Fallback experiment: if the tree loses at equal rows, measure the *q-free chain*
(one-hot, no q gather) against the *q chain* — that isolates the q-gather cost from the layout cost and is the
cheapest way to learn whether breadth or q is the better currency.
