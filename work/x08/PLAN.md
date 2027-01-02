# X08 — one extra frozen alternative row in the production verify row planner

Lane: correctness/decode. Assignment: advance the d92 toy single-fork plan to a concrete,
executable production source change in the *actual* verify row planner, ancestry and attention
selection, for a short greedy two-leaf verify. Worktree source untouched; all writes under
[Local workflow details omitted.]

Inputs read (read-only): `../reference-v8/kernels`, `cycle/d92`, `cycle/y02`, `cycle/y05`,
`cycle/{review policy,frontier.md,brief.md}`. Nothing else.

## 1. Current full path and cost (traced in reference-v8, not assumed)

Host plan (rank 0):
`step_plan_build` (engine.cpp:1731) -> verify branch engine.cpp:1866-1899 builds `count`
`RowPlan` rows, row k at `abs_pos = start_pos + k`, token `(k==0 ? tok0 : pending_drafts[k-1])`,
`flags = 1u|2u`, and copies `count-1` drafts into the per-row journal `plan.spec_drafts`.
Row count comes from `spec_verify_plan` (spec.cpp:202), which is pure min() over
K+1, kSpecMaxRows(513), context remainder and output remainder.

Wire: `plan_build_words` (engine.cpp:1504) pushes 7 words/row plus, when `spec_verify`,
one journal word per row (`total == kPlanHeaderWords + nslots*kPlanSlotWords + nrows*(7+spec_verify)`,
engine.cpp:1621). `tree_lo/tree_hi` are already pushed (1513-1514) and parsed (1610-1611) and are
**never read again anywhere in v8** — a dead 64-bit production ancestry hook.

Validation: `valid_spec_batch` (engine.cpp:1564) requires `row.abs_pos == slot.pos + j` and
`row.token_id == plan.spec_drafts[base+j-1]`; `forward_execute` (forward.cpp:2822) repeats
`plan.rows[k].abs_pos != run.p0 + k - i -> HM_ENGINE_E_PROTOCOL`.

Device: `do_attention_layer` (forward.cpp:991). Ring update
`ops::window_ring_update(ring, packed_qkv+r0, p0, cnt)` writes row r at position `p0+r`.
Key selection `ops::shared_kv_index(pos, col, w_start, win_span, cr, picks, unpacked)`
(runtime_internal.hpp:2316) is a **pure function of the row's absolute position**:
window columns `lo..pos` map to bank index `lo-w_start+col`; remaining columns map to
`unpacked[win_span+group]` for `group < (pos+1)/cr`. `hm_sparse_mla` accepts an optional
per-row mask `tree[M]` (halomesh_kernels.h:310, applied in `hm::attention_index`,
hip/pages.hpp:56-62) limited to `m <= 16` and `n - tree_start <= 16`
(attention.hip:385-387). Every production call site sets `pa.tree = nullptr`
(forward.cpp:1357, 1404, 1446; the multi path never sets it).

Commit: `forward_execute` (forward.cpp:3220+) uses
`spec_valid_rows(count, emitted)` and rolls back a **contiguous row prefix**:
`window_restore_span(..., p0, valid_rows, count-valid_rows, run.row0)`, compressor state
replay of `valid_rows` rows, `SpecPages::rollback`, `eng_hist_rollback`,
`save_predecessor(run.row0, valid_rows)`, `s->processed += valid_rows`.

## 2. Work to remove

One verify forward that ends in a mismatch at the last draft position costs a second full
target pass to make progress. The proposed change removes that second pass for the single
highest-risk draft position by adding **one** extra row that carries a frozen alternative
token at the same absolute position as the primary leaf, so both continuations of the fork
row are scored in one pass.

## 3. The change (opt-in, default untouched)

Fork row `f = V-2`; primary leaf = row `V-1`; alt row = row `V` at
`abs_pos = start_pos + V - 1`, token `alt != pending_drafts[V-2]`. Alt row token travels in
the **existing** per-row journal word `plan.spec_drafts[base+V-1]`. Gate = the existing dead
`tree_mask_lo` word plus `batch.flags & 4u`. No ABI change, no new wire word, no new
kernel signature: new *functions* only, called from new gated branches.

Ancestry of the alt row: committed prefix < p0 (untouched), plan rows `0..V-2`
(positions p0..p0+V-2, all strictly below it), and its own KV in a **tail bank slot** at
index `total_width`. Its sibling (row V-1, same position) is excluded by redirecting the
newest window column to the tail slot; the tail slot is hidden from every other row with the
production tree mask (`tree_start = total_width`, `tree[r]=0` except the alt row).

## 4. Assumptions and the counterargument

Assumptions: greedy only; `V+1 <= 16` rows (tree-mask `m` limit); alt position **even**
(so its cr=2 compressor pair is incomplete); no prefix capture inside the run; alt token
frozen by the proposer before planning.

Counterargument: the gain is one token per alt hit, and the alt row must be charged in every
row-scaled stage. If P(alt hit) is small the extra row is pure cost. The honest comparison is
not "one forward vs two forwards of V rows" but "one forward of V+1 rows vs one forward of V
rows plus one 1-row decode forward" — same total rows, one fewer full weight pass. That is
the falsifiable claim; it is a *row-count* claim, not a speed claim, and it is only worth
anything if decode is weight-bound at the measured shapes.

## 5. Minimal disproof

Show, using the actual `ops::shared_kv_index` and the actual `hm::attention_index`, that
(a) with the fork selector the alt row's key set excludes the sibling, and (b) without it the
alt row's key set *contains* the sibling, and the two produce different scores for a
synthetic key model. If (b) does not change the result, sibling exclusion is not load-bearing
and the whole change is pointless.

## 6. Exactness and what blocks it

Exactness requires: bit-identical weights/precision (untouched), identical positions for
every production row, identical greedy argmax per row, identical rollback of every rejected
row, and identical scheduler behaviour when the fork is off.

Blocking interfaces, in critical-path order:
1. `valid_spec_batch` / `forward_execute` position invariants (host, plan domain).
2. `ops::shared_kv_index` — position-only selection (host+device inline).
3. Compressor group accounting `available = (pos+1)/cr` in the same function: for
   `cr == 1` (layer 20) the alt row's own position is already a completed group, so its key
   list necessarily contains the sibling's compressed KV.
4. Position-addressed window ring: one slot per (slot, layer, position).
5. Prefix rollback: commit assumes a contiguous kept prefix.

## 7. Independent validation

Host differential replay compiled against the **patched production sources** (not copies):
`runtime_internal.hpp` (patched), `hip/pages.hpp` (unpatched, real mask), the new production
TU `spec_leaf_fork.cpp`. Negative controls: a deliberately wrong sibling left visible, and a
[Local workflow details omitted.]
coordinator's job; this lane produces no approval.

## 8. Future isolated hardware protocol (not run here)

Dev-machine build of the patched runtime, one node, greedy, K=3 short prompt: A/B the same
step with and without `flags&4u`; require identical emitted tokens, identical
`s->processed`, identical rollback row sets, and a row-count/launch-count delta equal to the
predicted +1 row. Only then measure tok/s.

## 9. Retention and fallback

Fallback is exact and free: clearing `flags & 4u` restores the unmodified plan byte for byte
(no new words, no changed functions). Retention criterion: the differential must show the alt
path emits one more token than the mismatch path at identical row cost, and the device-side
gaps in section 6 must be closed and built on the dev machine.
