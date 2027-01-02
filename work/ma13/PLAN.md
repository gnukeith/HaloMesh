# PLAN ma13 — binding a frozen proposal trie + target-only draw verifier into V's real step interfaces

Assignment A13, priority critical. Work dir `work/ma13` (this worktree only). Inputs: V =
`review/reference-v8/kernels`, Q = `review/cycle/compare-v1/{d163,ma8,a130,d129,ma7}`.
[Local workflow details omitted.]
no edit to any input or to the worktree source. Read source; never execute upstream code.

## 1. Decision this study serves

d163 built a host prototype of a **target-only draw verifier over a frozen deterministic proposal
trie** and proved it is tape-identical to serial native sampling. It never touched V's step
interfaces: it assumed a trie, a draw and a commit count. The **missing link** is whether that
verifier can be bound to what V actually consumes — plan rows and their positions, the tree mask,
token history, the KV ring/pages/journal, the pending correction, and the rollback — **without
changing V's speculative step RNG and without any posthoc proposal token**, and at what counted
cost. Second question: at equal rows, where the bound tree loses to V's strongest native q chain,
what minimum step time would be needed for a retained gain.

No speed claim is made or can be made here. Every output is an integer count or a ratio of counts.

## 2. Current full path and cost (read from V, cited)

One speculative step, per slot, in row order:

1. `engine.cpp:1688-1725` `batch_draft_counts` -> `spec.cpp:200-217` `spec_verify_plan`
   (`V = min(K+1, 513, ctx_rem, out_rem)`, `drafts = V-1`) -> `spec.cpp:1094-1116`
   `allocate_drafts` over the `kSpecBatchRows = 576` budget.
2. `engine.cpp:1728+` `step_plan_build` fills `StepPlan` (`runtime_internal.hpp:840-870`):
   `plan.tree_lo = batch.tree_mask_lo; plan.tree_hi = batch.tree_mask_hi`
   (`engine.cpp:1737-1738`), serialized at `engine.cpp:1513-1514`, parsed at `engine.cpp:1610-1611`.
3. Row shape. `RowPlan` (`runtime_internal.hpp:829-837`) carries `abs_pos`, `token_id`, `flags`
   (bit0 engram valid, bit1 emit logits, bit2 spec verify).
4. Attention. `AttentionBatch::append` (`runtime_internal.hpp:1820-1845`) builds one entry per run;
   `runtime_ops.hip:1236` reads step KV as `packed + (a.row + pos - a.pos)` and
   `runtime_ops.hip:1244` writes the ring at `pos % kWindow` with `pos = a.start + local`;
   `k_multi_window` (`runtime_ops.hip:1244-1250`) derives `pos = a.pos + r - a.row`.
5. Journal + rollback. `k_decode_update` (`runtime_ops.hip:1448-1460`) saves the displaced ring
   slot at `journal + (layer*kSpecBatchRows + r)*kWindowBytes` then writes row `r` to
   `(p0 + r) % kWindow`; `k_window_restore_span` (`runtime_ops.hip:999-1009`) restores
   `(p0 + row_start + j) % kWindow` from journal row `packed_start + row_start + j`;
   `window_restore_span` (`runtime_ops.hip:5277-5282`) clamps with
   `journal_restore_count(rejected) = min(rejected, kWindow)` (`runtime_internal.hpp:1697`).
6. Verification. `greedy_commit_count` / `verify_one_hot` / the dense q walk
   (`runtime_internal.hpp:1664-1676`, `forward.cpp:3123-3240`).
7. Commit. `valid_rows = spec_valid_rows(count, emitted)` (`forward.cpp:3240`), then
   `window_restore_span`, compressor replay, `SpecPages::rollback` (`runtime_internal.hpp:1712-1727`),
   `eng_hist_rollback` (`runtime_internal.hpp:1688`), `save_predecessor(e, s, row0, valid_rows)`
   (`forward.cpp:2224-2261`), `s->processed += valid_rows`, `sink.emit` per token
   (`forward.cpp:2732-2754`).

Cost charged by this study, per step: all target rows `R`; the proposal (trie nodes / draft
tokens); draws; scratch bytes; rejected and discarded rows; rollback work; and the next step's
re-proposal.

## 3. The missing link — six structural gaps, each read from source

* **G1 positions.** Row index and position offset are the same integer in five places:
  `valid_spec_batch` (`engine.cpp:1585`, `row.abs_pos != slot.pos + j`),
  `forward_execute` (`forward.cpp:2768-2769`, `rows[i].token_id != spec_drafts[i-1]`),
  `k_decode_update` (`pos = d->p0 + r`), `k_multi_kv` (`a.row + pos - a.pos`),
  `k_multi_window` (`a.pos + r - a.row`). A trie needs `abs_pos = p0 + depth`, so siblings share a
  position; every one of these five must become depth-addressed.
* **G2 mask.** `tree_mask_lo/hi` exists in the public ABI
  (`include/halomesh_engine.h:70-71`, "speculative parent/child mask", `flags` bit2 "tree mask
  valid") and is copied into `StepPlan`, but **nothing in the runtime ever reads it** — the only
  uses in the whole tree are the four assignments above. It is also 64 bits wide, which cannot
  express an ancestor relation over `kSpecMaxRows = 513` rows. The mask has to be built, not
  reused.
* **G3 KV write order.** Siblings at one depth write the same ring slot. The journal is
  **row-indexed and saves the value displaced by that row**, so with two writers per position the
  second journal entry holds the first sibling, not the pre-step content. V's restore of a
  contiguous rejected suffix cannot repair a *committed* position that a later sibling overwrote.
* **G4 rollback is a scalar.** `valid_rows` is one integer; `window_restore_span`, the compressor
  replay, `SpecPages::rollback` and `eng_hist_rollback` all retain rows `[row0, row0+valid_rows)`.
  A trie's retained set is one node per depth — scattered in row space, contiguous in position
  space.
* **G5 pending correction is prefix-shaped.** `CorrectionRows::keep` (`runtime_internal.hpp:768`)
  is `depth < 2 || slot < live_byte`, and `DflyBatch::correction_rows` relies on "the live
  sequences at every correction depth form a prefix" (`runtime_internal.hpp:790-798`). A trie's
  live rows at a depth are not a prefix. The correction token itself is also the deepest visited
  node's draw, not row `V-1`'s.
* **G6 pages span rows, not positions.** `SpecPages(pages, pos, rows)` (`runtime_internal.hpp:1712`)
  sets `last = (pos + rows - 1)/kWindow`. A trie with `R` rows and max depth `D < R-1` touches only
  `D+1` positions, so V's page span over-counts and `rollback(keep)` must be driven by the
  committed position span.

## 4. Work to remove / add

Nothing is removed from any input. The prototype adds only the binding: trie -> depth-addressed
plan rows + an explicit ancestor mask -> one target-only draw per visited node -> committed path ->
history, KV re-scatter, pending correction, and rollback driven by the committed path. V's
`sample_row` / `filtered_rng` / dense-q keys are transcribed and used **unchanged**.

## 5. Assumptions (each falsifiable, each tested)

A1 `abs_pos = p0 + depth` is the only position assignment consistent with RoPE and with the
   serial reference. Tested by comparing committed positions against the serial run.
A2 The ancestor mask is derivable from the frozen trie alone, before any target draw. Tested by
   hashing the trie before the first draw and re-checking after the step.
A3 One target-only draw per visited node, key `emit_index = emitted + depth`, reproduces serial
   native sampling exactly. Tested as a tape equality on every traversed row.
A4 The committed path is one node per depth, so the retained KV is position-contiguous even though
   the retained rows are scattered. Tested by comparing ring/pages/engram state with the serial run.
A5 A position-indexed journal (one save per touched position, before the first write) plus a
   re-scatter of the committed rows is sufficient and minimal. Tested against V's row-indexed
   contiguous restore, which must fail.
A6 Proposal order must not change any output. Tested by permuting the frozen proposal list.

## 6. Conditional end-to-end opportunity and counterargument

Opportunity (L1): the bound tree commits `c` tokens per step at `R` rows where V's strongest q
chain commits `b`; with a whole-step time ratio `r = 1 + h` the rate ratio is `c/(b*r)`, so a gain
survives only while `h < c/b - 1`. Where `c <= b` the bound is empty: `r >= 1` always, so **no
step time can retain a gain** and the loss is unconditional. That is the answer to "where losing,
minimum step time for retained gain" — there is none, and the study must say so per cell.

Counterargument, stated first: the tree spends rows on breadth that the q chain spends on depth,
and the q chain's Q can be arbitrarily wide for free (`d163` measured `plateau8` 24.69 vs 1.98).
The binding is expected to lose in aligned regimes and win only where Q is miscalibrated. The
useful output is the exact per-cell `c`, `b`, `h_max`, and the list of binding gaps that must be
closed before any of it is real.

## 7. Minimal disproof

One executable that, on a small real shape, drives the bound tree and the serial native reference
over the same anchors and compares (a) every committed token, (b) every committed position,
(c) `emitted`/`processed`/history, (d) ring contents at every committed position, (e) pages, and
(f) engram history. Any single inequality kills the binding. Second disproof: the same executable
run with V's row-indexed contiguous restore must produce a ring mismatch at a *committed* position;
if it does not, the prototype is not exercising G3 and the study is void.

## 8. Exactness

No floating point enters any counted quantity. Token identity is carried by integers; the target
law is a deterministic integer-seeded function of the attended token set, so a mask error is a
token inequality, not a tolerance. `sample_logits` and `build_distribution` are transcribed
bit-for-bit from `math.cpp` and cross-checked against an independent inverse-CDF sampler for law
equality.

## 9. Independent validation

Every check has a deliberately broken twin that must fail it: chain mask instead of ancestor mask;
V's contiguous-suffix restore; row-index key instead of depth key; a posthoc proposal token; a
wrong prior id; a permuted proposal order. No self-approval: this study claims L1/L2/L3 only.

## 10. Future isolated hardware protocol (not run here)

After independent paired review: on a pinned revision with real weights, log per step the trie
node count, the committed path row indices and depths, `tree_mask` bytes, journal bytes, restore
counts, re-scatter rows, and the q-arm's q bytes and draws. Gate on exact greedy stream equality,
sampled law, cold/warm/queued TTFT, solo and slowest-stream decode, ITL p99 and verified tool
completion. Only then is any ratio a speed.

## 11. Retention and fallback

Fallback is V unchanged. If the binding cannot be made exact on the small shape, the result is the
list of gaps that block it, and nothing is wired into V. Negative results are retained.

## 12. Revisions after implementation (recorded, not folded into the sections above)

1. **The anchor convention had to be pinned down.** The row at position `processed` consumes
   the *re-fed* last token, so the token journal is one entry longer than `processed`. The
   first implementation used `input_tokens[processed-1]` as the anchor, which broke tape
   parity at the third token of the first step. It is now `input_tokens[processed]` and is
   asserted on every step. This is a property of V's row/position interface, not of the trie.
2. **Two extra drafter regimes were added.** `skew` (order-preserving flatten, `x0.25`) and
   `sharp` (order-preserving sharpen, `x4`) isolate the Q-miscalibration axis that the plan's
   hypothesis depends on. Without them the only regimes are "drafter is good" and "drafter is
   unrelated", which cannot separate ranking from confidence.
3. **The synthetic context was enlarged.** `CTX_MAX` moved from 64 to 4096 so that 200-step
   arms fit; `WINDOW` and `PAGE_TOKENS` stay at 8 so the ring wrap and page boundary are
   still exercised.
4. **The page-span check was turned into a sweep.** At the single start position first tried,
   V's row-based `last` page and the position-span `last` page coincided, so the check proved
   nothing. It now sweeps every start position and counts both the over-count and the
   read-past-the-page-table cases.
5. **The mismatch counter was corrected.** `state_bad` originally counted token mismatches and
   state mismatches separately, so it could exceed the step count. It now counts steps.