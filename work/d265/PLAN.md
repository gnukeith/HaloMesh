# D265 plan — one-fork realization against the target verifier ABI

## Assignment and inputs

Task: execute `Q/dispatch/d265.md` under `wave-c.md`, `wave-b.md`, `brief.md`, and the
mandatory skills. `Q` = `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1`; `V` =
`/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels`. Work only in `work/d265`
(core lock 9); no hardware, target, network, installs, commits, tracked/global edits,
delegation or approvals. No duplicate D255 journal work.

At outset all referenced inputs were accessible and all six supplied manifests verified:
`d231`, `d228`, `d229`, `d179`, `a154`, `d197`. Missing input: none.

Read so far: parent `review policy`, `frontier.md`, `brief.md`, `events.md`;
`wave-b.md`, `wave-c.md`; the six input studies' reports and relevant sources; V
`include/halomesh_engine.h`, `include/halomesh_kernels.h`, `runtime/src/forward.cpp`,
`runtime/src/runtime_internal.hpp`, `runtime/src/engine.cpp`, `runtime/src/spec.cpp`,
`hip/attention.hip`, `hip/pages.hpp`.

## Decision under test

D231 credits two one-fork schedules by logical cost:

- **R11** (`E=4.165746`, feat `(11,1,10,1,8,0)`): depths `0..7` are U2 chain nodes, depth
  `8` is one fork node, depth `9` has two leaf children. 11 target rows.
- **R16** (`E=4.737226`, feat `(16,1,10,9,13,0)`): depth `0` is a fork node with token
  children `0` and `1`; branch 0 is depths `1..5` U2 plus leaf at depth `6` (6 rows);
  branch 1 is depths `1..8` U2 plus leaf at depth `9` (9 rows). 16 target rows.

Question: what exact row-plan, absolute-position, parent, rank/ownership and ancestor-mask
ABI is required to execute R11 and R16 at S=1 and S in {2,3,8} active slots, and does the
smallest legal projection preserve serial verifier outputs for a first mismatch at every
depth?

Source-grounded constraints from V:

- `hm_attention` tree gate: `p.tree` aligned, `tree_start<=n`, `n-tree_start<=16`,
  `p.m<=16` (`hip/attention.hip:385-389`); one `uint16_t` mask per query row selects bits
  of tree rows `[tree_start,n)` (`hip/pages.hpp:56-65`).
- `StepPlan` currently has only global `tree_lo/tree_hi` (64 bits) and `RowPlan` has no
  parent/depth/mask; plan wire has 7 row words, no tree metadata
  (`runtime_internal.hpp:824-864`, `engine.cpp:1502-1665`).
- `valid_spec_batch` and `forward_execute` require each slot's rows linear in `abs_pos`
  (`row.abs_pos == slot.pos+j`) and `spec_drafts` row-linear; duplicate sibling positions
  fail (`engine.cpp:1568-1596`, `forward.cpp:2755-2830`).
- V passes `pa.tree=nullptr` on every target path (`forward.cpp:1357,1404,1446`); packed
  pages cannot isolate siblings (`d229.patch`, `d229` NC11).
- Multi-run attention uses one shared bank and one `hm_attention` call with `pa.m=rows`
  (`forward.cpp:1459-1482`); cyclic verify exchange supports `g<=18`, `RowDecision[6]`
  per rank and 96-byte inline exchange (`runtime_internal.hpp:2575-2640`); full-logit
  gather per chunk is bounded by `kMaxBatchLogitsRows = floor(kGatherBytes/(kVocab*4)) =
  20`; sharded unfiltered Q accepts only `run.count<=kMaxDraftBlock+1=9` and
  `pending_q_sharded_rows[8]` (`spec.cpp:47-65`, `forward.cpp:2383`).
- U2 Q over two tokens can use V's sparse-Q verifier (`pending_q_sparse`, `SparseQRow`)
  only if a producer populates one row per draft; V has no such generic producer.

## Exact ABI hypothesis

Per tree row (within a slot, BFS/order index `r` in `0..R-1`):

- `row_id` / `r`: row index in slot; `slot_index`; `token_id`.
- `abs_pos = slot.pos + depth` (duplicates are legal only for sibling branch rows).
- `parent`: row index of immediate ancestor, `-1` for root.
- `depth` (tree rank/level) and `owner_rank` in `{0,1,2}` (3-rank verifier owner;
  V's row-order round-robin implies `owner_rank = global_row_index % 3`; branch ordinal
  `sibling_rank` is 0/1 and is retained for deterministic row ordering).
- `mask` (`uint16_t`): bit `j` set iff tree row `j` is self or an ancestor; all inactive
  siblings and all non-ancestor tree rows must be clear. Required width is `R` bits per
  row (R11: 11 rows = 121 meaningful bits; R16: 16 rows = 256 bits), so the existing
  64-bit `StepPlan.tree_lo/hi` is insufficient.

ABI checks to execute and negative-control:

1. **Cycles**: parent chain reaches root in `<= depth` steps; self/descendant parent
   rejected.
2. **Inactive sibling visibility**: every mask bit for a row not on self-to-root path
   (including opposite-branch rows) is rejected; chain/all-bits mask rejected.
3. **Ancestor omission**: every ancestor including root and self must be in mask.
4. **Impossible collective shape**: total-row cyclic collective (`g=S*R`) rejected for
   `g>18`; sharded-Q shape rejected when `R-1>kMaxDraftBlock=8`; single shared-bank
   attention cannot carry per-slot `tree_start`/masks with `S*R>16`.
5. **Illegal m/depth**: `m=S*R>16` and `n-tree_start>16` rejected; R16 m=16 boundary legal;
   parent depth must match `abs_pos-slot.pos`; depth/row count >16 rejected.

Predicted legality:

- S=1 R11: m=11<=16, tree rows=11<=16, cyclic g=11<=18, local decisions/rank max 4<=6,
  logits gather g=11<=20; kernel-legal but native host plan/serialization/attention-bank
  ABI absent.
- S=1 R16: m=16 boundary legal, tree rows=16, cyclic g=16<=18, max 6 decisions/rank,
  logits gather 16<=20; kernel-legal, same missing ABI.
- S=2,3,8: shared attention `m=S*R` = 22/32/33/48/88/128 >16; explicit rejection. Single
  total-row cyclic collective also exceeds 18 (and logits gather 20) for S>=2.

## Executable projection and falsifiers

Artifact `d265.cpp` (self-contained host C++20, no upstream execution) will:

1. Build the exact R11 and R16 row plans from the D231 shapes; verify row, fork, u2,
   height/sub-height counts match D231 feat tuples exactly; assign positions, parents,
   depths, branch ranks and masks; validate masks/acyclic graph.
2. Build batches for S=1,2,3,8 with per-row `owner_rank` and V-derived shape limits; emit
   explicit legal/reject statuses and first failing ABI/limit.
3. Provide a minimal legal host projection for S=1 (R11 and R16) and a native source
   delta `tree_plan_abi.patch` for the first absent ABI: per-row tree metadata and
   serialization/validation in V (`StepPlan`/plan wire/`valid_spec_batch`), retaining
   existing linear rows as the unchanged control.
4. Execute a deterministic synthetic target verifier model using the projected tree:
   compare serial-order verification against batched tree verification for a first
   mismatch at every depth `1..max_depth` and on both R16 fork branches; require exact
   committed-token sequence and stop depth equality. Also compare single-row U2
   (two-choice Q sampled one row/depth) against a materialized two-choice tree negative
   control; record target row counts and reject the expanded tree for illegal m/depth.
5. Run negative controls for all five defect classes, mask-truncation 64-bit ABI,
   row-index positions (`p0+row`), wrong `tree_start`, owner-rank bounds, and linear-row
   ABI rejection.

**Falsifiers:**

- If any R11/R16 row, branch, u2, or sub-height count disagrees with D231's exact shape
  or feat tuple, or if any generated plan fails the ABI validator on its legal S=1 case,
  the row-plan reconstruction is wrong.
- If serial-order and batched tree verification differ in committed token sequence or
  stop depth for any first-mismatch depth or R16 branch, or if the two-choice expanded
  tree is incorrectly credited as same-row-count/m<=16, the equivalence or row-count
  claim is falsified.
- If any negative control (cycle, sibling visibility, ancestor omission, impossible
  collective shape, illegal m/depth) is accepted, the validator is falsified.
- If `tree_plan_abi.patch` fails a clean dry-run against V, the native delta is not a
  usable first-ABI change.

Evidence level: L1 math + L2 deterministic host simulation + L3 host prototype. No
device arithmetic parity, model/logit measurement, timing, or speed claim.
