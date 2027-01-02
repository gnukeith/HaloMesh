# X02 PLAN — cross-round head pipeline (target/drafter vocabulary sweeps)

Assignment: Breakthrough X02, fundamental decode, CPU 1, own `work/x02`.
Allowed inputs: `cycle/a03`, `cycle/public/drafters`, `reference-v8/kernels`.
Writable: `work/x02` only. Worktree source unchanged. No commits, no network, no HIP, no Cargo.

## 1. Current full path and cost (read from source, not assumed)

One speculative round on the v8 runtime, per rank:

1. Drafter (`spec.cpp`): backbone, then **one full LM-head sweep** to rank candidates.
   * DSpark / native MTP: `spec.cpp:540` `linear_bf16_to_f32(e, input, e.w.head, batch.rows, e.index_logits, B)`.
   * DSpine2: `dspine2.cpp:1751` full sweep, then `dspine2_topk_local` (pass-1 top-1024).
   * DFly2: `spec.cpp:864` full sweep over noise rows, then `dfly_shortlist`, then per-depth
     **sparse** readouts `ops::dense_rows(head, ..., ids, k)`.
   The drafter reads the **target's own head matrix** `e.w.head`. Not a separate drafter head.
2. Target (`forward.cpp`): backbone over all verify rows, then `HeadProjection`
   (`forward.cpp:2264-2345`) sweeps `e.w.head` in `head_chunk` tiles (`runtime_internal.hpp:899`).
3. Verify (`forward.cpp:3049+`): per slot, walk `head.offset[slot] + r`, stop at first rejection.

Head bytes per pass per rank: `head_rows * kHidden * 2` = 43104 * 5120 * 2 = **441.4 MB**
(`kSpecQMaxHeadRows` 43104, `kHidden` 5120, head dtype BF16 — no scale argument is passed to
`linear_bf16_to_f32` for `e.w.head`, so it is not FP8). Cluster total 1.324 GB per pass.

Weight passes per launch, derived from the dispatch (`dense.hip:685-742`, `packed.hpp:256-268`):

* `m <= 16` -> `launch_rows` (`dense_rows`, FMA row dots). **1 pass.**
* `17 <= m < 128` -> `persistent_cols` returns 0 (`m < 128`), so `prefill<Rows,Cols>`
  with `Rows` 64 or 128 -> grid `(n/Cols, 1)`. **1 pass.**
* `m >= 128` -> `persistent_prefill`, M-tiles of 128. **ceil(m/128) passes.**

So `passes(m) = max(1, ceil(m/128))`. This is the whole cost model; it is exact for the head.

## 2. Work to remove

Two independent full head passes per round, one per role. The question the assignment poses is
whether they can become one. Two candidate mechanisms:

* **A. Joint sweep** — put target rows and drafter rows in one launch.
* **B. Cross-round candidate inheritance** — the drafter's pass exists only to *rank* candidates;
  the target's previous sweep already produced a ranking (including on rejected lanes), so the
  drafter's next readout can be a gather over an inherited candidate id set.

Plus a formation defect found while reading the chunker: `head_chunk` balances tiles to
`ceil(total/chunks)` with `cap = 256`, so 257 rows become 2 tiles of 129 -> **4 passes** where
`ceil(257/128) = 3` would do. Slot-major ordering also misaligns tile boundaries with the
acceptance frontier, which is what makes per-row laziness (A03) cost extra sweeps.

## 3. Assumptions

* v8 dispatch as read; `HM_TARGET_WGPS` only selects `Cols` 64 vs 128, never the M-tile, so the
  pass count above does not depend on it.
* No measured phase fractions exist for this host (`PERF_LEDGER.md`: "zero target runs"), so every
  number below is a **byte** share derived from source constants, never a time share.
* Drafter proposal path may change; target verification path may not.

## 4. Conditional end-to-end opportunity

Eliminating the drafter's full pass removes 1 pass/round (2 when `run_drafts_budgeted` splits
greedy from sampled groups, `spec.cpp:1433-1447`). Against a round's weight traffic that is a
small share, because the MoE read grows with row count. Derived bounds in REPORT.md.

## 5. Counterargument

The drafter's argmax may fall outside the inherited candidate set, lowering acceptance. A lost
accepted token costs a whole extra round, which is worth far more than one head pass. This is the
quantity that decides the idea, and it is **unmeasurable without weights**. The prototype
therefore measures the mechanism's sensitivity, not the real coverage.

## 6. Minimal disproof

* If a joint sweep of the two roles is possible for one session, a schedule search over the two
  launches and their row sets must find a 1-pass schedule. It will not: the witness is a 2-cycle.
* If the gather readout is not bit-exact with the full sweep at `m <= 16`, the differential fails.
* If a perturbed proposal can change a greedy token, the losslessness argument is wrong.

## 7. Exactness

Target rows must be bit-identical: same kernel path, same reduction order, same output slot.
`dense_rows` derives its reduction rotation from the **head row index**
(`dense.hip:118` `shift = (row*8) % groups`) and from nothing else, so reordering batch rows
inside the row-dot path is bit-safe; crossing the 16/17 boundary is not. The prototype proves both
directions.

## 8. Independent validation

Host differential, negative controls, and an exhaustive schedule search. A reviewer reproduces it
with one command; no GPU claim is made anywhere.

## 9. Future isolated hardware protocol

On a target node, with real weights: measure (a) drafter-argmax coverage of the inherited candidate
set at C = 64/256/1024/4096, (b) acceptance before/after, (c) round time before/after. Coverage
below the acceptance break-even kills the idea.

## 10. Retention and fallback

The candidate set is a proposal-side input. If coverage is inadequate the drafter must run its
full sweep **explicitly and reported**, never silently. No code path may choose between them
without emitting the choice.

## 11. What this cannot be

A 3x lever. See REPORT.md section 8 for the arithmetic and the falsifiable conditions.
