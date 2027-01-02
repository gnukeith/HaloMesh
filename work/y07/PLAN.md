# Y07 — DSpine2 greedy tail: predecessor-rank observation + same-shape bundle planner

Scope: one isolated patch against `reference-v8/kernels`, plus a CPU harness under
[Local workflow details omitted.]
no cluster. Allowed extra input read: `cycle/y04/y04_tail_plan.cpp`.

## 1. Current full path and cost (read from source, not assumed)

`dspine2_draft_batch` (dspine2.cpp:1514-2082) runs, per draft call, for a batch of
`bs` sequences with per-slot depth `count` (1..`kDspine2Block`=8):

1. Backbone + Pillar 1/2 over `rows = bs * kDspine2Rows` (always `bs*8`).
2. Pillar 3 Pass-1: `linear_bf16_to_f32(x_norm, head, rows)` then
   `dspine2_topk_local` then `dspine2_allgather_topk(..., ordered=false)`.
   Result: a **frozen** shortlist `merged_ids/merged_vals[(b*8+j)*1024]`.
   `dspine2_merge_topk` with `ordered=false` leaves the row **unsorted**; only the
   winner set and the `(val desc, id asc)` boundary tie-break are exact
   (dspine2.cpp:624-812). Array position is therefore *not* rank.
3. Slot-0 selection straight from Pass-1 (`dspine2_select_token`, greedy).
4. Tail loop `j = 1 .. eff_max_count-1`. Per step:
   `dspine2_tail_step_act` (gathers `tail_gu_e_cache[prev_tok]`) ->
   `linear_bf16_to_f32_cached(tail_down_proj)` -> 1 FP32->BF16 AllReduce ->
   `dspine2_tail_rms_align` -> `dspine2_cand_score_shard_compact` over the
   **frozen Pass-1 ids of row (b,j)** -> 1 FP32 AllReduce into host pinned memory ->
   host `dspine2_select_token` -> 1 inline agreement exchange (68 B).

So each tail step costs 3 collectives and is **serially dependent**: the gather for
step `j+1` cannot start until the host has picked `y_j`, which needs the score
AllReduce *and* the agreement exchange.

Actual geometry (loader.cpp:295-297, math.cpp:19, runtime_internal.hpp):
`tail_gate_proj` = `tensor(..., kDspine2TailInter=5120, 2*kHidden=10240, bf, axis=1)`
-> row-sharded, so `local_inter = split32_extents(5120) = {1728, 1696, 1696}`
(matches the source comment "paired GU_h (35.4 MB)" = `2*1728*5120*2`).
`tail_down_proj` = `tensor(..., kHidden=5120, 5120, bf, axis=2)` -> col-sharded,
`local_cols = {1728, 1696, 1696}`.
`tail_gu_e_cache` = `[kVocab=129280, 2*local_inter]` bf16 (852 MiB on rank 0).

## 2. Work to remove

The serial chain `score AR -> host select -> agree -> dependent gather`.
A plan that **prefetches** the predecessor-dependent work for the top-P Pass-1
candidates of row `(b, j-1)` removes it, at the price of P-1 wasted rows per
speculative row and a repair on every miss.

## 3. Assumptions (all source-checked, all falsifiable)

A1. `merged_ids/merged_vals` are host-pinned, filled before the tail loop, and never
    written again inside it. -> observation needs **zero new synchronization**.
A2. `target_k[b] == batch.slots[b].count` in greedy mode
    (`dspine2_pass1_prefix_lengths` is only called when `!greedy`).
A3. `agreed.active_mask` after step `j` is exactly the `ran_mask` of step `j+1`.
A4. The exact rank of the greedy winner under `(val desc, id asc)` equals
    `#{i : v_i > v* or (v_i == v* and id_i < id*)}` over valid entries — the same
    order `dspine2_select_token` uses.
A5. BF16 GEMM switches from row-dots to WMMA at `M = 17`
    (dense.hip:287,690; runtime_internal.hpp `ProjectionSlice`). Any bundle must
    keep every GEMM launch at `M <= 16` or the bits change.
A6. `dspine2_step_scores_pin` holds only `kDspine2MaxScores = 16384` floats
    (runtime_internal.hpp:90,95) -> a single score collective can stage at most
    **16 rows**.

## 4. Conditional end-to-end opportunity

If the measured complete-all-hit-at-R=1 group rate is `g`, the bundle collapses
`3d+2` collectives into `1 + 1 + ceil(rows/16) + ceil(payload/96) + 1` plus
`2` repair collectives per depth that contains a miss. Counted in **phases**, not
time. See REPORT.md for the exact arithmetic and the refutation.

## 5. Counterargument

The bundle computes `bs*(1 + P*(d-1))` rows instead of `bs*d`. At `P=1` that is
identical compute; at `P>1` it is `P` times the speculative work. Combined with A6
the score collective cannot be batched beyond 16 rows, so the phase saving is much
smaller than the naive "one collective for the whole tail".

## 6. Minimal disproof

Feed the observation a shortlist whose Pass-1 ordering disagrees with the tail
ordering and check that the recorded rank is the **Pass-1** rank, not the tail rank
and not the array position. Feed the planner a row with duplicated ids and a row
with fewer than `P` valid candidates and check it abstains. Feed adoption a wrong
predecessor and check it reports a miss, not a hit.

## 7. Exactness

No arithmetic is added to the inference path. The patch is `#ifdef`-guarded and
**off by default**, so the default build is behaviourally unchanged. The planner is
a pure host function that nothing calls by default.

## 8. Independent validation

Not available to me: the cycle requires paired independent review, which the
coordinator alone requests. I produce only the artifacts and the negative controls.

## 9. Future isolated hardware protocol

Enable `-DHM_DSPINE2_GREEDY_TAIL_OBS` on a dev build, run a fixed greedy workload,
read the snapshot, and decide `P` from the measured `groups_all_hit`. That is an
L3/L4 step and needs the pre-deploy review gate. Not performed here.

## 10. Retention and fallback

The observation is additive and bounded (17.4 KB). With the macro off, nothing is
allocated and nothing is called. The planner abstains (`reason != 0`) whenever a
limit, a tie ambiguity or a capacity bound is hit, and the caller keeps the existing
serial path.

## 11. What this task explicitly does *not* do

No change to inference, no new synchronization, no token IDs in any output, no
per-token file I/O, no HIP build, no synthetic speed. Phase/byte/FLOP counts are
counts, not time.
