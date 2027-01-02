# A07 — segmented DSpine2/DFly2 draft-stage execution (CPU 3, decode mechanism, no policy retuning)

Scope: read-only inspection of `../reference-v8/kernels` (proposed v8 kernels). No engine edits, no worker
change, no exposed knob change, no device, no network. Artifacts live only in `work/a07/`.

## 1. Current full path and cost (measured structurally from source, not from hardware)

`dspine2_draft_batch` (dspine2.cpp:1514) runs three pillars for a batch of `bs` sessions:

| Pillar | Row set | Row-proportional work |
|---|---|---|
| 1 entry fusion + slot init | `rows = bs*8` (`Dspine2Batch::rows()`, runtime_internal.hpp:810) | ctx_up: `7*(2*bs)` D2D `hipMemcpyAsync` (dspine2.cpp:1620-1636) |
| 2 3-stage backbone + 2 spine hops | `rows = bs*8` | attention `scores/normalize/attn_out` grids `(., 8*local_heads/4, bs)` (runtime_ops.hip:4799-4804); MoE dedup `rows*3` expert pairs; row-scaled FP32 AllReduces |
| 3 pass-1 Top-1024 + 7-step tail | `rows` then `bs` per step | `k_dspine2_topk_local<<<rows,256>>>` (runtime_ops.hip:4824); pass-1 D2H `rows*1024*8` B + 3-rank AllGather + host radix merge; tail `bs`-wide per step |

Every session is padded to `kDspine2Block = 8` rows (dspine2.cpp:3793: rows 1..7 are `kDspine2MaskToken`).
A session that asked for `count = c` tokens consumes only rows `0..c-1`; rows `c..7` are computed through
the whole backbone and never read. `target_k[b]` (dspine2.cpp:1805) and `active_mask` (1828) already stop
whole steps (`if (!active_mask) break;`, 1969) but never shrink work *inside* a step.

Dominant row-proportional term is **not** the GEMMs (M<=64 is weight-bandwidth-bound, so M-invariant in
cost) but the attention context re-reads: `k_dspine2_scores` gives each (session, slot, 4-head group) block
the full `kDspine2ContextWidth = 904`-row context (runtime_ops.hip:3933-3946), i.e.
`groups_per_slot * 904 * 512 * 2` B per query row per stage. Second is `k_dspine2_topk_local`
(6 radix passes over `head_rows` per row). Third is pass-1 D2H/AllGather/host merge and the row-scaled
FP32 AllReduce payloads.

## 2. Work to remove

P0 (exact by construction, no kernel variant change):
1. Padded query slots in the three attention kernels (grid y), padded rows in `k_dspine2_topk_local`,
   padded rows in pass-1 D2H / AllGather / host merge.
2. Padded rows in every row-scaled FP32 AllReduce payload (per-element reduction, rank-tree unchanged).
3. Tail step `j`: shrink the `bs*kHidden` AllReduce to the live sessions; idle sessions are already
   excluded from the compact candidate list (dspine2.cpp:1940).
4. Launch count: the `14*bs` D2D copies per spine hop / ctx_up block are pure data movement and can be
   one gather + one scatter each, with identical bytes.

P1 (blocked, needs a bit-exactness measurement): shrink `dspine2_moe_top3` rows. Dedup groups rows by
expert (dspine2.cpp:84-110), so the per-row accumulation order is a function of the row set.

P2 (blocked): any change of `rows`/`bs` that crosses a dispatch threshold (see section 5).

## 3. Assumptions

* Every retained row's arithmetic is independent of the other rows in its call. Verified per kernel for
  prepare, embed_from_core, entry_norm_cat, entry_finish, context, scores, normalize, attn_out,
  hc_collapse, silu_mul, spine_res_add, topk_local, soft_embed, alibi_recur, write_lift, tail_hoist_norm,
  tail_step_act, tail_rms_align, cand_score_shard(_compact). **Not** verified for the MoE dedup path.
* Per-element AllReduce is order-fixed over ranks, so shrinking the element count is exact.
* GEMM per-output-element K order is M-independent. **UNVERIFIED** (no split-K `atomicAdd` found in
  hip/linear.hip, but the tiling was not read). The planner therefore never relies on it: it keeps M.

## 4. Conditional end-to-end opportunity and counterargument

Opportunity: for 8 sessions with ragged counts, only the live rows pay attention/topk/collective cost.
Counterargument: the padded rows are cheap if the real bottleneck is weight bandwidth (M-invariant), and
the 904-row context may be largely L2-resident across the 6 head groups of one slot, so the structural
byte count is an upper bound, not a time. Nothing here is a hardware claim.

## 5. Exactness and the real shape thresholds

Dispatch thresholds found in the source, each of which can change a retained row's arithmetic:

| Threshold | Site | Effect |
|---|---|---|
| `rows == 1` | forward.cpp:57,66,79,88 | GEMV kernel instead of GEMM |
| `ProjectionSlice::launch` | runtime_internal.hpp:1863 | M padded to `min(original, limit+1)`, limit 16 (bf16) / 64 (fp8) |
| `rows <= 16` | dspine2.cpp:1662 | fused `hc_proj_sinkhorn` instead of `project_hc` + sinkhorn |
| `rows <= 16` | dspine2.cpp:76 | fused `hm_topk3_dedup_schedule` instead of `hm_moe_decode_dedup` |
| `snd_rows <= 16` | dspine2.cpp:1772 | paired `hm_bf16_gemm_pair_bf16` instead of two GEMMs |
| `bs == 1` | dspine2.cpp:1614 | per-slot M=1 linear instead of batched M=bs |
| `bs > 1` | dspine2.cpp:186 | sender-slot compaction copies |
| batch position `b` | runtime_ops.hip:4217 | `dspine2_u_state` is keyed by **batch position**, not session |

RNG: `dspine2_select_token` keys on `(seed, step_id, seq_id, emitted, depth)` only (dspine2.cpp:373) and
`draft_sample_sharded_depth` on `(seed, step_id, seq_id, emitted, rng_depth)` (spec.cpp:129) — no batch
position, so a segmented plan cannot move an RNG stream. `dspine2_pass1_prefix_lengths` and
`dspine2_update_greedy_active` are row-addressed, not position-addressed.

## 6. Minimal disproof

Enumerate every ragged `count` vector for `bs` in 1..8 and assert, for every retained row, that the
segmented plan emits the same (kernel variant, M, source offset, RNG key) tuple as the padded plan. Any
mismatch is a counterexample. Separately assert that a plan which reorders sessions (the DFly2
sort-by-count trick, runtime_internal.hpp:773) permutes `dspine2_u_state` with it.

## 7. Independent validation

Read-only reviewers re-derive the plan from the brief and re-run `work/a07/seg_check`; they do not edit
inputs. No self-approval.

## 8. Future isolated hardware protocol (not authorized here)

On a dev machine cross-targeting the cluster arch, with one job: run the padded and segmented plans on the
same frozen weights and a fixed ragged batch, compare (a) per-retained-row bitwise outputs of the
attention, topk and MoE outputs, (b) the `u_state` lanes, (c) wall time of the draft stage alone.
That is the first measurement that could move this from L2/L3 to L4.

## 9. Retention and fallback experiment

Retention: keep `work/a07/` only. Fallback: if the hardware run shows the context is L2-resident, the
attention term collapses and the surviving win is pass-1 bytes plus launches; then the change is not worth
its complexity and should be dropped rather than shipped.
