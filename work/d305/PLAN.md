# D305 PLAN — causal cost of one miss in the matched 3-rank caller

Owner `work/d305` (isolated checkout), lock/core `8`. Inputs read-only:
`Q/{p9,d268,d270,ma18,d225}` (`Q=.../compare-v1`), `V=.../review/reference-v8/kernels/runtime/src`,
`cycle/pinned/{y21,y20}`, `H` only as referenced by D268. No device/HIP/RDMA/weights/real text;
all timings are L3 host CPU under one `taskset -c 8` core, mock device projection.

## Question / falsifier

P9 stopped at one step (S=3 K2 accept 9 tokens/2.52ms vs miss 7/2.54ms). This study runs the
matched caller to **exact equal committed outputs per stream (9/27/81)** and bills the miss
to every user, including streams already at their stop waiting for the catch-up step.

- **Hypothesis:** a single early/last rejection costs exactly one extra caller step for the
  affected stream (deficit `count-valid`); when stop targets are equal the extra step is
  paid by all streams (session debt ~ one catch-up step + order/plan change after finishers
  drop); when stops are unequal or arrivals stagger, the same miss is hidden from later
  streams but still extends the missed stream's own completion.
- **Rival:** the miss is absorbed inside the same number of steps (perfect compensation) or
  the catch-up step is not equivalent to a clean step (e.g. remaining-clipped ragged plan
  emits fewer than deficit, plan/order churn costs more, or Y21 vs Y20 changes the bill).
- **Falsifier / disproof:** any stream emits != projected target tokens, any ordinal gap/dup,
  any rank disagreement (`state_hash`, events, terms, status, gate timeout), any step without
  gate pass, any clean/miss catch-up step delta != expected (+1 for single miss, ragged plan
  in catch-up), or any Y20/Y21 token/state/plan-count divergence on the same miss mask.

## Matched caller and exact seam

D268 `caller.hpp` (pinned sha) supplies real `plan_build_words -> plan_parse_words ->
resolve_drafts -> verify_one_row/verify_one_hot -> rollback -> callback`, 3-rank `Gate`,
`dspine2_merge_topk` Y21/Y20 switch, `SerialModel`. One explicit seam is added in our local
copy: `StepInput.active_mask` compacts the HM batch/req list to active streams (production
`batch.n_slots`), leaving inactive slots' state untouched ("per-slot stop and carry") and
letting late slots enter on later steps ("arrival"). The patch is diffed and hashed; default
`active_mask=0xffffffff` is byte-identical to D268 behavior. Config: `dspine2_k=8,
multi_k=2, max_active=8, adaptive=true, greedy, suffix=128, full 409600 history`; S=1 gets
adaptive K8 (9 rows/step), S>=2 gets K2 (3 rows/step) so 9/27/81 targets are 1/3/9 (S1) or
3/9/27 (S3/S8) clean steps.

## Matrix

For S in {1,3,8}, N in {9,27,81}, selector in {Y21(0), Y20(1)}, plus ordinary control
(`spec_enabled=false`):
1. `clean` — no miss, all accept.
2. `first_rej` — slot0 draft0 miss on step0.
3. `last_draft_rej` — slot0 deepest draft miss on step0 (K2 index1, S1 index7).
4. `final_step_rej` — slot0 draft0 miss on the last clean step.
5. `staggered` — each active slot misses once at staggered step/depth masks.
6. `unequal_clean` / `unequal_miss_short` / `unequal_miss_long` — per-slot different targets
   (S3 {9,27,81}; S8 {9,27,81,9,27,81,9,27}); miss in shortest vs longest stream.
7. `arrival` / `arrival_miss` — slot si enters at step si (S3 offsets 0,1,2; S8 0..7),
   equal targets; `arrival_miss` slot0 draft0 miss at step0.
8. `no_propose` — exact forced `StepInput.no_propose=true` every step (same targets) and
   exact ordinary control; compare exact steps/tokens/state/gate (`spec_verify=0`).

For every step/run check: 3 ranks status=0, events/terms/emitted equal, state hash equal on
all slots, `gate_rounds>=1`, `gate_timeouts=0`, `gate_bytes>0`, `inner_mismatch=0`; each
stream token == `true_token(seq,m)` and callback index == emitted ordinal; incremental
`SerialModel` full-state equality after each step (carry for inactive slots); exact target
count at stop; rollback count matches forced miss; plan counts = source expected
(`min(draft_cap(active), remaining-1)+1` etc, ragged `[2,1]` catch-up). Count plan/order
changes: active seq order transitions, plan-count/row/spec_verify transitions, and steps
strictly after first stream finishes (wait/catch-up). Cost: whole session wall, per-step
median, per-stream own completion vs session completion, wait-after-own-stop, first event,
stage sums, wire bytes (packet/trim/plan/gate/inner/journal/ring/comp), copy counts,
rollback rows. 3 independent repeats per config (median; host jitter reported as range/SD);
deterministic checks repeated every run; g++16 + clang++23 normalized identical.

## Expected vs observed to fill

Expected: clean steps = N/9 (S1) or N/3 (S3/S8); single miss always +1 step; deficit1
catch-up plan count1 `spec_verify=0` (exact no-propose) and deficit>=2 catch-up plan
count 1+draft count capped by remaining; other streams finish clean step then wait one
catch-up; unequal/arrival hide global debt when a longer/late stream exists; Y20/Y21 differ
only in merge host ns/copy (Y21 <= Y20), never tokens/state/plan counts.

## Cost/uncertainty and bounds

One locked core 8, 650MiB RSS / 64MiB scratch, output dir TMPDIR, ulimit -c 0 -f 16384.
No warmups excluded (setup charged); mock projection/verify host loops dominate, unknown
device (GEMM/attn/MoE/head/readback/RDMA/HIP/tokenizer) remains named unknown, never zero.
No time/token division as the headline; report full elapsed and marginal step/finish debt.

## Next consumer

Coordinator A: if miss = +1 elapsed step paid by all equal-stop users and plan/order churn
starts only in catch-up, weight D292/D270 per-commit formulas with this exact extra step
(and no-propose count1 path); if Y21/Y20 split appears only in merge, keep selector choice
orthogonal to miss policy. Named next test: run D292 task tapes with this stop/carry driver
and native weights to replace mock wall with device step.
