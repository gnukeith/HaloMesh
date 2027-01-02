# D119 PLAN — explicit Y09 tail rank agreement

## Scope and current path

- Required input: `cycle/pinned/y09/candidate` plus `cycle/y09` only. Base is the Y09 live-row DSpine2 tail candidate.
- Current accepted path in `runtime/src/dspine2.cpp`:
  1. Pass-1 computes local `target_k`; sampled `min_cum_prob > 0` replaces it with rank-0's payload via `dspine2_agree_error_and_payload` (16 bytes, one inline exchange).
  2. Slot-0 and each tail step `j` exchange `status + StepAgree{active_mask, plan_digest, toks[16]}` (76 bytes) through one inline mailbox exchange.
  3. `plan_digest` is 32-bit FNV-1a over `(bs, target_k)`. The helper returns only the owner's payload after sorting the three statuses. Each rank then checks `agreed.plan_digest` against its local digest.
  4. Tail plans are `make_plan(bs, target_mask(bs, j, target_k))`; dense rows feed `Dspine2RowMap`, the down-projection AllReduce, RMS align, score AllReduce, and selection.
- Full tail cost per step: one inline agreement exchange plus two FP32 AllReduces (down projection, score). The accepted path must not add a round.
- Defect 1: a 32-bit digest cannot prove all 16 exact `target_k` bytes (collision risk).
- Defect 2: non-owner ranks compare only the owner's digest with their own local digest. If the owner agrees with one peer and the third peer differs, two ranks proceed and the third exits `HM_ENGINE_E_PROTOCOL`, leaving asymmetric collective participation.
- Defect 3: mixed prior/new binaries can reach the tail exchange with different message layouts/lengths; preflight has no feature bit distinguishing the explicit-plan protocol.

## Work to remove

- `dspine2_tail::plan_digest` and all `plan_digest` fields/checks.
- Owner-only tail plan comparison in `dspine2.cpp`.
- Any extra round or additional shared-memory/device allocation: none introduced.

## Changes

1. `runtime/src/dspine2.cpp`
   - Replace `StepAgree.plan_digest` with an explicit `TailStepPlan{uint32_t bs; uint8_t target_k[kDspine2Slots];}` prefix and static size/layout assertions.
   - Exchange `status + TailStepPlan + active_mask + toks[16]` = `4 + 20 + 4 + 64 = 92` bytes inside the 96-byte inline mailbox.
   - Pass `sizeof(TailStepPlan)` as the plan prefix length to `dspine2_agree_error_and_payload` at slot 0 and every step; remove the post-hoc digest check.
   - Fold the pass-1 agreement validation (`agreed_k[b]` range vs local slot count) into the existing slot-0 status instead of returning locally before peers enter the exchange, so that failure is symmetric and still uses no new round on the accepted path.
   - Keep owner propagation for allowed-to-differ owner decisions (`active_mask`, `toks`): rank 0 owns slot 0 and greedy steps; `j % 3` owns sampled step `j`.
2. `runtime/src/runtime_internal.hpp`
   - Extend `dspine2_agree_error_and_payload` with `uint32_t plan_bytes = 0u` (default preserves pass-1 owner-only target-k agreement and existing call sites).
3. `runtime/src/dspine2_tail_live.hpp`
   - Delete `plan_digest`; keep the pure plan builders unchanged.
4. `runtime/src/engine.cpp`
   - Add distinct feature bit `1u << 6` to `fabric_preflight_mode` so any mixed prior/new binary fails symmetrically at the connect preflight barrier with `HM_ENGINE_E_PROTOCOL`, before any tail exchange.
5. `work/d119/` artifacts
   - `d119_plan_agreement.patch`: zero-fuzz `-p1` patch versus `pinned/y09/candidate` root.
   - `d119_plan_agree_host_test.cpp` + `d119_extract_prod.sh`: production-bound host test generated/extracted from the patched production files, compiled with `g++ -O2 -std=c++20 -Wall -Wextra`, run with `taskset -c 8`, one job, capped memory/files.
   - `d119_earlier_mismatch_probe.cpp`: executable model/control for the earlier guards.
   - `d119_run.sh`: reproducible copy/apply/extract/build/run driver.
   - `REPORT.md`, assumptions, and remaining blockers.

## Invariants and exactness

- On an accepted exchange, all three ranks have identical statuses `OK`, identical exact `bs` and all 16 `target_k` bytes, and adopt the owner's `active_mask` and 16 tokens.
- On any plan disagreement (owner/non-owner or two non-owners with the owner matching one), each rank compares its local plan with both peers; because inequality is detectable from every member of a non-singleton differing set, all three ranks return `HM_ENGINE_E_PROTOCOL`.
- Error precedence: transport error first; otherwise sort `{local_status, peer0_status, peer1_status}` and return the lowest non-`OK` status before plan comparison, preserving existing status ordering. Plan mismatch precedes owner-link validation/propagation.
- Slots: `bs` is the number of valid batch slots (1..16); all 16 `target_k` bytes are compared even when `bs < 16`; `Dspine2RowMap` and candidate entry row bits continue to use the agreed dense row index.
- All branches: greedy and sampled; slot 0 and per-step owners 0/1/2; `compact_cand == false` full-bs path unchanged; `eff_max_count <= 1` / `!active_mask` early-return path still performs the slot-0 agreement before returning; `!fabric.connected` keeps local behavior `local_st`.
- No extra exchange on the accepted path: one inline exchange per existing agreement point, zero new collectives.

## Assumptions and current-source investigation

- All ranks enter the tail with the same `bs` and per-slot request metadata from the broadcast step plan and local draft proposal path; the new slot-0 plan exchange now proves exact `(bs, target_k)` agreement before any live-row plan is used.
- `compact_cand` is derived from readiness-checked `rdma_zero_copy`, transient `e.pipe` (null during drafting), fixed geometry/candidate constants, and the plan-checked `bs`. Head shard rows/offset are rank-specific but satisfy the compact condition for the fixed model (`split32_extents(kVocab)` gives <=65536 and in-range shards).
- Earlier decisions that can still break safety and are not fully proven by this exchange:
  - Pass-1 validation is folded into slot-0 status (fixed here); however `batch.slots[b].count` or `bs` divergence before `dspine2_draft_batch` still lets earlier tail collectives (entry/backbone, `rows = bs * kDspine2Rows`) size differently before the exchange.
  - `Dspine2Batch` slot set and counts are constructed from local `SeqState`/draft requests; their equality relies on the broadcast plan and identical prior owner-agreed decisions. Any earlier rank divergence (e.g., external seed / adaptive state / deferred offer mismatch in `resolve_drafts`, or `finish_hybrid` local pre-exchange guard) is not repaired here; the new exchange rejects it symmetrically once all ranks reach the exchange, but cannot prevent an earlier rank-local exit.
  - `compact_cand`/`live_rows` is not carried in the 92-byte message; it relies on readiness/geometry invariants above. A mismatch changes `m` despite identical `(bs, target_k)` (negative control in the host test).
- These are recorded in `REPORT.md` as remaining blockers before claiming unrestricted live compaction in every possible failure/configuration path.

## Conditional end-to-end opportunity and counterargument

- Opportunity (same contract, lossless): live-row compaction removes dead-row GEMM work and both AllReduce payloads for rows whose `target_k` depth ended, while preserving exact tokens, probabilities, sparse Q, masks, and visit order.
- Counterargument: the tail is only part of the end-to-end token path (target backbone/prefill/verification/RDMA/draft overhead dominate in observed client data). A tail-only reduction is not a 3x end-to-end claim. Also, plan agreement is a correctness precondition, not a speed win; the accepted path's added comparison work is 2x20-byte memcmp per existing exchange, no round.
- Falsifiable condition for >=3x tail benefit: accepted live-row fraction and reduced collective/GEMM bytes must translate to measured tail wall time under the full critical path. Any accepted-path extra round, any asymmetry, or any non-identical bit/error result falsifies this patch.

## Minimal disproof / negative controls

- Host test must fail if:
  - any single `target_k` slot (0..15) differs on any rank (including non-owner pairs),
  - `bs` differs on any rank,
  - old owner-only comparison is substituted (shows 2 proceed / 1 exits),
  - status ordering is reversed or plan mismatch preempts a real status error,
  - owner decisions are not adopted when only `active_mask`/`toks` differ,
  - peer link order is reversed/mis-mapped,
  - mixed prior/new preflight modes are accepted,
  - accepted path performs more than one exchange,
  - `StepAgree` wire bytes exceed 96.
- Production binding: the test extracts and compiles the exact patched function bodies/definitions from `candidate` (not a hand-rewritten mirror) and checks the patched source digest/line extraction.

## Exactness and independent validation

- Bit-exact semantics are unchanged: plans only choose which rows are live; live-row kernel maps dense rows back to canonical `b` for inputs and dense row index for outputs. New test exercises plan acceptance/error behavior and message layout; existing Y09 differential remains the semantic reference for live-row vs full-bs equality, rerun if its header dependency is adapted (this patch removes `plan_digest`; do not edit read-only inputs).
- Independent review: not performed by me; paired reviewer gate remains mandatory per `review policy`. No self-approval.

## Future isolated hardware protocol (not run)

- On an approved isolated 3-node gfx1151 cluster: build one pinned binary, verify preflight accepts homogeneous builds and rejects mixed old/new builds; run greedy + sampled parity on four fixed cases, compare full-bs vs live-row tokens/probs/sparse Q, measure TTFT/cold prefill/decode/concurrent slowest stream/p99 and collective counts. No hardware, GPU, Cargo, network, services, or cluster actions in this task.

## Retention and fallback

- `dspine2_tail::kLiveRows` remains the compile-time A/B switch (`false` gives original full-bs identity plans). `compact_cand == false` retains the original full-bs tail path. No runtime fallback from RDMA to TCP; failures remain explicit.
- Retain only the minimal explicit-plan patch and test artifacts; delete scratch binaries/generated extracts after capturing concise evidence.

## Constraints

- Owned scratch: `work/d119` in isolated worktree only. CPU 8 (`taskset -c 8`), one job, <=800 MiB RAM, bounded files/output. No GPU builds, services, agents, network, global writes, commits, or PRs.
