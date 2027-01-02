# A81 / x06, plan (written before implementation)

## 0. Lane and inputs
Assignment: make A81 concrete in production against v8. Allowed reads: cycle/frontier.md,
cycle/brief.md, cycle/a81/, ../reference-v8/kernels, local skills. Writable: work/x06 only.
[Local workflow details omitted.]

## 1. Current full path and cost (v8, read from source)
One decode step with speculation, per sequence, in forward_execute:

1. resolve_drafts / run_drafts: drafter (dfly kDflyRows=6, dspine2 kDspine2Rows=8,
   dspark kMtpBlock=5) or ngram/suffix proposer fills pending_drafts[0..K).
   spec.cpp:1228-1360, spec.cpp:1134-1202.
2. Target forward over V=K+1 rows: target_layers + head.
3. HeadProjection::prepare (forward.cpp:2287-2337): fused head_gemv_local_argmax over
   ALL head.size rows, one readback_args(head.size) D2H of head.size*8 bytes, then
   inline_pick_batch (collectives.cpp:859-904) reduces local argmax to global argmax
   in RDMA inline rounds of kInlinePicks = HM_RDMA_INLINE_MAX_BYTES/kPickBytes = 96/6 = 16.
4. Verification: greedy_commit_count (runtime_internal.hpp:1664-1670) or
   greedy_verify_picks (forward.cpp:527-547) picks the committed prefix.
5. Rollback of state past valid_rows, emit, then finish() -> propose_batch for next step.

## 2. Work to remove / question asked
Nothing is removed. A81 asks whether the predictions already computed for the rows that
verification discards can build the next proposal without a drafter traversal.

## 3. Assumptions
(a) Greedy only for the free lane. Sampled rows go through verify_sharded_unfiltered_batch
    or cyclic_verify_exchange, whose exchange is per-row-decision and stops at rejection;
    there is no free global argmax for discarded rows. Sampled mode is therefore declared
    unsupported and must fail explicitly, not degrade.
(b) Shadow only. No selected draft, no target width, no numerical dispatch, no head changes.
(c) The offer is frozen at correction, before the next step's rows exist. Scoring happens in
    the next step's verify against rows the target actually evaluated.

## 4. Conditional end-to-end opportunity and counterargument
Per sequence-step, promoting a lane proposal removes exactly one drafter traversal D and
replaces the drafter's acceptance a_d with the lane's a_l. With target verify cost T:

    speedup = (a_l / a_d) * (1 + D/T)

So promotion wins only if a_l/a_d > T/(T+D), and 3x needs a_l/a_d >= 3T/(T+D), i.e.
D >= 2T when a_l <= a_d. D/T is unmeasured here; it is the decisive quantity.
Counterargument, structural: every reject-lane row is conditioned on the rejected draft
token, so no row in the lane is the target's prediction after the committed prefix. The
first next-step token therefore has no exact support in the lane. a_l is bounded by a
wrong-context guess plus whatever the existing suffix proposer already captures with
correct context.

## 5. Minimal disproof
A host check that (i) reproduces greedy_commit_count exactly, (ii) shows the lane yields
zero edges when a == V, (iii) shows an unexchanged row is never offered, (iv) shows a stale
or recycled lane is dropped, (v) shows twins with identical lanes and different futures get
identical offers, and (vi) shows a shadow build emits a bit-identical stream to baseline.

## 6. Exactness
The shadow reads only picks[] and plan.spec_drafts[], both already produced by the existing
argmax and exchange path. It adds no arithmetic to any token decision. Committed tokens are
unchanged because nothing in the shadow path writes drafts, rows or emitted_tokens.

## 7. Independent validation
host_check.cpp compiles reject_lane.hpp with g++ -O2 on CPU, no HIP, and is runnable by a
third party with no v8 tree. Negative controls are discriminating: each control is written
so that it fails if the corresponding guard is removed.

## 8. Future isolated hardware protocol
Measure D/T and a_d on real streams first (drafter wall time vs target verify wall time,
same step, same shapes), then run the shadow for N steps and read a_l. No cluster change
until the gate in ops/AGENTS.md passes.

## 9. Retention and fallback
The shadow is off by default (env gate, default 0) and contributes no rows. Deleting
reject_lane.hpp and the patch restores v8 exactly. If any invariant fails, keep v8 unchanged.
