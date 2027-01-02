# PLAN.md — A8 (unconventional): causal branch-vs-chain optimizer

Work dir: `work/ma8` (this worktree only). Inputs: V (reference-v8/kernels), d92, y05, a107.
CPU only, one job, core 6, no services, no network, no engine edits, nothing committed.

## 1. Current full path and cost (read from source, not assumed)

One speculative step in V, per session, in row order:

1. `plan_drafts` (spec.cpp:1140-1195) bounds the learned draft length by
   `draft_cap` (runtime_internal.hpp:657-677) and the drafter's own cap
   (`kDflyRows-1`=5, `dspine2_k`, `dspark_k`); `allocate_drafts`
   (spec.cpp:1094-1116) shares `kSpecBatchRows`=576 minus anchors by
   `weight*(1+granted)`, weight = `ema_accept`.
2. The drafter emits `pending_drafts[0..K)` (dspine2.cpp:323-380: greedy =
   candidate argmax; sampled = `sample_distribution` over the 1024 Pass-1
   candidates with a position-keyed RNG, and the sparse q row is kept).
3. `spec_verify_plan` (spec.cpp:200-217) fixes the target shape
   V = min(K+1, 513, ctx_rem, out_rem) rows, drafts = V-1. **The target shape is
   a pure function of K.**
4. The target runs V rows. `greedy_commit_count` (runtime_internal.hpp:1664-1671)
   or `verify_one_hot` (:1636-1649) or the Lossless q-based walk
   (forward.cpp:3139-3215) walks row 0..V-1 and stops at the first rejection;
   commits = accepted + 1 (the correction/bonus token is always available from
   the last walked row).
5. Rollback is a **contiguous suffix** from `valid_rows`
   (forward.cpp:3236-3275: `window_restore_span`, compressor replay, page
   rollback, engram rebuild).
6. Next step re-drafts from the new anchor.

Cost per step, in the units this study charges: target rows V (dominant),
drafter rows K, one correction/bonus token, one rollback of `V - valid_rows`
rows, plus the q handling for sampled mode.

## 2. Work to remove

The proposal is a single chain of K rows. One row is spent on the deepest
position, whose survival probability is the smallest in the whole plan. This
study asks whether that row is better spent on a **second candidate at an
earlier depth** (a fork), at *identical* target shape V and *identical* drafter
rows K. Nothing else changes: no new row planner (d92 supplies the fork layout,
y05 supplies the fork-row verify rule), no new drafter (the runner-up is already
in the Pass-1 candidate list), no new target path.

## 3. Assumptions (each one is falsifiable and tested)

A1. Equal target shape: V_fork == V_chain, so the target forward is charged
    identically (`Cost::step` uses `rows()*target_row + K*draft_row`, and both
    arms have the same `rows()` and `K`). The fork is charged an **extra**
    multiplicative overhead h on the whole step, so r = 1 + h. No credit is
    taken for the fork stopping earlier.
A2. Equal drafter rows: the fork's K draft tokens are the trunk + branch A + the
    single-token branch B; the runner-up token costs no extra drafter row
    (dspine2.cpp:323-357 already materialises the candidate list).
A3. Branch B has **no drafted continuation** (lenB = 1). A longer branch B would
    need a second drafter round from the runner-up token; that is charged as an
    explicit extra drafter cost and is *not* claimed.
A4. The proposal is frozen before the target sees any continuation. The
    optimizer reads only the frozen proposal and the causal history of *earlier*
    steps.
A5. Per-session state only. No cross-session conditioning.
A6. The fork row is verified with the rule that is lossless for a candidate
    *set*: accept the drafted token with the existing q test, otherwise draw the
    existing residual sample and continue if it equals the runner-up. This is
    d92's `single_fork_supports_sampling` restriction (single_fork_plan.hpp:172-179)
    lifted by y05's sample-and-match at the fork row (y05_leaf_fork.hpp:609-680);
    per-child q acceptance is **not** used.

## 4. Conditional end-to-end opportunity and counterargument

Opportunity (derived, L1): with A = per-depth chain continuation probability,
P_i = prod A_1..A_i, and D_j = the probability that the row at depth j emits the
drafter's runner-up (the extra continuation a fork row buys there),

    commits_fork - commits_chain = P_{j-1} * D_j - P_K     (exact, all modes)

so the fork wins iff D_j > prod_{l=j..K} A_l. Per mode, with x the drafted token
and b the runner-up:

    greedy      : D = 1[argmax p == b]
    onehot      : D = p(b)
    lossless-q  : D = (1 - min(1, p(x)/q(x))) * (p(b)-q(b))+ / sum_t (p(t)-q(t))+

The last form is the probability that the *residual* sample lands on b given the
drafted token was rejected. D is measured by the estimator and by exact
enumeration, never evaluated from these formulas.

Counterargument, stated up front: **the fork can change the commit count by at
most +-1 per step**, because the two arms share one RNG stream and differ only
in (a) one extra commit when the fork row's emitted token happens to be the
runner-up, and (b) one missing commit when the chain survives to depth K. With
b = strongest-chain commits per step >= 1 and r >= 1,
    speedup = c/(b*r) <= (b+1)/(b*r) < 2,
so **3x is unreachable under equal target shape**. This study is expected to be
a negative result for 3x and a small positive/negative result for the shape
choice itself; the useful output is the exact break-even and the allocation rule.

## 5. Minimal disproof

One executable that (a) enumerates a tiny target/drafter law exhaustively in
exact rational arithmetic and checks the closed form above, and (b) checks the
+-1 coupling on every enumerated path. If the closed form or the coupling fails,
the whole opportunity claim is dead. Second disproof: a walk that accept-tests
both candidates with q (per-child acceptance) must break the sampled law; if it
does not, my law check is not discriminating and the study is void.

## 6. Exactness

Greedy: emitted stream must equal plain target greedy, token for token.
Sampled: the emitted *law* must equal p exactly (exact rational enumeration);
the *seeded* stream is explicitly **not** claimed identical (step_id enters
forward.cpp:3139's row seed and the two arms consume different draws). The
seeded divergence is exhibited as a counterexample, not hidden.

## 7. Independent validation

Every check is a two-sided test with a deliberately broken twin that must fail
it (per-child q acceptance; continue-along-A-after-runner-up; adopt-the-likelier
sibling; clairvoyant fork placement). No self-approval: this study claims
L1/L2 only and says so.

## 8. Future isolated hardware protocol (not run here)

After independent paired review: interleave chain-only and fork-enabled builds on
the same pinned revision, same weights, S=1,2,4,8; gate on exact greedy stream
equality, sampled law, cold/warm/queued TTFT, solo and slowest-stream decode,
ITL p99, and verified tool completion. Only then is any ratio a speed.

## 9. Retention and fallback

Fallback is the current engine, unchanged. If the break-even is not met in a
regime, the optimizer returns the chain shape and the study's only output for
that regime is the negative result. Nothing here is wired into V.

## 10. Revisions after implementation (record of plan changes)

The plan above was written before implementation. Five things changed once the
executable existed; they are recorded here rather than silently folded into the
sections above.

1. **D formula corrected for lossless-q.** The plan's `(p(b)-q(b))+` is wrong.
   The shipped row's runner-up probability under a residual sample is
   `(1 - min(1, p(x)/q(x))) * (p(b)-q(b))+ / sum_t (p(t)-q(t))+`, because the
   residual draw only happens when the drafted token was rejected.
2. **A second policy was added.** `DrafterOnly` (O1) uses only the drafter's own
   numbers and never reads a target output, so the "no conditioning on target
   observations" requirement is exercised in its strict form. `CausalCalibrated`
   (O2) keeps the causal reading: completed steps only, never the step being
   planned. Both are reported side by side.
3. **A fifth regime was added.** `runner-up-heavy` sets `q_floor = 0.05`, which
   under-weights the drafter's own runner-up. Without that lever D is ~0 in
   lossless-q mode in every regime and the fork is never chosen there.
4. **K selection was removed.** The joint optimizer over K was deleted: this
   study has no measured per-row cost, so ranking K would be an invented number.
   The joint view reports commits per step only and says so.
5. **Fresh-anchor validation was added, and the anchor had to be randomised.**
   The law must be measured on fresh single-token anchors, because a long
   trajectory does not see the same context distribution. The first version
   cycled the anchor deterministically over the vocabulary; that let the causal
   policy phase-lock to the cycle and choose the fork exactly on the steps where
   its own gain is impossible (0 alt hits in 3000 forks where the law promised
   25%). Anchors are now drawn from a seeded stream, identical for both arms and
   non-periodic. The paired table and the law now agree in 44 of 45 cells.
