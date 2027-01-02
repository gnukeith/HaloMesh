# Y05 report — one pre-frozen extra leaf reused as a target bonus for general sampled q

**Outcome.** D92's single-fork state plan and Y02's pre-frozen one-extra-candidate leaf are
united for **general sampled q**, where D92 is fail-closed. The union is exact in
distribution and exact in greedy. It is **not** bit-exact with the native round in sampled
mode, and an extra target row pays for itself only in a narrow regime. Host only: no HIP, no
[Local workflow details omitted.]

## Artifacts, commands, checksums

| file | lines | sha256 |
|---|---|---|
| y05_leaf_fork.hpp | 881 | 4e3e805ae98e8a3db6ba510870a5515a48249f68a10f3ca78c24605a655cd028 |
| y05_check.cpp | 926 | 8716c43cb0d80523e811fdca1663439bf030b83996db8e7f13643a8f5916ef2e |
| PLAN.md | 129 | da8e340fc5c0c8c6f2f30f6214e264a83939be6dc1adfa9117afc1925520c820 |
| run.log | 74 | 131bd666e01c9d74592f6d6d2d69728f34a80cb404462bc5162099bd4b0857be |

    g++ -O2 -std=c++20 -Wall -Wextra -o y05_check y05_check.cpp   # clean, zero warnings
    ulimit -f 16384 && taskset -c 0 ./y05_check                    # PASS: 130 checks, 0 failures

GCC 16.2.1, one core (core 0), 1.62 s user / 1.71 s wall, **peak RSS 17 388 KiB** (limit
450 MiB). Inputs read: ../reference-v8/kernels and cycle/{d92,y02} only.

## The union

Row ownership is a pure function of (p0, K, leaf.depth) and is fixed before any target output
exists. With j = leaf.depth - 1:

    row 0            anchor                      depth 0
    rows 1..j        trunk (shared)              depth 1..j
    row  j           FORK ROW, logits -> p_j     predicts draft position j
    rows j+1..K      branch A = drafts[j..K-1]   lenA = K-j   (row K is the bonus row)
    row  K+1         branch B = { x2 }           lenB = 1     (the leaf row)
    rows = 1 + j + (K-j) + 1 = K + 2

This reproduces Y02's Frozen::rows = K+2, leaf_row = row_base+K+1 and
parent_row = row_base + depth - 1 exactly, and it is a legal D92 fork because
lenA = K-j >= 1 follows from Y02's depth <= K cap. Branch B attends trunk rows
[0, j] only; branch A rows are excluded, which is what makes the leaf row's logits exactly
p(. | prefix, x2).

## The deliberately limited leaf

At the fork row the **original** accept/reject/residual draw runs exactly once
(forward.cpp:3118-3200). If its corrected token equals the pre-frozen x2, row K+1 is
reused for one **fresh target bonus**: sample_distribution(p_leaf, vrng_leaf), where
vrng_leaf uses the same seeding law at the leaf's own absolute row index K+1, so it is a
distinct stream from every chain row. **No second q test is ever performed** — the
speculative correction is exact only for one proposal per position, so x2 is never treated
as a second candidate. No RNG draw, sampling step or EOS check is skipped: the bonus is
suppressed when the corrected token is EOS, and when the remaining budget is exhausted.

## What the 130 checks cover

| section | what it establishes |
|---|---|
| 1 plan shape | ownership, trunk-only leaf ancestors, and **explicit rejection** of K=0, depth=0, depth>K, x2==x1, x2>=kVocab, draft>=kVocab, context overflow, and K=512 + leaf (514 rows > kSpecMaxRows 513). K=511 + leaf = 513 rows fits exactly. |
| 2 exact enumeration | rational (__int128, gcd-reduced) enumeration of both laws over a 6-token support. Native law sums to exactly 1; leaf law sums to exactly 1; the leaf's marginal over the emitted prefix equals native **exactly**; the bonus law equals p(. given prefix, x2) **exactly** on every hit stream. |
| 3 sampling vs law | 4000 rounds of the real code against the exact law: max deviation 0.00828 (bound 0.030). Leaf chain tokens bit-identical to native on **all 4000** rounds. |
| 4 modes | greedy (no RNG), one-hot, greedy with a real leaf hit, mixed greedy+sampled in one step, and Missing failing closed. |
| 5 differential | 240 rounds: every commit map verifies; the fork's committed state equals a linear plan replay over the same realized tokens (240/240); gate-off reproduces native exactly (240/240); leaf fired 38 times; journal span clamped to kWindow (296 -> 128). |
| 6 counterexamples | mutated q row, residual clamp, bonus-row discriminator (sampled and greedy), leaf RNG sharing, leaf-after-EOS, mode-gate row count, leaked leaf ancestors, seed distinctness. All discriminate. |
| 7 dispatch | ownership consistency for every r0 and g in 1..18; 16/17/18 all take the cyclic path with max_owned = 6; 19 and 20 do not; two negative controls on the owner and slot mapping. |
| 8 quantification | crossover inequality, the two-parameter drafter grid, structural cost counts. |

## Exactness: what is and is not established

**Established (machine-checked).**

- E1 The leaf never perturbs the tokens it does emit: the first L emitted tokens are
  bit-identical to native on every one of 4000 sampled rounds.
- E2 On the hit event the appended token's law is exactly p(. given prefix, x2), verified in
  exact rational arithmetic on every hit stream, not by sampling.
- E3 The bonus draw's seed is distinct from every chain row's seed; a mutation that shares the
  fork row's stream produces a different token.
- E4 Greedy stays exact — no RNG is consumed at all, and the bonus is the leaf row's argmax.
- E5 Gate off reproduces the native round exactly, tokens and committed state.
- E6 A leaf row is committed **only** when the leaf fired, and only as the last kept row.

**Not established — stated plainly.**

- **Sampled bit-parity with native is not claimed and is structurally unavailable.** The
  native round stops at a rejection; its next token comes from the *next* step's plan with a
  different step_id. A leaf bonus necessarily shifts the RNG stream. Distributional
  exactness holds; bit-parity does not, except in the degenerate case where the next step
  would have drawn a zero-draft bonus at the same absolute emitted index.
- The top_k / top_p branch of build_distribution is a **documented surrogate**; no exactness
  claim depends on it and every exactness test uses top_k = 0, top_p >= 1.
- Exactness is a property of the decision rule over **arbitrary** p and q, so it does not
  depend on how p is produced. It is not a statement about any real model's distributions.

## Results

    P(reject at fork row AND corrected token == x2) = 25/224 = 0.111607142857
    accept probability at the row before the fork    = 25/32  = 0.781250000000
    accept probability at the fork row               = 3/7    = 0.428571428571
    residual mass at x2 given rejection              = 1/4    = 0.250000000000
    hit mass == reach * (1 - a) * rho, exactly       -> verified in rationals
    leaf hits observed                               = 420 / 4000 sampled rounds

## When an extra target row is valuable

Per round the leaf adds +1 token with probability
reach(j) * (1 - a_j) * rho_j, with a_j = min(1, p_j[x1]/q_j[x1]),
rho_j = max(p_j[x2]-q_j[x2],0) / Z_j and Z_j = 1 - sum_t min(p_j,q_j).

**The main result is negative, and it is structural.** x2 is the drafter's own runner-up,
so q[x2] is large, and the residual law subtracts exactly that mass. Two consequences:

1. If q2 >= p2 the numerator is **exactly zero** and the leaf can never fire. Verified on
   every grid point with g2 >= 0.
2. Firing needs q1 > p1 **and** q2 < p2 simultaneously — the drafter must over-weight its
   rank-1 pick and under-weight its own rank-2 pick.

Against the competing use of the same row (one more draft depth), reach(j) cancels and the
exact crossover is

    (1 - a_j) * rho_j  >  a_j * prod_{i=j+1..K+1} a_i

At the last draft position with a uniform per-position accept a this is rho > a^2/(1-a):
a = 0.5 needs rho > 0.5; a = 0.6 needs rho > 0.9; **a >= 0.7 is impossible** since rho <= 1.
On the two-parameter grid the leaf wins only at a <= ~0.4 — i.e. when the drafter's own top
pick is accepted less than about 40 % of the time. At a = 0.8, which is the regime a working
drafter lives in, no rho can make the leaf beat one more draft depth.

Structural cost of the extra row, from mirrored constants: **+1 target row, +0 drafter rows,
+0 drafter messages, +8 plan words, +25 600 row-scaled reduction elements (102 400 B FP32)**,
plus a deferred full-vocab gather of 129 280 elements on a hit. In the scenario above the
wasted-row fraction is 0.9062. Marginal verify, weak hits, extra experts (kTopK = 6 of
kExperts = 384 may add expert loads the batch did not already touch), tail-step cost, RDMA
bandwidth and synchronization rounds are **not measured** and are not extrapolated. When
another session already runs the extra depth, Y02's extra_draft_cost(bs, true) makes the
competing draft cost zero drafter tail steps, which strengthens the negative result further.

## Cost of failure

If the leaf is attached without explicit row marks, production's "r+1 < count" discriminator
makes the bonus row a draft row. Sampled: it reads a q row that does not exist. Greedy: it
reads past pending_drafts, and if that read happens to return the bonus token the walk
continues into the leaf row and **emits the leaf row's argmax unconditionally** — a silent
lossless violation, because that distribution is conditioned on x2, not on the chain. This is
reproduced as a counterexample (baseline 3 tokens, mutated 4 tokens). The same class of bug
appears in the mode gate: feeding the plan row count instead of the chain row count makes
spec_verify_mode return Missing, a hard failure rather than a fallback.

## Unresolved device barriers

- **B1** Deferring the leaf row's full-vocab gather needs a plan-level row flag. The bits read
  in RowPlan::flags are bit0 engram, bit1 emit logits, bit2 spec verify; no spare bit was
  identified in the source read.
- **B2** count is production's draft/bonus discriminator in verify_one_row,
  greedy_commit_count and spec_verify_mode. The union marks rows explicitly, but honouring
  the marks is an **engine edit**, out of scope here.
- **B3** use_cyclic_spec_verify caps g <= 18 and local_dec[6] caps 6 rows per rank.
  16 -> 17 rows fits; 18 rows + leaf = 19 does not take the cyclic path and must use the plain
  gather.
- **B4** The leaf row's KV becomes the state at position p0 + leaf_depth on a hit, so the
  branch-B overlay must be adoptable. D92's isolation contract allows this, but no device
  path was exercised.
- **B5** No measurement of accept rates, hit rates, expert overlap, gather cost or exchange
  rounds exists. Every number here is synthetic and stated as such.

## Limitations

- L1 Sampled bit-parity with native is not claimed (see above).
- L2 The top_k / top_p branch of the mirrored build_distribution is a surrogate.
- L3 Host KV model is 64-bit digests, not FP8/FP32 kernel math.
- L4 The empirical law check is 4000 rounds with a 0.030 deviation bound; the exactness claim
  itself rests on the rational enumeration, not on that sample.
- L5 Only K = 2, one leaf position, and a 6-token support were enumerated exhaustively.
- L6 No timing, no arrival-based acceptance inference, no extrapolated performance.
- L7 Independent independent reviewer review is mandatory and was **not** performed here; this is preliminary
  work only, with no approval, merge or deploy.

## Falsifiable conditions for 3x or greater

Row-normalized, the mechanism's ceiling is 1 emitted token per target row: emitted <= V and
V = K+1 natively, V = K+2 with a leaf. A 3x row-efficiency claim is therefore
**impossible from this mechanism alone** and must be attributed elsewhere; D92 reached the same
conclusion for the fork. For wall-clock, the falsifiable condition is that the extra row's
marginal cost must be small enough that (E + h) / (V + 1) > 3 * E / V, which for any plausible
E/V near 1 cannot hold. A 3x decode claim would require accepting more than three tokens per
target row, or reducing verification width or expert cost — a different mechanism.

[Local workflow details omitted.]

Applies to DSpine2-drafted sampled rounds, where the proposer exposes a real runner-up
(scan_dspine2, exact_runner_up = true). It does **not** apply to sampled DFly: the host sees
only three per-rank winners and the sampled path never fills them. It does not apply to
deterministic n-gram/MTP drafts, which are OneHot and already covered by D92's token-match
walk. The greedy DFly alternative is a cross-shard best, not the global runner-up, so its
value is bounded by what the three shards expose.

## One smallest next implementation

Add one spare RowPlan::flags bit meaning "leaf bonus row, defer the full-vocab gather", and
make verify_one_row, greedy_commit_count and spec_verify_mode read the chain row count and
the row marks instead of count. Then measure, on one authorized node, the joint distribution
of a_j and rho_j at the frozen leaf position. Until that trace exists the crossover above is
arithmetic, not a finding about this system.

## Blockers and dissent

No blocker stops the host work. The dissent I record against my own result: the leaf is exact
and cheap to reason about, but on every synthetic law tried it loses to one more draft depth
except when the drafter is worse than a coin flip at its own top pick. I would not spend a
device experiment on it before the a_j / rho_j trace exists.
