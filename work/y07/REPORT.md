# Y07 report — DSpine2 greedy tail: predecessor-rank observation + same-shape bundle planner

## Outcome

Delivered a zero-fuzz isolated patch against `reference-v8/kernels` that adds

1. a **read-only observation** of the rank of the previously chosen draft token
   inside the frozen Pass-1 shortlist, recorded only where a real successor
   consumes it, and
2. a **CPU-compilable, source-bound planner** that bundles same-shape speculative
   rows with explicit repair, abstention, exact tie handling and hard limits.

**3x verdict: refuted for the shipped engine at the concurrency target.** With the
existing 16,384-float pinned score staging, the bundle reduces collective *phases*
from 30 to 14 at bs=8, depth 7, R=1 — 2.14x, not 3x, and that is already the
zero-miss best case. A 3x would additionally require raising the pinned staging
(+458,752 B) **and** a measured complete-all-hit(R=1) group rate of at least 0.929.
No timing is claimed anywhere: these are counts.

## Commands

```
g++ -O2 -std=c++20 -Wall -Wextra -o y07_tail_obs y07_tail_obs.cpp
taskset -c 10 ./y07_tail_obs                       # 0 failures, deterministic
g++ -O2 -std=c++20 -Wall -Wextra -Werror -o y07_callsite_check y07_callsite_check.cpp
taskset -c 10 ./y07_callsite_check                 # exit 0
cd scratch/v && patch -p1 --dry-run -F 0 --batch < ../../y07_greedy_tail.patch
```

Run under `ulimit -f 16384`, `ulimit -v 838860`, one job on core 10. Two
consecutive runs produced byte-identical logs.

## Checksums (sha256)

| artifact | sha256 |
|---|---|
| `y07_tail_obs.cpp` | `0bb2bc63eeac29ccab4d8210701a39242784d558241a8e512e6ed17ed5399d5c` |
| `dspine2_greedy_tail.hpp` | `b9c59ec2c8b41db775093de3260e35ed6c304439b77913ce169876a37cb7062a` |
| `y07_callsite_check.cpp` | `f05e1c0b3f02256c1e2e84b4cd2772a934169dfe4ab918352d4d5810b94e8f60` |
| `y07_greedy_tail.patch` | `7f0a8f48509bf7cea196d88b66cecff288c2c143345deca4e2a5892af06648ce` |
| `PLAN.md` | `a0318758c362e281fae4f401922462f2f9de64d9f1bffbb79234fffbebb52c1a` |

The shared input `reference-v8/kernels/runtime/src/dspine2.cpp` is unchanged:
`6484628161e11b5bd3a3a088d5879bcc0aed65bb79b8f83731a9fc933b1e0cab`.
The worktree has no tracked modifications; everything is under `work/y07`.

## Source-bound geometry (verified against the source, not assumed)

`loader.cpp:295-297` declares `tail_gate_proj` as
`tensor(..., kDspine2TailInter=5120, 2*kHidden=10240, bf, axis=1)`, i.e.
row-sharded, so `local_inter = split32_extents(5120)` = **1728 / 1696 / 1696**
(`math.cpp:19`). The header reproduces that and the harness checks it against
the source comment "paired GU_h (35.4 MB)": `2*1728*5120*2 = 35,389,440` B.
`tail_down_proj` is `axis=2`, so `local_cols` is the same split.
`tail_gu_e_cache` is `[129280, 2*local_inter]` bf16 = 852 MiB on rank 0.

## What the observation records

Per (mode, batch size, depth): a rank histogram over 8 buckets (rank 0, 1, 2, 3,
4-7, 8-63, 64+, unavailable), the count of **active successors**, the count of
**stopped** observations, **unavailable** observations, the number of **groups**
(draft calls that reached that depth with at least one consuming successor), and
the number of **complete all-hit groups** for R = 1, 2, 4.

Three deliberate choices:

- **Depth 0 is excluded and counted separately as `warmup_excluded`.** The slot-0
  token is the Pass-1 argmax, so its Pass-1 rank is 0 *by construction*. Counting
  it would inflate every all-hit rate. This is the "false warmup count" the task
  names, and it is a hard exclusion, not a filter.
- **Rank is never the array position.** `dspine2_merge_topk(..., ordered=false)`
  leaves the row unsorted (dspine2.cpp:624-812). Rank is recomputed exactly as
  `#{i : v_i > v* or (v_i == v* and id_i < id*)}` over valid entries, which is the
  order `dspine2_select_token` uses for greedy ties.
- **All-hit groups are counted jointly, never as p^bs.** The iid control below
  shows why.

No token id is stored or emitted, there is no per-token file I/O, and there is no
new synchronization: the observation reads `dspine2_merged_ids_pin` /
`dspine2_merged_vals_pin`, which the pre-loop allgather already synchronised and
which the tail loop never rewrites.

## The planner

`build_plan` takes only the frozen Pass-1 shortlist and the batch shape, so it is
causal. Depth 1 gets the exact slot-0 winner; depth >= 2 gets the top-P slots of
row (b, depth-1) in exact (val desc, id asc) order. It emits **slot indices**, not
token ids. Abstention reasons are explicit: `kPlanAbstainP`, `kPlanBadArgs`,
`kPlanBadShape` (a row cannot supply P exact slots, or a duplicated id makes
adoption ambiguous), `kPlanOverCapacity`. `adopt()` classifies every speculative
row as hit, miss or **unused** — a row whose sequence stopped early is
over-provisioned by the frozen plan, not a miss, because the plan cannot know a
cum-prob stop in advance.

## Exactness

- The patch is `#ifdef HM_DSPINE2_GREEDY_TAIL_OBS`. **Off by default**: with the
  macro undefined the guarded block does not exist, `Engine` is untouched, and no
  code path changes. Trials and the old default are preserved.
- Ten `static_assert`s bind every mirrored constant to the engine's own at the
  include site, so the header cannot drift.
- The bundle keeps every GEMM launch at **M <= 16**. `dense.hip:287,690` and
  `runtime_internal.hpp` (`ProjectionSlice`, "BF16 changes from row dots to WMMA at
  17") make M >= 17 a different reduction order, so batching the down projection
  past 16 rows would change bits. The score kernel is safe to batch: it is a
  per-candidate wave dot whose bits do not depend on the launch geometry.
- No arithmetic is added to the inference path. The observation is integer/exact;
  the planner's comparisons use the same float equality the engine uses.

## Counts (phases, launches, bytes, FLOPs) — counts, not time

Rank 0, depth 7 tail steps, R=1, zero misses:

| bs | baseline phases | plan phases | ratio | 3x budget |
|---|---|---|---|---|
| 1 | 23 | 6 | 3.83 | +1.67 phases, possible |
| 2 | 23 | 6 | 3.83 | +1.67 phases, possible |
| 4 | 30 | 9 | 3.33 | +1.00 phase, possible |
| 8 | 30 | 14 | 2.14 | **-4.00, impossible** |
| 16 | 37 | 23 | 1.61 | **-10.67, impossible** |

At bs=8 the baseline and the plan carry **identical** payload and FLOPs
(down 1,146,880 B, score 229,376 B, `tail_gu_e_cache` 387,072 B, head weights
196,116,480 B, 990,904,320 down FLOPs, 196,116,480 score FLOPs). R=1 costs no
extra compute; the win is purely structural. GEMM launches drop 7 -> 4 and score
collectives 7 -> 4, but the 16,384-float pinned staging
(`kDspine2MaxScores`, `runtime_internal.hpp:90,95`) forces
`ceil(rows/16)` score collectives, so a 56-row bundle cannot use one collective.

**Conditional 3x.** Raising the pinned score staging to `kDspine2MaxP1` = 131,072
floats (+458,752 B pinned) gives 9 phases at bs=8, i.e. 3.33x at zero misses. Each
repair costs 2 phases, so a 3x still needs at most 0.50 repairs over 7 depths: a
complete all-hit(R=1) group rate of at least **0.929**. That is the falsifiable
condition, and the rank histogram is exactly the measurement that decides it.

## Negative controls (all pass)

1. **Mutated causal ordering.** Reading the *successor* row (b, j+1) instead of the
   row (b, j) that produced the token disagrees with the independent oracle on
   every case; the causal row agrees on every case.
2. **Bad ranks and bad stops.** A token absent from the frozen row is counted
   `unavailable`, never given a rank. An empty active mask yields zero successors
   and no group. A wrong stopping decision (target_k forced to 1) removes every
   successor and is detectable against the oracle. `bs=0`, `bs>16`, `depth>=8` and
   `k_cand>1024` are all rejected.
3. **Differing per-session hits.** Two arms with identical marginals (36 top-1 hits
   over 48 active successors) give **4** versus **0** complete all-hit groups. The
   iid product predicts 0.1001 for both. iid is wrong in both directions.
4. **Duplicated ids** make the rank unavailable and make the planner abstain with
   `kPlanBadShape` rather than guess.
5. **Ties.** Equal Pass-1 values break by ascending id, matching
   `dspine2_select_token`.

## Dissent against the Y04 cost model

`cycle/y04/y04_tail_plan.cpp` models the bundled score reduction as **one**
collective regardless of row count (`Fabric::score`). The pinned host staging
`dspine2_step_scores_pin` is `kDspine2ScoresBytes` = 16,384 floats, so a bundle
larger than 16 rows needs `ceil(rows/16)` score collectives or a new allocation.
Y04's round saving is therefore optimistic by that factor at the concurrency
target. This does not change Y04's correctness work; it changes its cost claim.

## First failure (preserved)

The first harness run failed three checks: the two iid arms produced the same
all-hit count (my generator left depth 1 all-hit in both arms, so the arms were
not actually different), and the adoption check compared rows for sequences that
had already stopped. Both were real defects in the *test*, not the header. Fixed
by giving the arms explicit per-depth miss schedules with equal marginals, and by
adding `needed_mask` to `adopt()` so over-provisioned rows are `unused` rather
than `misses`. The second defect is a genuine planner property worth keeping: the
frozen plan over-provisions rows for sequences that stop early (7 of 11
speculative rows in the control trial).

## Limitations and what is *not* established

- **The real rank distribution is unknown.** The generator produces tail *outcomes*
  with a controlled Pass-1 rank. It does not model `h_corr`, the drafter, the
  weights or any real token distribution, and it cannot predict the real
  histogram. Only hardware can. Every number in the counts table is conditional on
  (bs, depth, R, miss count).
- **No timing, no tok/s, no speed.** Phases are not milliseconds. No phase
  fraction was measured or assumed.
- **The patched `dspine2.cpp` was not compiled.** No HIP build is permitted.
  `y07_callsite_check.cpp` compiles the added guarded block and both call sites
  verbatim against stub declarations of the engine constants and types, with
  `-Wall -Wextra -Werror`, and runs it; that proves the added lines parse,
  type-check and behave, but it is not a build of the engine.
- **Per-rank wire bytes are not modelled.** Only payload bytes and phases are
  counted; the transport's internal tile plan was not modelled.
- The hybrid suffix exchange is counted as one phase in both arms; it is absent
  when suffix extension is disabled. It cancels in every ratio.
- Greedy and sampled are separated by a mode index, but only the greedy arm is
  exercised for planning. In sampled mode the chosen token is a draw, so its
  Pass-1 rank means something different and the planner must not be used.
- Independent paired review under `review policy` has not happened. I
  requested no reviewers. Nothing here is approved.

[Local workflow details omitted.]

The observation and the planner are architecture-independent host code: they read
a frozen shortlist and count ranks. Only the cost constants are family-specific,
and they are `static_assert`-bound at the include site. The 16-row row-dot limit
and the 16,384-float staging cap are this engine's, so the 3x refutation is
specific to `reference-v8`. A family with a larger staging buffer or a row-dot
path that survives larger M would move the break-even, not the method.

## One smallest next implementation

Enlarge `dspine2_step_scores_pin` from `kDspine2MaxScores` to `kDspine2MaxP1`
floats (16,384 -> 131,072, +458,752 B pinned) and re-run the phase count. That is
the single change that moves bs=8 from 2.14x to 3.33x in phases, and it is
measurable without any new kernel. Only after that is the measured all-hit rate
worth collecting on hardware.

## Retention and fallback

The accumulator is one file-scope `RankObs` inside the guard (17.4 KB, no
allocation, no destructor-order dependency). With the macro off nothing exists.
An abstaining plan returns a non-zero reason and `count_plan` returns zeros, so
the caller keeps the existing serial path unchanged.

## Artifacts (relative to `work/y07/`)

- `PLAN.md` — plan written before implementation
- `dspine2_greedy_tail.hpp` — the header the patch installs; the harness compiles this exact file
- `y07_greedy_tail.patch` — zero-fuzz patch against `reference-v8/kernels`
- `y07_tail_obs.cpp` — oracle, observation, planner, negative controls, counts
- `y07_callsite_check.cpp` — syntax/type check of the added guarded block and call sites
- `logs/run5.log` — final deterministic run, 0 failures
- `scratch/{a,b,v}/` — pristine, patched and re-applied trees used for the zero-fuzz verification
