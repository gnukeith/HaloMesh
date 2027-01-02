# X02 REPORT — cross-round head pipeline

Role: Breakthrough X02, fundamental decode, CPU 1. Own lane `work/x02`. No sign-off, no merge,
no deploy, no approvals. Independent review still required.

## 1. Result

**The joint target/drafter head sweep is impossible, and the two head passes per round cannot be
fused for a single session.** A 2-cycle in the data-dependency graph makes every drafter readout
row ordered against every target verify row of the same session, at every round offset
(0 of 36 pairs incomparable, [8]). Cross-session fusion exists but is throughput-neutral:
phase-staggering gives 2/S passes per round, identical to lockstep.

**What does work** is that the drafter's full head pass is only a *ranking* pass, and the target's
previous sweep — including its rejected lanes — already produced a ranking. Replacing the
drafter's full pass with a candidate gather over an inherited id set removes **92.9–97.6 %** of
the drafter's head bytes at 1/2/4/8 sessions ([6]). The break-even is a coverage of
**0.9665–0.9911** per draft depth ([7b]). That coverage is **unmeasured** and decides the idea.

**This is not a 3x lever and cannot be one.** Removing one of two head passes yields at most
`1/(1-h/2)` where `h` is the head pair's share of a round; `h <= 1`, so the ceiling is 2x, and
`h = 1` is impossible. Against the derived byte split the realistic ceiling is
**1.01x–1.14x**, and at most 1.24x in a degenerate routing case (section 7).

## 2. Artifacts, command, checksums

Relative to `work/x02/`:

| file | sha256 |
|---|---|
| `x02_head_pipeline.cpp` | `3065fcceae14e0eb2508a573a286320432ad641557fe3052fa8a54cddd2ea9d7` |
| `x02` (binary) | `be7b2ecfbb38e8f297860313297986472fa674b04dc38b144fe9633b97464d78` |
| `run.log` | `0d73082726eb207d90426eaec2af7bfa63e3d6189c51a8191cc91045feaf8663` |

```sh
g++ -O2 -std=c++17 -ffp-contract=off -fno-fast-math -Wall -o x02 x02_head_pipeline.cpp
(ulimit -f 16384; ulimit -v 460800; taskset -c 1 ./x02) > run.log
```

Host only. No HIP, no Cargo, no weights, no network, no listeners, one job, core 1.

## 3. What the source actually says

Cost model for one head launch of `m` rows, read from the dispatch
(`dense.hip:685-742`, `packed.hpp:256-268`):

* `m <= 16` -> `launch_rows` / `dense_rows`, FMA row dots. **1 pass.**
* `17 <= m < 128` -> `persistent_cols` returns 0 (`m < 128`), so `prefill<Rows,Cols>` with
  `Rows` 64 or 128 and a grid of `(n/Cols, 1)`. **1 pass.**
* `m >= 128` -> `persistent_prefill`, M-tiles of 128. **ceil(m/128) passes.**

So `passes(m) = max(1, ceil(m/128))`. `HM_TARGET_WGPS` only picks `Cols` 64 vs 128 and never
changes the M-tile, so the pass count does not depend on it.

All three drafters read the **target's own head matrix**:

* DSpark / native MTP: `spec.cpp:540`
* DSpine2 pass-1 top-1024: `dspine2.cpp:1751`
* DFly2 noise-row shortlist: `spec.cpp:864` (`const auto &head = e.w.head;`)

Head bytes per pass: `head_rows * kHidden * 2`. With `head_rows` bounded by
`kSpecQMaxHeadRows = 43104` and `kHidden = 5120`, that is **441,384,960 B per rank (420.9 MiB),
1.233 GiB cluster-wide**. The head is not FP8: no scale argument is passed to
`linear_bf16_to_f32` for `e.w.head`. If the loader selects the zip3 view the byte figure
changes; the pass count does not.

## 4. Which head rows are simultaneously knowable

| case | verdict | evidence |
|---|---|---|
| same session, drafter row vs target row | **never** | 2-cycle, [8]: 0 of 36 pairs incomparable |
| same session, rejected lanes | **knowable, already paid** | rows past the first rejection sit in the same M-tile as the used rows, so their logits cost no extra weight pass |
| different sessions | knowable only with a phase offset | independent, but offsetting halves rounds/step, so passes/round is unchanged ([8]) |
| native MTP (DSpark) | readout needs its own sweep today | `spec.cpp:540`; the Markov term is a *different* matrix (`markov_head`, 256-dim) and cannot share a pass |
| DSpine2 readouts | already sparse after pass-1 | `dspine2_gather_head_rows` reads only candidate rows; the full pass exists only to build the candidate list |
| DFly2 | already sparse per depth | `ops::dense_rows(head, ..., ids, k)` per depth; one full pass over noise rows to build the shortlist |

**Witness for the impossibility.** Edges, from source: `spec.cpp:540` writes the drafter logits,
argmax writes `s.pending_drafts`, and `forward.cpp:3130` copies those into
`plan.rows[].token_id`, which is the embedding input of the target verify row -> `D(r) -> T(r)`.
The target head emits the token that seeds the next drafter row
(`spec.cpp:1134` `requests[i] = {w.seq, w.seq->offer.anchor}`) -> `T(r) -> D(r+1)`. Transitive
closure over 6 rounds: every `(D(r), T(s))` pair is comparable, so no launch can hold one of each.

**Alternate real benchmark, since the joint sweep is impossible:** the two measurable
sub-mechanisms below, both executable on this host with no GPU.

## 5. Formation A — depth-major head order with a frontier stop

v8 orders head rows slot-major (`HeadRows::build`) and tiles with `head_chunk`, which balances to
`ceil(total/chunks)` at `cap = 256`. Two consequences: a tile boundary does not align with the
acceptance frontier, and the tile size can exceed 128 rows and cost two passes.

Depth-major ordering (all slots' depth 0, then all slots' depth 1, ...) plus a frontier stop never
costs more passes and usually far fewer. From [5], passes per round:

| S | K | rows | v8 eager | v8 lazy | depth-major | saved |
|---|---|---|---|---|---|---|
| 1 | 8 | 9 | 1 | 1 | 1 | 0 |
| 2 | 64 | 130 | 2 | 2 | 1 | 1 |
| 4 | 64 | 260 | 4 | 4 | 1 | 3 |
| 8 | 16 | 136 | 2 | 2 | 1 | 1 |
| 8 | 64 | 520 | 6 | 6 | 1 | 5 |

At S=8, K=8 (72 rows) there is nothing to save: one M-tile already covers every row. The win
appears only in the long-draft regime (`kSpecMaxDrafts = 512`, suffix hits). Note `v8 lazy ==
v8 eager` in every row: with slot-major order, every chunk holds a row some slot still needs, so
per-row laziness cannot help. **That is the mechanism behind A03's extra-sweep finding, and
depth-major ordering is the fix; this is not a repeat of A03's per-row lazy test.**

Arithmetic safety: reordering rows inside a row-dot launch is bit-identical ([2] PASS), because
`dense_rows` derives its reduction rotation from the *head row index* only
(`dense.hip:118` `shift = (row*8) % groups`), never from the batch row index. Crossing the
16/17 boundary is not bit-identical ([2] control). Formation A therefore pins the launch to the
original path class, padding to 17 rows when the original was WMMA; `passes(17) = passes(m<=16) = 1`,
so pinning is free. The `path` column in [5] reports where pinning is required.

## 6. Pipeline B — cross-round candidate inheritance

Round r's target sweep produces logits for every verify row, used and rejected alike. Take the
top-C ids per row, union them, and use that id set as the candidate list for round r+1's drafter
readout, which becomes `ops::dense_rows(head, x, rows, out, HM_FP32, ids, k)` instead of a full
sweep. From [6], per rank per round:

| S | drafter rows | v8 passes | v8 MiB | gather MiB | tiled-to-16 MiB | eliminated |
|---|---|---|---|---|---|---|
| 1 | 5 | 1 | 420.9 | 10.0 | 10.0 | 97.6 % |
| 2 | 10 | 1 | 420.9 | 10.0 | 10.0 | 97.6 % |
| 4 | 20 | 1 | 420.9 | 10.0 | 20.0 | 95.2 % |
| 8 | 40 | 1 | 420.9 | 10.0 | 30.0 | 92.9 % |

A mixed greedy/sampled batch pays **two** drafter passes per round for DSpine2 and DFly2, because
`run_drafts_budgeted` splits the batch by class (`spec.cpp:1433-1447`, `1500-1519`). DSpark does
not split. So the elimination is 1–2 passes per round.

**Exactness of the replacement.** The gather is bit-identical to a full sweep **only while both
sides use the row-dot kernel** ([3]: m=8 PASS, m=20 control correctly differs). So a drafter
readout at `m >= 17` changes its own proposal bits. That is a proposal change, not an output
change: [4] shows the emitted greedy stream is identical for a perfect proposal, a random proposal
and an inherited-candidate proposal, and the broken-verifier control correctly differs. For
sampled decoding the output *distribution* is preserved by the residual scheme but a fixed-seed
realization will change. That is a reproducibility break for seeded sampled tests and must be
declared, not hidden.

**Break-even.** The saved pass is worth `head_share` of a round; a lost accepted token costs a
whole round. Solving `L(a)/L(a*c) - 1 = head_share` at K=8, `head_share = 0.033` ([7b]):

| drafter accuracy a | accepted length L(a) | minimum coverage c |
|---|---|---|
| 0.50 | 1.996 | 0.9665 |
| 0.70 | 3.199 | 0.9832 |
| 0.85 | 5.123 | 0.9889 |
| 0.95 | 7.395 | 0.9911 |

The better the drafter, the less coverage slack there is. [7] shows how fast coverage collapses
with drafter divergence on a synthetic pair: at `sigma = 1.0`, C=64 gives 0.630 and C=1024 gives
0.940. **The real `sigma` and the real coverage are unknown. That single measurement decides
this idea.**

## 7. Largest credible full-cycle role

Bytes only. No phase fraction is measured anywhere in the allowed inputs
(`PERF_LEDGER.md`: "zero target runs"), so no time share is claimed.

One head pass is 1.233 GiB = 1.324 GB cluster-wide (decimal GB used throughout this table).
The rest of a round is not measurable from source alone, but the routed-expert read is a hard
lower bound: 384 experts x 3 x 5120 x 2304 params at MXFP4 0.5 B/param = 17.69 MB per expert per
layer, 40 layers, and a round must read the experts it routes to. Expected distinct experts per
layer for R rows is `384(1-(1-6/384)^R)`.

| shape | R | MoE read (expected) | head pair | drafter head share | speedup if removed |
|---|---|---|---|---|---|
| S=1, K=1 | 2 | 8.42 GB | 2.648 GB | 12.0 % | 1.136x |
| S=1, K=8 | 9 | 35.87 GB | 2.648 GB | 3.44 % | 1.036x |
| S=2, K=4 | 10 | 39.60 GB | 2.648 GB | 3.13 % | 1.032x |
| S=8, K=1 | 16 | 60.50 GB | 2.648 GB | 2.10 % | 1.021x |
| S=8, K=8 | 72 | 184.30 GB | 2.648 GB | 0.71 % | 1.007x |

Degenerate bound, every row routing to the same six experts at R=9: MoE 4.25 GB, drafter head
share 19.2 %, speedup 1.238x.

Excluded from the denominator: attention projections, the shared expert, the drafter backbone,
KV and index reads, RDMA and launch overhead — all of which make the denominator *larger*, so
these shares are **upper bounds**. If the round is partly latency-bound the time share is smaller
still, because the head pass's own duration is fixed at `1.233 GiB / effective BW`.

**So the largest credible role is ~0.7–12 % of a round's weight bytes, largest at low row counts
(solo, few drafts) and smallest at high concurrency.** This is an incremental lever. It is not
a route to 100 tok/s solo or 40 tok/s per session at 8 sessions. The `head_share = 0.033` used
in [7b] is the S=1, K=8 row of this table.

## 8. Falsifiable conditions for 3x

`speedup = 1/(1 - h/2)` where `h` is the head pair's share of a round, because only the
drafter's pass is removable. `3x` requires `h = 4/3 > 1`. **Impossible for any byte split.**
Even `h = 1` gives 2x. With the derived split the ceiling is **1.01x–1.14x**, or 1.24x in the
degenerate routing case. The conditions that would have to hold for this mechanism to matter at
all:

1. Coverage of the drafter argmax by the inherited set >= 0.9665–0.9911 per depth. **Unmeasured.**
2. The head pass streams at the same effective bandwidth as the rest of the round. **Unmeasured.**
3. DSpine2 or DFly2 in a mixed greedy/sampled batch, which doubles the removable passes.

If (1) fails, the mechanism is a net loss and must not be enabled.

## 9. Pipeline risks

* **Buffer aliasing.** Drafter and target share `e.x_norm` and `e.index_logits`
  (`forward.cpp:3321`: "Drafting reuses x_norm and logits. Consume every target row first.").
  A gather readout must write to a region the target's logits do not occupy.
* **Stale candidates.** A session rejecting at depth 0 inherits a set built from a rejected lane.
  The set is still causal and the output is still exact, but coverage for that session drops.
* **Sparse q.** The lossless sampled path needs q over the candidate support
  (`pending_q_sparse`, `spec_verify_mode`). Switching to a sparse q must not silently change
  `SpecVerifyMode`; a `Missing` verdict must stay an error.
* **Seeded sampled reproducibility.** A drafter proposal change alters fixed-seed sampled
  realizations while preserving the distribution.
* **Budgets.** `kIndexLogitsBytes` (128 MiB), `kSpecBatchRows` (576) and the
  `kSpecQMaxHeadRows` slab bound the candidate set. A 1024-id gather for 40 rows is 160 KB of
  output and 10 MiB of weight per rank; fine, but the cap must be enforced, not assumed.
* **No silent fallback.** If coverage is inadequate the drafter must run its full sweep and say
  so. Choosing between them without emitting the choice violates the no-silent-fallback rule.

## 10. Shared generalizations

1. **`passes(m) = max(1, ceil(m/128))` is a global rule for every BF16 projection**, not just
   the head. Any batching change anywhere in the engine can be costed with it.
2. **The 16/17 boundary is a global bit-exactness constraint.** Any row-count change can silently
   flip a kernel path and move bits. `ProjectionSlice::launch` exists for this and should be
   applied uniformly, not only where a bug has already been found.
3. **Depth-major ordering with a frontier stop generalizes to the whole per-token stack.** The
   rejected-lane waste that dominates a round is in the *backbone*, not the head: at S=1, K=8,
   a round reads 35.9 GB of experts to serve 9 rows of which maybe 4–5 survive. Chunking the
   backbone depth-major with a lazy head is the real 3x candidate. Out of this lane; flagged.
4. **The 2-cycle generalizes to every drafter whose proposal feeds the target's input and whose
   input is the target's output** — DSpark, DSpine2, DFly2, and any EAGLE/Medusa-style head.
   No scheduling trick fuses them.

## 11. Limitations and what is unverified

* The head arithmetic is a **host model** of the dispatch and reduction order, not GPU bits. It
  reproduces exactly the thing that decides bit-equality (path selection and per-element order);
  it does not reproduce hardware rounding.
* Reduced shapes (`k=2048`, 1024 head rows) for the differential; **real constants** for all
  byte accounting.
* The acceptance profile in [5] is synthetic and labelled as such. No real acceptance data was
  available.
* Coverage [7] is synthetic. It shows sensitivity, not the real number.
* No GPU, no weights, no timing. **No speed claim is made anywhere in this report.**
* Evidence level: L1 (math) for the pass model and the 2-cycle; L2 (host simulation) for the
  formation and coverage numbers. Nothing here is L3 or above.

## 12. Smallest next implementation

In `spec.cpp`, add one `candidate_ids` buffer and one branch: when an inherited set is present,
replace the full sweep in `dspark_draft_batch` (`:540`) and `dspine2_draft_batch`
(`dspine2.cpp:1751`) with `ops::dense_rows(head, x, rows, out, HM_FP32, ids, k)`; populate the
set in `HeadProjection::prepare` from the previous step's rows including rejected lanes. Then,
on a target node with real weights, measure in this order: (a) coverage of the drafter argmax at
C = 64/256/1024/4096, (b) mean accepted length before/after, (c) round time before/after.
Coverage below 0.9665 kills it. Do not enable by default before (a).

[Local workflow details omitted.]

The mechanism — inherit a candidate ranking from a sweep that was already paid for — applies
wherever a drafter shares the target's output head. That is true of all three drafters here and
of any head-sharing speculative stack. The impossibility result applies to the same set. The
pass-count rule and the 16/17 constraint apply to any BF16 GEMM in the engine.

## 14. Cost of failure

One coverage miss costs one accepted token, i.e. one extra round at ~38 GB of traffic, to save
1.324 GB. The trade is 29:1 against a miss. That ratio is why the coverage threshold is 0.97+ and
why this must be measured before it is built.

## 15. Not done, deliberately

[Local workflow details omitted.]
The worktree source is unchanged; everything is under `work/x02/`.
