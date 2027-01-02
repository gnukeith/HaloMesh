# Q01 concurrency lead - PLAN

Scope: work/q01 only. Read-only inputs: review/cycle/{b03,d76,upstream} and
review/reference-v8/kernels. CPU core 12, one job, <=450 MiB, <=100 MiB scratch.
No devices, no network, no Cargo, no HIP build, no deployment, no approval.

## 1. Current full path and cost (from source, not assumption)

Decode step, per layer, per rank, v8 (`runtime/src/forward.cpp:1500-1631`):

1. `prompt_partition` (runtime_internal.hpp:1921). If a step holds more than one
   run and any of them is a prefill (`kind == 1`), the step is **ordered**:
   `prompt_tile_end` splits it into tiles and `target_layers` runs each tile
   through all 40 layers before the next tile starts (forward.cpp:2186-2199).
   A decode tile therefore waits for the whole prefill tile.
2. Otherwise one batch, layers 0..39. `do_ffn` picks one path per step:
   `slice.original >= grouped_min(65)` -> grouped, chunks of `kMoeGroupedMaxRows`
   (4096); else dedup, chunks of `kDedupChunkRows` (64); `tile.original == 1` -> m1.
3. Both the grouped and the dedup path bucket **all** rows of the dispatch by
   expert id, so each distinct expert is staged once per dispatch
   (`hip/linear.hip` `build_schedule`, `grouped_schedule`). This is B03's finding
   and I re-derive it here from the kernels, not from B03.
4. Weight bytes dominate decode. Per rank, one routed bundle is
   3 * mxfp4(768,5120) = 6,266,880 B and the shared FP8 bundle is
   3 * fp8(768,5120) = 11,808,000 B. 8 sessions x top-6 over 384 experts gives
   ~44 distinct experts per layer, i.e. ~276 MB routed + 11.8 MB shared per
   layer per rank, ~11.5 GB per step per rank. Reads/token = D(R)/R where D is
   the distinct-expert count of an R-row dispatch.

## 2. Work to remove

The hypothesis under test: let independent step cohorts rendezvous at the same
expert tile across staggered steps, and release per-row outputs as soon as they
are legal, instead of waiting for unrelated sessions.

Two separate claims, tested separately:

* **C1 (rendezvous).** A later cohort's rows join an already staged (layer,
  expert) tile without a new weight read.
* **C2 (per-row release).** A row leaves the MoE stage as soon as its own six
  routed plus one shared contribution is complete, so a decode cohort is not
  blocked by a prefill cohort.

## 3. Assumptions

* A1. A session contributes at most `1 + kMaxDraftBlock` rows per layer visit
  and is at exactly one layer at a time. Source: `kMaxDraftBlock = 8`,
  `kMrFfnMaxRunRows = 9`, one `Run` per slot per step.
* A2. A staged expert tile survives only while the bytes streamed since it was
  staged stay below a residency capacity C_res. C_res is a **parameter**, not a
  measured number; no device is available, so I report the C_res each mechanism
  *requires* instead of claiming a hardware value.
* A3. Cost is attributed by weight bytes read. Everything is reported as a
  **ratio against v8** so the unknown sustained bandwidth cancels. No absolute
  tok/s is claimed anywhere.

## 4. Conditional end-to-end opportunity

If C1 holds, a decode cohort's per-layer expert reads vanish while a prefill
cohort is resident, which is ~10% of the mixed step's MoE bytes. If C2 holds, a
decode cohort stops waiting for a prefill tile, which is the difference between
one token per prefill tile and one token per decode step. The two are mutually
exclusive for the same row: joining a tile means waiting for that tile.

## 5. Counterargument I expect to win

Reads per layer visit are `sum_e ceil(c_e / T)`. `ceil` is subadditive and
`|union| <= sum of sizes`, so splitting one dispatch into two can only add
reads. A session cannot be at two layers at once (A1), so staggering cannot put
more rows at a layer than v8 already puts there. C1 should therefore be
dominated on reads, and should require an impossible residency capacity. C2
should still be a real win, because v8's ordered path really does serialise a
mixed step.

## 6. Minimal disproof

* For C1: an exhaustive partition check on small row sets plus a randomised
  check on large ones, asserting `reads(partition) >= reads(single)` always,
  and the C_res needed for a single join.
* For C2: a discrete-event model of the ordered path versus independent
  cohorts on a mixed step, reported as ratios.

## 7. Exactness

Source-derived contract, to be checked bit-for-bit in an FP32/BF16 emulator:

* Cross-expert reduction, both paths: `sum = 0; for e in ascending expert id:
  sum += expand(bf16(routed)); store(sum + expand(bf16(shared)))`
  (`dedup_reduce`, `grouped_tile<First,Shared,...>`).
* Per (row, expert) contribution is invariant to tile assignment inside a path:
  the K accumulation order is ascending and fixed, `group_product` and
  `dot_mxfp4_loaded` use the identical `((p0+p1)+(p2+p3))` tree, and each
  output element has exactly one accumulator.
* Paths are **not** interchangeable: `hm_moe_persistent_fast` is documented to
  reassociate FP32 projection sums, and grouped uses a different lane tree from
  dedup. So a planner may regroup inside a path and must never move a row
  between paths.
* v8 already pads launches to hold a tile boundary
  (`ProjectionSlice::launch`); the planner inherits that rule.

## 8. Independent validation

Mutant controls that must fail: wrong reduction order, aliased expert, dropped
slot, a cancelled session's row leaking into a dispatch, and a row moved across
paths. Read-only reviewers run their own blind test; I do not self-approve.

## 9. Future isolated hardware protocol

On a dev machine with a GPU: (a) measure the real C_res by staging one expert
bundle and re-reading it after N bytes of other traffic, N swept; (b) time one
mixed step under the ordered path and under two lanes. Nothing here is a
measurement.

## 10. Retention and fallback

If C1 is dominated, keep the planner and the falsifier, drop the rendezvous
rule, and hand the coordinator the lever that survives. Fallback experiment:
if the control plane never puts a prefill slot and a decode slot in one step,
the ordered stall does not exist and C2's benefit is zero; that is a one-line
check in the control plane and it is listed as a dependency.
