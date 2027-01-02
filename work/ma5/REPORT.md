# ma5 · Source-derived counterfactual for deeper-speculation deterioration at S8

**Disposition · L1/L2 only.** Counts and exact linear algebra, no seconds anywhere. No engine patch,
no approval, no speed claim, no hardware, no model, no service. Original B8/wave8 and v8 are distinct
stacks; nothing here is a cross-patch timing inference.

## Decision this serves

Which measurement to run first when deeper speculation at eight sessions appears to get worse, and
which of six mechanisms (expert reads, verification widening, synchronization, proposal expense,
unused rows, rollback) could pay for it. The answer is a measurement order, not a patch.

## Exposure first (paths relative to reference-v8/kernels unless noted)

1. Grants. `engine.cpp:1685-1725` `batch_draft_counts` -> `spec.cpp:1096` `allocate_drafts` with budget
   `kSpecBatchRows - prefill - decodes` = 576 - 8 = **568** at S8; per-slot limit from
   `runtime_internal.hpp:657` `draft_cap` with defaults `spec_max_active=3`, `spec_multi_k=2`
   (`runtime_internal.hpp:1520`). Verify rows per slot = `1 + granted` (`engine.cpp:1724`;
   `spec.cpp:202` `spec_verify_plan` rows = min(K+1, 513, ctx, out)).
2. Slice. `forward.cpp:1869` `prompt_shape(e, base, n, {batch.count, base-batch.start})`; for decode rows
   `prompt_slice` is empty, so with `e.pipe` and R <= 4096 the slice is `{plan.rows.size(), base}`
   (`runtime_internal.hpp:1904`). **The grouped decision therefore uses the step row count, not the
   rows a span actually launches.**
3. Dispatch. `forward.cpp:1530` `if (slice.original >= e.grouped_min)` -> grouped, chunked at
   `kMoeGroupedMaxRows`; else `slice.tile(r0, kDedupChunkRows=64)` dedup tiles, and a tile with
   `original == 1` falls to the M1 persistent path (`forward.cpp:1578-1600`). `grouped_min` default
   **65** (`runtime_internal.hpp:1521`); `HALOMESH_MOE_GROUPED_MIN_M` accepts [17, kMoeGroupedMaxRows]
   (`engine.cpp:1171`), so the threshold is movable **without any code change**.
4. Geometry. `hip/grouped.hpp` `expert_rows(m,384)` = 16 for m<=1024, 32 for m<2048, else 64;
   `tile_limit`, `tile_capacity`, `valid_span`, `schedule_bytes`. Compiled unmodified on the host and
   used as the authority (`probe.txt`); the model's transcription is asserted against it.
5. Streams. Grouped tiles = `ceil(count_e / expert_rows(m))` and the shared stage tiles **64 rows**
   (`linear.hip` `dim3 grid(cols, Shared ? (p.m+Rows-1)/Rows : tile_limit(...))` with
   `if constexpr (Shared) launch<64>()`). Dedup stages each distinct expert once and the shared bundle
   once per <=64-row tile (`launch_dedup` with `allow_split=false`, which is what `do_ffn` passes).
   M1 streams 6 routed + 1 shared per row.
6. Byte model from q01 (`q01_planner.hpp:40-52`): routed bundle 6,266,880 B, shared bundle
   11,808,000 B, 40 layers, rank-local shards.
7. Cross-stack check: reference-wave8 has the same default `grouped_min = 65`
   (`runtime_internal.hpp:1513`) and the same `slice.original >= e.grouped_min` rule
   (`forward.cpp:1465`). The archived wave8 numbers therefore share this dispatch geometry; they are
   still a different stack and are not used for any timing inference here.

## Exact dispatch choices at 63/64/65 (shipped defaults, matched routes)

| R | family | launches | template (M,Size,Limit) | tile rows | routed streams | shared streams | MiB/layer |
|---|---|---|---|---|---|---|---|
| 63 | dedup | 1 | (3,64,64) | - | 237 | 1 | 1427.7 |
| 64 | dedup | 1 | (3,64,64) | - | 238 | 1 | 1433.7 |
| 65 | grouped | 1 | - | 16 | 241 | 2 | 1462.9 |

* **The one unavoidable byte step at R=65 is the shared stream, +1 per layer**, i.e.
  +11,808,000 B/layer and **+472,320,000 B per step per rank**. It is `ceil(R/64)` in *every* family:
  grouped stages the shared bundle in 64-row tiles, and the counterfactual `grouped_min=66` at R=65
  gives dedup(64) + M1(1) = **2 shared streams as well**. Raising `grouped_min` does not remove it.
* The grouped switch itself changes the **routed** geometry only: tiles become
  `ceil(count_e/16)` instead of one staged list per distinct expert. Under dispersed routing the two
  are equal (R=64 -> R=65 costs +2.04% MoE bytes); under concentrated routing the switch costs
  **4.28x** (6 distinct experts -> 30 tiles). Route concentration, not the family switch, is the
  large read lever.
* R=63 -> R=64 stays in the same family and template and adds **no** shared stream.

## Ragged S8

Under shipped defaults at S8 (`active=8 > spec_max_active=3`) the learned `draft_cap` is **0**, so a
default S8 step is plain decode with R=8. The suffix path is different: `draft_cap` returns 16 per slot
when `active > max_active`, so long suffix matches can reach R >= 65 with no config change:

| target R | suffix matches per slot | granted | family |
|---|---|---|---|
| 63 | (16,16,16,7,0,0,0,0) | same | dedup |
| 64 | (16,16,16,8,0,0,0,0) | same | dedup |
| 65 | (16,16,16,8,1,0,0,0) | same | grouped |

One draft row on one session moves the whole eight-session step across the threshold. With a raised
config (`spec_max_active>=8`, `multi_k=8`, high EMA) the learned cap is 8 per slot, i.e. R up to 72;
whether the DSpine2 16-row hybrid envelope binds at S8 is a107's L2 finding and is not re-derived here.
DSpark alone caps at 5 per slot (R <= 48) and can never reach the grouped family.

## The six mechanisms, separated

Exposure per step (counts only): routed bundle streams x40 layers, shared bundle streams x40 layers,
verify rows R, draft rows K, rolled-back rows U = R - C, draft network phases, and a constant.
"Unused rows" is not an additive term: it is the denominator of exposure **per committed token**.
Rollback is the additive cost of discarding state. Per-slot costs (predecessor save,
`forward.cpp` `save_predecessor`) are constant at S8 because the slot count is fixed at 8.

## Opposing explanations with identical net observations

On a naive depth sweep (depth 0/3/5/8, one acceptance cap everywhere) the exposure matrix has a
**3-dimensional null space**: the phase direction (unobserved for suffix drafts), the `K = R - 8`
accounting identity, and one real confound that mixes routed, shared, verify-row, draft-row and
rollback constants. Two non-negative timing vectors that differ along it reproduce every net step
time exactly (`evidence.txt` section 5), so "tok/s got worse at depth" alone cannot say which
mechanism paid. The exhibit is explicit: explanation A (reads dominate) and explanation B
(verification widening dominates, rollback nearly vanishes) give identical net times at all four
depths and identical `c/(b*r)`.

## What distinguishes them

A measurement separates two explanations exactly when its exposure delta is not orthogonal to the
design's null space. All six candidates below separate on the naive sweep:

| measurement | loads on | separates on naive sweep |
|---|---|---|
| D1 matched `grouped_min` 65 vs 66 at R=65 | routed streams only (shared is equal in both arms) | yes |
| D2 control R=63 vs R=64, matched routes | routed, verify, draft | yes |
| D3 same R=65, all accepted vs none accepted | rollback rows | yes |
| D4 matched switch, concentrated routes | routed, shared, verify, draft | yes |
| D5 matched switch, dispersed routes | routed, shared, verify, draft | yes |
| D6 same R=65, disjoint vs uniform routes | routed | yes |

A **designed** set (five steps that vary acceptance cap and row count independently) leaves only the
phase direction and the `K = R - 8` identity: routed, shared, verify and rollback constants are all
identified, and A and B already disagree on 4 of its 5 observations. **One step that varies acceptance
independently of row count is worth more than any amount of extra depth-sweep points.**

Normalized exposure per committed token, matched R=64 vs R=65, same routes:

| acceptance | R=64 | R=65 | change |
|---|---|---|---|
| all accepted | 896.1 MiB/token | 900.2 MiB/token | +0.47% |
| one accepted per slot | 4778.9 MiB/token | 4501.1 MiB/token | -5.81% |
| none accepted | 7168.4 MiB/token | 7314.4 MiB/token | +2.04% |

Per offered row the step is +0.47% in all three cases; the per-committed-token view is decided
entirely by how many of the extra rows commit. Byte-exposure break-even against the no-draft step is
timing free: R=65 needs **41.77 commits** (33.8 of 57 offered drafts, ~59%) and R=72 needs 43.98
(56%) to cost the same MoE weight bytes per committed token as plain decode.

## Conditions for a total improvement

For an exposed fraction f changed at speed s with added cost h, total = `1/(1-f+f/s+h)`; 3x needs
`f(1-1/s) - h >= 2/3`. The R=65 shared-stream step is **0.77% of MoE weight bytes at R=65** and the
whole R=64 -> R=65 transition is **+2.04% of MoE weight bytes** (uniform routes). Even if MoE weight
traffic were the entire step, that transition cannot be a 3x lever. Any 3x must come from the
exposures that scale with committed tokens: routed streams per committed token, verification rows per
committed token, and proposal phases. Speedup accounting must use `c/(b*r)` with b = 8 for a
no-draft baseline and b = commits per step for a speculative baseline; never b = 1.

## Negative results

* Raising `grouped_min` does not remove the shared-stream step at R=65 (2 streams either way).
* Under dispersed routing the grouped switch is not a byte cliff (+2.04%); the 4.28x case needs
  concentrated routing, which no input in this packet measures.
* A naive depth sweep cannot attribute deterioration between verification widening and
  reads+rollback; the confound is exact, not statistical.
* The default S8 configuration produces no learned drafts at all, so any S8 speculation observation
  must state its config.

## Overhead and lifetime

Nothing is added to any engine path; this study is a host model plus a probe binary in `work/ma5`.
The probe compiles the shipped `selection.hpp`/`grouped.hpp` unmodified. No input was modified.

## Evidence level

L1 (exact integer counts and exact rational linear algebra) and L2 (host model). No L3 host prototype
of any engine change, no L4-L7. Not a speed claim.

## Unknowns (explicit, never invented)

Every timing constant; whether a repeated bundle stream is served from cache; acceptance per depth
(modelled only as a cap parameter); route concentration of real traffic; attention and dense weight
traffic (constant in R, folded into the constant term); draft phases for suffix drafts (a107's counts
apply to learned drafts only); whether the DSpine2 hybrid envelope binds at S8; the body of
`dedup_shared_long` (assumed one shared tile of at most `Size` rows, and `Size >= m` for every
dedup-eligible m <= 64, which holds for the whole shipped ladder); the ordered mixed-prefill tile path
and YOCO span splitting, neither of which is exercised by a pure decode S8 step.

## Reproduce

```sh
cd work/ma5 && ./run.sh          # ulimit -c 0 -f 16384 -v 665600, TMPDIR=$PWD, one core, one job
```

Two consecutive runs produced byte-identical `evidence.txt`. Negative controls in section 7 must all
print `ok`; `FAILURES: 0` is the gate. Input hashes used: `forward.cpp` 49c99a73…, `spec.cpp`
3c601545…, `runtime_internal.hpp` aeea9068…, `engine.cpp` eb9c89ef… (identical to a107's
`inputs.sha256`), `grouped.hpp` 61d81dac…, `selection.hpp` 7d1ab889…,
`q01_planner.hpp` 74567371…, `a107/REPORT.md` db6bd518….

## Handoff

* **D2** — the discriminating measurements are D1 (matched `grouped_min` 65 vs 66 at R=65; needs no
  code change and isolates the routed-tile/family term), D3 (same R, acceptance varied; isolates
  rollback and the per-committed-token normalization) and D4/D5 (matched switch under concentrated vs
  dispersed routes). Log per step: R, family, launch list, granted and accepted per slot, distinct
  experts, max expert job count, shared stream count, committed tokens. Observation only, no content,
  no identifiers, no timing claims from this study.
* **Coordinator** — the decision-relevant result is the measurement order above plus two source facts
  that change the framing: the R=65 shared-stream step is family-independent and cannot be removed by
  `grouped_min`, and under shipped defaults S8 has no learned drafts, so the only default-reachable
  route to R >= 65 is long suffix matches. No blocker; no reviewer request from this lane.
