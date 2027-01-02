# D265 report: one-fork realization against the target verifier ABI

**Decision for coordinator A.** D231's R11 and R16 schedules reconstruct exactly
(`(11,1,10,1,8,0)` and `(16,1,10,9,13,0)`), but V's current target verifier ABI cannot
represent or accept either plan. The first missing native ABI is per-row tree metadata
(parent, depth, verifier owner rank, uint16 ancestor mask) plus tree-plan serialization and
validation; `tree_plan_abi.patch` adds that first ABI and safely rejects execution until the
tree bank/commit walk is wired. With that ABI, **S=1 R11 and S=1 R16 are legal host
projections** (m=11 and the m=16 boundary). **S=2, S=3 and S=8 are explicitly rejected**:
the shared attention tree call has `m=S*R` = 22/32/33/48/88/128 > 16, and an aggregate
cyclic verify exchange or logits gather over total rows exceeds V's 18-row / 20-row
limits. Per-run R11/R16 cyclic and gather shapes are legal (g=11/16, max 4/6 decisions per
rank, 32/48 inline bytes <= 96, gather <= 20).

All 66 serial-order versus batched-tree first-mismatch cases (both R16 branches, every
depth, sentinel and alternate-top2 mismatch, full match) produce identical emitted tokens
and stop depth. A materialized two-choice target-row reading is falsified for both plans:
it requires at least `R+u2` = 19 rows (R11) or 29 rows (R16), exceeding the m<=16 tree gate,
and it changes outputs at a first mismatch when the target picks the alternate top-2 token.
D231's U2 credit is valid only as one sampled proposal row per U2 node, not two target rows.

**Inputs verified at outset.** All six referenced input manifests passed
(`d231`, `d228`, `d229`, `d179`, `a154`, `d197`). No missing input. `inputs.sha256` binds
37 read-only files (common briefs, six study artifacts, V runtime/headers/attention files);
`run.sh` verifies them before and after execution. No network, hardware, target, model,
upstream execution, tracked/global edits, commits, delegation or approvals.

## 1. Exact row-plan, position, parent, rank and mask ABI

Rows are stored in canonical depth-major BFS order per slot. Each row needs:

- `row` index in `0..R-1`, `slot` index, `token_id`.
- `depth` (tree rank/level) and `abs_pos = slot.pos + depth`; sibling rows at the same
  depth legally share `abs_pos` (unlike V's linear `RowPlan`).
- `parent` row index, `-1` for the single root.
- `branch` and sibling `branch_rank` (`0`/`1` at fork children).
- `owner_rank = row % 3` for V's 3-rank cyclic verifier exchange, plus `mask` as a
  `uint16_t` whose bit `j` is set iff row `j` is self or an ancestor.

Required width is `R` mask bits per row: R11 needs 121 meaningful bits (22 bytes of
`uint16_t` masks), R16 needs 256 bits (32 bytes). V's existing `StepPlan.tree_lo/tree_hi`
is 8 bytes total, insufficient for both. V's `RowPlan` has no parent/depth/rank/mask.
The 66-row matrix and exact masks are printed in `results.txt`.

**R11** (11 rows, max depth 9): rows `0..7` are U2 chain nodes at depths `0..7`, row `8`
is the fork at depth 8, rows `9` and `10` are its two leaf children at depth 9 (tokens
`0` and `1`). Fork depth is 8, l=(1,1).

**R16** (16 rows, max depth 9): row `0` is the root fork at depth 0 with child tokens
`0` and `1`. Branch A has rows at depths `1..5` as U2 plus leaf at depth 6 (6 rows);
branch B has rows at depths `1..8` as U2 plus leaf at depth 9 (9 rows). BFS row indices
place depth 1 at rows 1/2, depth 2 at 3/4, and branch B tail at rows 13/14/15. Fork depth
is 0, l=(6,9).

Observed validator result for both S=1 plans: `ok`, with cycles, sibling visibility,
ancestor omission, position, owner rank and sibling-token checks all passing.

## 2. Batch statuses for S=1 and active groups 2/3/8

| Plan | S | total rows | attention tree m | per-run cyclic g / decisions / bytes | per-run gather | sharded Q (drafts) | current V linear ABI | verdict |
|---|---:|---:|---:|---|---|---|---|---|
| R11 | 1 | 11 | 11 OK | 11 / 4 / 32 OK | 11<=20 OK | unavailable (10>8) | reject at row 10 | legal host projection, V wiring absent |
| R16 | 1 | 16 | 16 OK boundary | 16 / 6 / 48 OK | 16<=20 OK | unavailable (15>8) | reject at row 2 | legal host projection, V wiring absent |
| R11 | 2 | 22 | 22 REJECT | 11 OK; aggregate 22 REJECT | 11 OK; aggregate 22 REJECT | unavailable | reject row 10 | REJECT illegal m / aggregate shape |
| R16 | 2 | 32 | 32 REJECT | 16 OK; aggregate 32 REJECT | 16 OK; aggregate 32 REJECT | unavailable | reject row 2 | REJECT illegal m / aggregate shape |
| R11 | 3 | 33 | 33 REJECT | 11 OK; aggregate 33 REJECT | 11 OK; aggregate 33 REJECT | unavailable | reject row 10 | REJECT illegal m / aggregate shape |
| R16 | 3 | 48 | 48 REJECT | 16 OK; aggregate 48 REJECT | 16 OK; aggregate 48 REJECT | unavailable | reject row 2 | REJECT illegal m / aggregate shape |
| R11 | 8 | 88 | 88 REJECT | 11 OK; aggregate 88 REJECT | 11 OK; aggregate 88 REJECT | unavailable | reject row 10 | REJECT illegal m / aggregate shape |
| R16 | 8 | 128 | 128 REJECT | 16 OK; aggregate 128 REJECT | 16 OK; aggregate 128 REJECT | unavailable | reject row 2 | REJECT illegal m / aggregate shape |

Source limits used: `hm_attention` tree gate `p.m<=16`, `n-tree_start<=16`
(`hip/attention.hip:385-389`); cyclic verify exchange `g<=18`, `local_dec[6]`, 96-byte
inline exchange (`runtime_internal.hpp:2575-2640`); full-logit gather per chunk
`kMaxBatchLogitsRows = floor(kGatherBytes/(kVocab*4)) = 20`; sharded unfiltered Q
`run.count<=kMaxDraftBlock+1=9` and `pending_q_sharded_rows[8]` (`spec.cpp:47-65`,
`forward.cpp:2383`). Multi-run attention shares one bank and one `tree_start`/mask pointer
with `pa.m=rows` (`forward.cpp:1459-1482`), so S>=2 cannot carry per-slot tree masks even
if m per slot is 11/16.

## 3. First absent ABI and native source delta

V's first missing ABI is in the plan itself: `StepPlan` has only global `tree_lo/tree_hi`
and `RowPlan` has no tree metadata; `valid_spec_batch` enforces contiguous linear
`abs_pos=slot.pos+j`, rejecting R11 at row 10 and R16 at row 2; `forward_execute` passes
`pa.tree=nullptr` and V never wires a tree plan.

`tree_plan_abi.patch` (197 lines, dry-run applies cleanly to V; pinned V untouched) adds:

- `kTreePlanMaxRows=16`, `TreeRowMeta {parent,depth,rank,mask}`, `StepPlan.tree_plan` and
  `tree_rows`, cleared by `StepPlan::clear()`.
- Plan header word count 18->19 and two serialized words per tree row carrying
  `(parent|depth<<16)` and `(rank|mask<<16)`; parser rejects malformed sizes.
- `valid_tree_spec_batch`: one active slot, `R<=16`, exact parent/depth/rank/mask and
  `abs_pos=slot.pos+depth` validation; unchanged `valid_spec_batch` remains the control for
  linear rows.
- `forward_execute` fail-fast `HM_ENGINE_E_PROTOCOL` when `tree_plan` is set, so the new
  ABI cannot silently mis-execute before the tree bank and commit walk exist.

Next absent pieces after this first ABI are named in the route below; this study does not
duplicate D255 journal or D228/D197 state-path work.

## 4. Serial order, first mismatch and two-choice row count

`d265.cpp` executes a deterministic host target-verifier model over the projected tree:

- Serial-order walk follows the selected path row by row until first mismatch or leaf.
- Batched-tree walk scores all scheduled rows but commits the matching child path; masks
  exclude non-ancestor siblings.
- For both plans and both branches, every first-mismatch depth `1..max_depth` is tested
  with a sentinel token and, at single-child U2 nodes, with the alternate top-2 token.
  Full-match controls are also tested. Total 66 cases, **66 pass, 0 failures**.
  For mismatch at depth D, serial visited rows = D and batched tree scheduled rows = R
  (11 or 16); emitted tokens and stop depth are identical in every case.
- Two-choice row count: R11 single-row U2 = 11 target rows, materialized lower bound
  `R+u2` = 19; R16 single-row U2 = 16, materialized lower bound 29. Both expanded counts
  exceed m<=16 and are rejected.
- Executable counterexample against materializing both U2 choices as rows: in a legal
  m=3 mini-plan, target chooses the alternate top-2 token `1`. Serial order and the
  single-row U2 plan emit `[1]` and stop at depth 1; the two-child tree emits `[1,12290]`
  and stops at depth 2. Simultaneous two-choice materialization is not output-equivalent
  to serial order at a first mismatch.
- Negative controls all detected: parent cycle, inactive sibling bit, all-bits chain mask,
  ancestor omission, row-index position instead of `slot.pos+depth`, owner rank out of
  range, duplicate fork-child token, sibling poison fingerprint invariance/leak, illegal
  aggregate cyclic/gather shapes, sharded-Q draft cap, illegal m and m=17 boundary,
  unchanged linear ABI, and shifted `tree_start` mapping. Full results: `CHECKS total=100
  failures=0`.

## 5. Route to a bench-ready verifier or explicit rejection

**Legal route, S=1 R11/R16 only:**

1. Apply `tree_plan_abi.patch` in coordinator integration; keep linear path unchanged.
2. Emit `tree_plan=1` with the exact BFS rows/positions/parents/ranks/masks above. The
   existing 64-bit `StepPlan.tree_lo/hi` and linear row validator cannot be used.
3. Add the U2 sparse-Q producer: one `SparseQRow` per draft with two IDs and probabilities
   `(0.5,0.5)`; V verifier already supports `pending_q_sparse` and exact-Q residual
   rejection (`forward.cpp:3145-3166`), but V has no generic producer for U2. R11/R16
   need 10/15 drafts, so V's 8-row sharded unfiltered path is unavailable; use sparse Q.
4. Build the tree attention bank per D229: prefix window rows, shared/private compressed
   rows, R tree rows last at `tree_start=n-R`, per-row `positions=p0+depth`, per-row
   `uint16_t` masks; apply D229's `p.tree && !p.kv` guard and do not use packed-page
   siblings for tree rows.
5. Replace the linear prefix commit walk with a branch-aware tree commit walk; reuse
   D228/D197 first-touch suffix journal, private comp parity slices and position-span page
   handling. Do not duplicate D255 journal work.
6. Bench-ready gate after coordinator integration: native target logits, serial versus
   tree output/denominator/packed bytes, first mismatch at every depth, rollback exactness,
   then the four-dimensional TTFT/decode/prefill/lossless contract under paired review and
   separate hardware authorization.

**Specific rejection / counterexample against both plans:** for S=2/3/8 the shared
attention m exceeds 16 and aggregate collectives exceed V's shape caps; for S=1, both
plans are rejected by V's current linear ABI and 64-bit mask, and any materialized
two-choice row interpretation costs 19/29 rows (>16) and diverges in the mini
counterexample above. If D231's costs assume simultaneous two-choice target rows, both
plans are refuted; if they assume sampled sparse-Q proposals, only the S=1 host projection
survives with the ABI delta.

## 6. Cost, evidence level, gaps and reproduction

- Evidence level: **L1 math + L2 deterministic host simulation + L3 CPU host prototype**.
  No hardware, HIP/Cargo build, real weights, device arithmetic parity, sampled-law parity,
  timing or speed claim.
- Observed harness cost: `bash run.sh` completed in 1.27 s wall (earlier identical runs
  1.43 s and 2.15 s) with max RSS 188,860 KiB (~184.4 MiB), within the 450/650 MiB limit.
  Results are byte-identical across runs: `results.txt` sha256
  `1c5922b3478ab553980f847b1d9f70370c4dbc420e3ca503f3a1baa6d25a59b9`.
- Patch evidence: `patch --dry-run -p1` applied `tree_plan_abi.patch` cleanly to V; no HIP
  compile was permitted or attempted, so the patch is source-delta verified only.
- Gaps: synthetic deterministic target outputs, not sampled target distributions; no WMMA
  rounding/device parity; no multi-fork or per-slot multi-tree bank; no implementation of
  the tree bank builder, branch-aware commit walk or U2 producer beyond the first ABI
  delta; no real payload or hardware timing.
- Reproduce from `work/d265`: `bash run.sh` (locks core 9, verifies 37 input hashes before
  and after, dry-runs the patch, compiles with
  `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`,
  writes deterministic `results.txt`, removes the binary). Artifacts: `PLAN.md`,
  `REPORT.md`, `d265.cpp`, `run.sh`, `tree_plan_abi.patch`, `inputs.sha256`, `results.txt`,
  `manifest.sha256`.

**Named next consumer:** coordinator A. Next named test: integrate the first tree ABI and
U2 sparse-Q producer with D229's attention-bank builder and D228/D197 state promotion for
S=1 R11/R16, then run native logits serial-versus-tree parity and first-mismatch tests on
the target hardware only after separate authorization and paired review.

Cleanup: binary, `.patchwork`, timing scratch and temporary files removed; pinned inputs and
tracked files untouched; only `work/d265` artifacts retained.
