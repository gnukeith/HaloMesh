# D315 plan: minimal R11 caller position/ancestor validation

## Assignment, inputs and loaded rules

Execute `Q/dispatch/d315.md` under `wave-c.md`, `wave-b.md`, parent cycle `brief.md`,
`review policy`, `frontier.md`, `compare-v1/brief.md`, `events.md`, and applicable
[Local workflow details omitted.]

Owner: `work/d315` inside this assigned worktree only. Lock/core 8: every compile and run
uses `flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/8 taskset -c 8 ...`.
[Local workflow details omitted.]
tracked/global edits, or commits. Q = `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1`;
V = `/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels`.

Outset accessibility and hash verification:
- `Q/d296`, `Q/d277`, `Q/d265`, `Q/d255`, `Q/d228` all exist; each
  `manifest.sha256` passed `sha256sum -c --quiet`.
- `V/runtime/src/{engine.cpp,forward.cpp,runtime_internal.hpp,spec.cpp}` all exist and are
  readable: `engine.cpp eb9c89ef...`, `forward.cpp 49c99a73...`, `runtime_internal.hpp
  aeea9068...`, `spec.cpp 3c601545...`.
- No referenced input missing. No other workspace, weight, payload, service or target read.

## Decision under test

D296 proved a single-slot R11 state transaction on CPU (186/186 checks) and named the
unchanged V runtime edge. The first actual rejection of a legal R11 `StepPlan` inside
`forward_execute` is `forward.cpp:2826` (`plan.rows[k].abs_pos != run.p0 + k - i`) at
row 10: R11 row 10 is depth 9 (`p0 + 9`) while the linear predicate expects `p0 + 10`.

This study determines whether a **minimal standalone source-bound R11 position/ancestor
validation** can replace that caller predicate **without widening `StepPlan`,
`hm_step_batch_t`, or the plan wire ABI**, while:
- preserving the existing linear row path unchanged;
- sealing R11's fixed topology/owner ranks in the existing 64-bit `tree_lo/tree_hi` fields;
- refusing R16 and shared calls on the unchanged ABI;
- rejecting bad parent position, ancestor omission/leak, stale history and rank-seal
  mutations;
- proving accepted path commit at `p0=126/127/128` through pinned D228/D296 state;
- inventorying every later position consumer in the assigned V sources and exposing the
  **next exact failure** in source order, including compression ratio-2/page boundaries.

## Hypothesis and strongest rival

Hypothesis: For the fixed one-fork R11 topology (11 rows: U2 chain depths 0..7, fork depth
8, sibling leaves depth 9), the complete ancestor/mask/owner-rank closure is determined by
constant tables. Existing `StepPlan.tree_lo/tree_hi` (64 bits, already serialized in
`engine.cpp:1513-1514,1610-1611` and copied from `hm_step_batch_t.tree_mask_lo/hi` at
`engine.cpp:1737-1738`) can carry an unambiguous R11 topology/rank seal. `forward.cpp`
can therefore validate R11 positions and ancestors using existing fields only; linear
plans keep the original predicate; R16 and shared plans remain refused. However,
replacing line 2826 alone is not runtime enablement: later consumers use row count
(`cnt=11`) and row order where R11 requires 10 unique positions and path/ancestor order.
The fixture must expose the first failing consumer and stop; it must not bypass later
checks to manufacture success.

Rival: (a) no 64-bit seal can represent R11's 121 mask-bit positions, so a wider ABI
(D265 `tree_plan_abi.patch`) is required even for caller validation; (b) fixed topology
validation is acceptable at the caller but the next later position consumer already
returns a protocol error, so no source delta beyond a fail-fast is justified; (c) linear
K2/K3 caller validation is already sufficient, so added R11 validation work is not
justified.

## Falsifiers (any kills the claim)

1. Any referenced input missing or hash mismatch before/after run.
2. The unchanged `forward_execute` precondition not first rejecting R11 at
   `forward.cpp:2826` row 10 for legal R11 plans at `p0=126/127/128`; or a linear K2/K3
   plan being rejected/changed by the R11 validator/seal.
3. Any R11 negative control accepted: bad parent/parent-position, row 10 linearized,
   ancestor omission, sibling mask leak/alias, mask width/truncation, owner rank swap/
   mutation, seal tamper, stale processed/history/anchor, deferred slot, mismatch of
   `spec_drafts`, R16, shared S>=2.
4. Accepted R11 path commit at `p0=126/127/128` not byte-exact vs serial reference, root
   duplicated/omitted, loser sibling KV/comp/page bytes published, or page/compression
   parity/rollback wrong.
5. Any later position consumer claimed correct without source evidence, or any check
   bypassed/relaxed to make R11 progress.
6. Any timing/bytes/launch figure mislabeled as device actual; or projected K2/K3
   comparison conflated with measured fixture cost.

## Work to build (work/d315 only)

1. `d315.cpp`: standalone CPU C++20 fixture with:
   - source-anchor verification against the four pinned V files (exact line snippets);
   - faithful `StepPlan`/`SeqState` subset (no extra tree fields) and transcribed caller
     preconditions from `forward.cpp:2764-2830`, `engine.cpp:1568-1596`, `2824-2827`;
   - fixed R11 topology/depth/parent/mask/owner tables and 64-bit seal in existing
     `tree_lo/tree_hi`; `validate_r11_path_plan` with explicit refusal/rejection codes;
   - D265 plan metadata view validation (bad parent/mask/owner/writes), linear K2/K3
     control, R16/shared refusal, stale history, rank seal;
   - D296/D228 accepted path commit at `p0=126/127/128` (branch A/B full accept, late
     failed sibling, cancellation) with exact state diff vs serial and sibling leak checks;
   - source-ordered inventory of later position consumers in assigned V files and tests
     for each: context cap, SpecPages page span, prefill history, Engram row history,
     window ring row order, compression ratio-2 group/page boundaries, index query count,
     attention `pa.tree=nullptr` sibling visibility, HeadRows/emit count, spec_verify_mode
     missing Q, greedy flat commit, row-prefix rollback, `spec_valid_rows(0)`, MTP/DFly
     predecessor and capture row mapping, TargetBatch/prompt projection, D277 logical
     K2/K3 comparison;
   - actual measured fixture cost (check counts, host elapsed, RSS, D228 logical state
     counters) separated from projected schedule/V K2/K3 numbers.
2. `r11_caller_delta.patch`: minimal delta to V `runtime/src/forward.cpp` only, using the
   existing seal fields/constants and helper, no struct/wire change; dry-run apply test.
3. `run.sh`, `inputs.sha256`: lock 8/core 8, required ulimits/env, compile flags
   `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`,
   deterministic `results.txt`, `timing.txt`, manifest, cleanup of build dir.
4. `REPORT.md`: decision, expected vs observed, exact commands/hashes, statuses, cost,
   uncertainty, negative/edge controls, gaps, integration and named next test.

## Expected vs falsifier and exactness

All arithmetic is integer/logical host simulation (L1 math + L2 host model + L3 CPU
prototype). No GPU kernel, native weights, transport, runtime enablement or speed claim.
The R11 caller validation is exact for fixed topology; masks/parents/positions/owner ranks
are checked exactly. D228 commit uses pinned synthetic bytes and exact memcmp state diff.
Archived D296/D277 numbers are treated as claims; only facts directly re-derived or
re-executed here are labeled actual.
