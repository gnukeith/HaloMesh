# D296 plan — single-fork R11 state bridge from D265 plan to D255 commit

## Assignment and inputs (checked at outset)

Task: execute `Q/dispatch/d296.md` under `../wave-c.md`, `wave-b.md`, parent
[Local workflow details omitted.]
tracked/global edits or commits. Q = `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1`;
V = `/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels`.

Outset accessibility/checks:
- `Q/d277` (+ `supplement.sha256` -> `inputs.sha256`), `Q/d255`, `Q/d265` (+
  `supplement.sha256` -> `inputs.sha256`), `Q/d228`, `Q/d247`: all `manifest.sha256` and
  supplied supplement checks passed (`sha256sum -c --quiet`, exit 0).
- `V/runtime/src` present and readable (`engine.cpp`, `forward.cpp`,
  `runtime_internal.hpp`, `runtime_ops.hip`, `prefix.cpp`, `spec.cpp`, `workspace.cpp`, ...).
- No referenced input missing; no other workspace, weight, log, service or target accessed.
- Pinned inputs remain read-only; only `work/d296` is written.

## Decision this study serves

D277 showed independent per-slot R11 calls preserve D265 owner order, but D255's packed
`7 x 8-bit` 64-bit mask ABI cannot represent R11's 11 rows / 121 mask bits. D296 asks for
the minimal synthetic CPU state bridge that takes a real D265 R11 plan and commits through
the D255/D228 state transaction, while retaining R16 and shared-call refusal on the
unchanged ABI and stopping at the first unsatisfied V source edge.

Definitions fixed before coding:
- **D265 R11 plan**: `build_r11(p0)` rows in canonical BFS order: rows 0..7 U2 chain,
  row 8 fork node at depth 8, rows 9/10 leaf siblings at depth 9; `abs_pos = p0+depth`;
  owner `row % 3`; masks are exact ancestor+self closures in `uint16_t` (row10 0x05ff).
- **Bridge**: `r11_bridge.hpp` validates a single-slot R11 call, converts D265 rows/fields
  into D228 `ForkPlan` `1+C+2S` with `C=8,S=1,R=11`, walks a frozen target tape on the real
  tree topology/masks, and calls pinned `hm::fork::run_fork_transaction` with path-specific
  `kept`, winner branch, terminal emit and EOS id. It does not reimplement D228 state commit
  or D265 plan construction.
- **Cancellation**: explicit `kept=0` transaction, preserving parent bytes and releasing
  newly allocated span pages (D228 path), not V's floor-to-1 path.
- **Late failed sibling**: first mismatch at fork depth 9 (`kept=9`) and losing leaf at
  depth 9 on full accept; both sibling rows were evaluated, neither loser bytes may remain
  published.
- **Truncation**: (a) D255 64-bit/7-row mask packing must not silently truncate R11 wide
  masks; per-row `uint16_t` masks must survive intact; (b) output-budget truncation
  (`remaining` tokens) and EOS must stop the commit path without committing later rows and
  must still match the serial reference for the emitted prefix.
- **Stale owner**: stale step epoch `step_id != expected_step_id` and stale/mutated owner
  rank (including branch segmentation implicit-rank drift) must be rejected before state
  publication; stale workspace journal/record-map reuse must be ignored on clean step or
  detected when deliberately not reset.
- **Linear K2/K3**: V's source linear verification with K=2 and K=3 drafts -> `V=K+1`
  rows (3 and 4 target rows), per D247 default/expl K2/K3 context. Compare (a) D228-style
  fork bridge counters, (b) V `runtime/src` linear state-path source model (snapshots,
  row-indexed ring journal, comp save/replay, page allocation/rollback without record
  journal), and (c) D277 logical pass/row/launch counts. No measured hardware timing claim.
- **First unsatisfied V source edge**: unchanged V `runtime/src` has no tree plan builder
  (`engine.cpp:1880-1891` emits linear `abs_pos=start_pos+k`), only 64-bit `tree_lo/tree_hi`
  (`runtime_internal.hpp:852`), and `forward_execute` enforces
  `plan.rows[k].abs_pos == run.p0 + k - i` (`forward.cpp:2826`), which rejects R11 at row10.
  The bridge stops there for actual runtime issuance; synthetic CPU state commit is not
  runtime/GPU enablement.

## Hypothesis and strongest rival

Hypothesis: a minimal CPU bridge can map the real D265 R11 plan to D228's exact state
transaction (C=8,S=1) and, for every path outcome (full accept, mismatch at every depth,
EOS at root/trunk/fork/leaf, cancellation, remaining-token truncation), produce byte-exact
state vs a serial append oracle, preserve parent/prefix/window/pages, publish only the
committed path, restore/release the failed sibling, reject ancestor/position/owner/stale
mutations, and retain R16/shared-call refusal on unchanged ABI. Linear K2/K3 V source logic
will copy fewer record bytes (no record journal) but fail byte-exact retained-state rollback
on retained pages and cannot represent `kept=0`.

Rival: D228's transaction hides a duplicate root/sibling leak, a page release/retention
mistake, or owner/rank drift; or linear K2/K3 already achieves exact rollback with no
record journal; or unchanged V can issue R11 without the missing tree ABI.

## Falsifiers (any kills the claim; abort/fix before reporting pass)

1. Any input hash mismatch before/after run or missing referenced input.
2. Any R11 outcome whose bridge final state differs from the serial path oracle in ring,
   comp, pages, page table, payload records, tokens/history/emitted/processed/emitted/
   anchor/finished, eng_hist or pool refs/free list; or any parent/prefix byte changed.
3. Wrong path commit at any depth (including shared root duplicated, late failed sibling
   leaked, EOS continuing, cancellation not exact, newly allocated uncommitted page not
   released, retained page stale records not restored).
4. Any ancestor-mask (omission or sibling leak), position, owner, truncation or stale-state
   mutation accepted; any R16 or shared-call admitted on unchanged ABI.
5. Hidden owner-rank change: any row owner != D265 `row%3` or implicit V owner, or any
   claimed schedule that changes rank without explicit owner ABI.
6. Any claimed byte/launch comparison not directly reproduced by counters from D228,
   D277 partitioner or transcribed V source operations; any hardware/GPU speed claim.
7. Running upstream code, touching pinned inputs/tracked files/global config, or exceeding
   core/lock 5, one job, file/RSS limits.

## Work to build (all under work/d296)

1. `r11_bridge.hpp`: bridge call/plan types, narrow refusal checks (single-slot R11 only;
   R16 and shared-call refusal on unchanged ABI), full-width mask validation, canonical
   tree walker with EOS/correction/truncation, D265->D228 ForkPlan conversion, bridge
   commit wrapper, serial reference oracle.
2. `d296.cpp`: includes pinned D265 source (main renamed), D277 `partitioner.hpp`, D228
   `fork_journal.hpp`, D255 `v_interface_delta.hpp`; verifies D265 R11/R16 plans; runs
   source-edge/mask/ABI refusal checks; executes R11 matrix at p0=126/127/128 (ring
   wrap/page seams): full accept both winners, mismatch every depth 1..9, EOS root/trunk/
   fork/leaf, cancellation, remaining truncation, stale workspace/journal, negative
   ancestor/position/owner/stale-owner controls; compares states/counters; runs V-source
   linear K2/K3 model (full accept 10 tokens + reject first/mid/late) and retained/copy
   byte comparisons; prints source-grounded edge and owner/rank accounting.
3. `run.sh`, `inputs.sha256`: verify inputs/manifests before and after, compile/run under
   `flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/5 taskset -c 5` with
   `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`,
   `ulimit -c 0 -f 16384 -v 665600`, `TMPDIR=$PWD`, remove build dir; write deterministic
   `results.txt`, non-deterministic `timing.txt`, `manifest.sha256`.
4. `REPORT.md`: decision, expected vs observed, exact commands/checksums, cost/RSS,
   negative/edge controls, gaps/uncertainty, integration and named next test for coordinator A.

## Exactness, limits, evidence level

CPU synthetic host only: **L1 math + L2 deterministic host simulation + L3 CPU host
prototype**. No HIP/device build, native weights, real payloads, GPU support, transport
change or speed claim. All costs are logical bytes/commands from source constants and host
counters, not measured device traffic or latency. Next consumer: coordinator A (integration
owner).
