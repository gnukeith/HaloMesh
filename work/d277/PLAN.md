# D277 plan — execute legal grouped calls for one-fork verification

## Assignment and input accessibility (checked at outset)

Task: execute `Q/dispatch/d277.md` under `wave-c.md`, `wave-b.md`, `brief.md`,
`review policy`, `frontier.md`, `events.md` and the mandatory skills
[Local workflow details omitted.]
`Q = /tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1`,
`V = /tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels`.
[Local workflow details omitted.]
network, device, HIP/Cargo build, upstream execution, tracked/global edits, or commits.
No runtime enablement.

At outset all referenced inputs were accessible and verified:
- `Q/d265`, `Q/d255`, `Q/d231`, `Q/d228`, `Q/d229`, `Q/d247`: every archived
  `manifest.sha256` passed (`sha256sum -c --quiet`, exit 0).
- `V/runtime/src/` (all files) and `V/hip/attention.hip`,
  `V/hip/attention_prefill.hpp`, `V/hip/attention_tile.hpp`: present and readable.
- `inputs.sha256` binds 88 read-only files (common briefs, dispatch, the six Q
  study directories, V runtime/src, V hip attention*). No referenced input missing.
No other workspace, private log, model weight, service, or target was accessed.

## Decision this study serves

D265 reconstructed D231's R11/R16 one-fork tree plans and found that one shared
attention tree call over S=2 users has m=S*R=22/32 > 16, with aggregate cyclic
exchange >18 and aggregate logits gather >20. D277 asks coordinator A whether
legal **grouped calls** exist for one-fork verification on S=1,2,3,8 users:
independent per-user calls, or causal per-branch segmentation, preserving exact
row absolute position and verifier owner rank; whether the actual D255 state
adapter and D265 tree-plan adapter join or where the first concrete missing ABI
piece is; and how the legal one-fork schedules compare on the **same target
tape** against V linear, strongest two-choice and serial at equal total
launch/row cost, counting physical passes, launches, staging, idle ranks,
parent-row repeats, first/middle rejection, journal rollback, communication and
delivery.

Definitions fixed before coding:
- **Target tape** per user/step is a deterministic absolute-position target
  output stream `T_s[pos]` (chosen branch and first-mismatch depth D, or full
  accept with leaf bonus), frozen before any proposal. No arm may select a
  proposal from future target tokens; linear/best-two-choice proposals are frozen
  branch token chains, one-fork tree proposals are frozen tree rows.
- **Arms** on the identical tape:
  - `serial`: target-only one-row-per-committed-token, one call per visited row
    per user (original baseline).
  - `linear`: V's existing linear contiguous chain of R rows per user, grouped
    across users in one multi-run linear call when legal (strongest original
    linear plan at same R rows; proposals frozen along a fixed branch).
  - `two_choice`: D255 strongest two-choice — two independent frozen branch
    chains (R11 20 rows, R16 17 rows), both transactions executed, loser aborted;
    grouped by branch across users where legal.
  - `fork_shared`: one shared one-fork tree call over all S users (D265).
  - `fork_independent`: S independent one-fork tree calls, one per user.
  - `fork_seg_shared_trunk`: causal per-branch segmentation with shared trunk
    executed once, branch continuations evaluated from the fork state, no parent
    row repeat, grouped per segment across users where legal.
  - `fork_seg_branch_inclusive`: causal per-branch segmentation as branch-inclusive
    linear paths, parent rows repeated per branch (R11 9 repeated rows, R16 1).
- **Owner rank**: D265 plan rank is row index % 3 per user. V's
  `cyclic_verify_exchange` currently derives owner from `(r0+j)%3` inside a run.
  A schedule preserves ownership only if every row keeps its D265 owner rank;
  otherwise it requires the missing explicit per-row rank wiring.
- **Costs** are exact logical counts from source constants plus explicit
  hypothetical unit weights: scheduled rows, visited rows, physical target passes
  (forward_execute calls), attention launches (3/layer/pass source-grounded D229
  minimum, plus 1/layer/pass if a separate tree index/mask launch is used),
  staging launches, cyclic exchange passes, logits gather passes, idle-rank
  slots, state transaction launches/moved bytes (D228 actual counters where
  shape is supported; labeled proxy/hypothetical otherwise), and delivered
  tokens. No wall-clock or hardware speed claim.

## Hypothesis and rival

Hypothesis:
1. On 1,2,3,8 users, `fork_shared` is illegal for S>=2 (tree m=S*R>16; D265
   tree ABI also requires one active slot). `fork_independent` is legal at
   m=R<=16 per call, preserves exact absolute positions and owner ranks, and
   keeps per-run cyclic g=R<=18 and per-run gather R<=20.
2. Causal per-branch segmentation preserves exact positions, but V's implicit
   cyclic owner `(r0+j)%3` does **not** preserve D265 BFS owner ranks for
   non-contiguous branch row indices; it needs the D265 explicit
   `TreeRowMeta.rank` wired into the exchange. Shared-trunk segmentation also
   requires D255/D228 journal state staging between trunk and branches; R16's
   asymmetric branch lengths (6,9) are not representable by D228's symmetric
   `1+C+2S` ForkPlan, a concrete missing state-adapter piece.
3. Joining actual D255 and D265 adapters is partial: R11 (C=8,S=1) maps to D228
   `run_fork_transaction` exactly; R16 does not; D255's packed 64-bit 7-row mask
   ABI cannot carry R11/R16 masks (121/256 bits, values >0xff).
4. On the same target tape, one-fork independent calls are not dominated
   uniformly: they win commits/launch versus serial on full accept, lose rows
   on early rejection, and trade rows versus launch passes against linear and
   two-choice. The executable partitioner must reject schedules whose cost
   vector is dominated by the original at equal launch/row cost, and reject
   any stale-state negative control.

Rival: a shared grouped tree call or naive branch segmentation is legal and
exact without ABI change; or one-fork independent calls strictly dominate
linear/serial/two-choice on all tapes and cost weights.

## Falsifiers (must abort/fail)

- Any input hash mismatch before/after execution or missing referenced input.
- Any legal arm's committed token sequence differs from the serial oracle on
  the same target tape, or any row's absolute position/owner rank is not the
  D265 plan value without being explicitly reported as a missing ABI.
- Any negative control (sibling visible, mask alias, prior step reused,
  oversized group, aborted second call) accepted, or stale state not rejected
  on first detection.
- Any cost vector/dominance claim that is not reproduced by the executable
  counts, or any speed claim from host counts.
- Any R11/R16/7-row mask or ForkPlan join claim that the actual D255/D228/D265
  code contradicts.

## Work to build (all under work/d277)

1. `partitioner.hpp`: exact executable interface for A:
   `GroupRequest -> PartitionDecision`, enumerating shared, independent and
   causal-segment schedules, validating tree m<=16, cyclic g<=18, gather<=20,
   slot/row caps, unique slot/seq, positions, owner ranks, mask width, and
   returning per-call plans plus exact cost counters and rejection reasons.
2. `d277.cpp`: includes pinned D265 source (main renamed), pinned D228
   `fork_journal.hpp`, pinned D255 `v_interface_delta.hpp`; reconstructs D265
   R11/R16 plans; executes target tape scenarios (full, reject first/middle/last,
   branch A/B, mixed users) for S=1,2,3,8; compares serial, linear, two-choice,
   shared/independent/segmented one-fork; counts exact passes/launches/rows/
   staging/idle rank/exchange/gather/state/delivery; joins D255/D228 state
   transaction for R11 and shows the first concrete missing pieces for R16 and
   wide masks; runs negative controls (sibling visible, mask alias, prior step
   reused, oversized group, aborted second call); applies dominance rule
   `REJECT_STALE_STATE` / `REJECT_DOMINATED` and prints crossover thresholds.
3. `run.sh`, `inputs.sha256`, `manifest.sha256`, `PLAN.md`, `REPORT.md`,
   `results.txt`; private-copy dry-run merge check of D255 + D265 patches
   against V (pinned V untouched).
4. Verify inputs before/after; compile/run under
   `flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/1 taskset -c 1`
   with `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math
   -ffp-contract=off`; remove build dir; scanners and cleanup.

## Exactness, limits, next consumer

Evidence level: **L1 math + L2 deterministic host simulation + L3 CPU host
prototype**. No HIP build/device execution, native weights, model logits,
sampled distribution, hardware timing, or speed claim. All costs are logical
counts with explicitly hypothetical weights; D228 state counters are actual
host witness counters for supported shapes. Next consumer: coordinator A
(integration owner), with named next test: wire explicit per-row rank and
tree-plan single-slot calls into a reviewed hardware change only after separate
authorization; first run native serial-versus-independent-tree parity and
launch/row counts at S=1,2,3,8 on target hardware.
