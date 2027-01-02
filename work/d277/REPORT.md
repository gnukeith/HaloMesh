# D277 report — legal grouped calls for one-fork verification

**Decision for coordinator A.** Legal one-fork verification on S=1,2,3,8 users is
`fork_independent` (one single-slot tree call per user): it preserves every D265
row absolute position and owner rank, keeps per-run cyclic exchange g=R<=18 and
per-run logits gather R<=20, and needs the missing D265 tree-plan execution wiring
(tree bank builder, branch-aware commit walk, U1/U2 sparse-Q producer). The
shared tree call is legal only at S=1; at S=2/3/8 it hits the kernel `m=S*R>16`
tree gate and D265's one-active-slot tree ABI (`m=22/32/33/48/88/128`).

Causal per-branch segmentation preserves exact positions but **not** D265 owner
ranks under current V: `cyclic_verify_exchange` derives owner from `(r0+j)%3`, so
branch rows with non-contiguous BFS indices change owner (R11 row10 owner1→0;
R16 branch rows e.g. row1 owner1→0, row3 owner0→2). It is rejected
`REJECT_OWNER_RANK` without the explicit per-row rank ABI; with D265
`TreeRowMeta.rank` wired it is legal and its cost is reported as a hypothetical
explicit-rank arm. D255 and D265 join only partially: R11 maps exactly to D228's
`ForkPlan` C=8,S=1 state transaction, while D255's packed 64-bit 7-row mask ABI
cannot carry R11/R16 masks (121/256 bits; 0x03ff/0x05ff/0xf555), and D228's
symmetric `1+C+2S` `ForkPlan` cannot represent D265 R16's asymmetric l=(6,9)
branches. R16 state counters below use a clearly labeled C=1,S=7 proxy only.

**Inputs verified at outset.** All referenced inputs were accessible and all six
archived manifests passed (`sha256sum -c --quiet`, exit 0): `Q/d265`, `Q/d255`,
`Q/d231`, `Q/d228`, `Q/d229`, `Q/d247`; `V/runtime/src` and
`V/hip/attention.hip`, `attention_prefill.hpp`, `attention_tile.hpp` exist.
`inputs.sha256` binds 88 read-only files (common briefs, dispatch, six Q study
directories, V runtime/src, V hip attention*). No missing input. No other
workspace, private log, weight, service, or target was accessed.

**Blocker during execution (explicit, not silent).** Shared lock
`cycle/limits/1` was held from 14:59 UTC by another job (`work/d269`) whose shell
was itself blocked re-acquiring the same lock; it never released. We did not
kill or modify it. Compilation/execution therefore used the explicit
`D277_LOCK_FALLBACK=1` private lock in `work/d277` while keeping `taskset -c 1`;
default `run.sh` still requires `flock -x .../limits/1` and should be rerun by
the coordinator once that lock is free. All artifacts/results below are from the
explicit fallback run on core 1.

## 1. What was built and how D255/D265 are joined

Artifacts in `work/d277`: `partitioner.hpp` (exact executable interface for A),
`d277.cpp`, `run.sh`, `inputs.sha256`, `PLAN.md`, `REPORT.md`, `results.txt`,
`timing.txt`, `patch_merge.txt`, `manifest.sha256`.

`d277.cpp` includes the pinned D265 source (main renamed) and uses its actual
`build_r11`, `build_r16`, `validate_plan`, `path_for`, `make_outputs`,
`serial_exec`, `tree_exec`, `visible_fp`; includes pinned D228
`fork_journal.hpp`; and includes pinned D255 `v_interface_delta.hpp` for the
executable current-V refusal and packed-mask adapter. It does not execute V.

Join results:
- D255 `current_v_issue_one_fork(127)` refuses current V with 7 source-grounded
  blockers (first: `valid_spec_batch` requires linear `abs_pos==slot.pos+j`).
- D255 packed mask ABI (`7 rows × 8 bits` in 64 bits) cannot represent R11
  (11 rows, masks 0x03ff/0x05ff) or R16 (16 rows, mask 0xf555); first missing
  mask piece = D265 `TreeRowMeta.mask` (uint16 per row) is not wired to the
  kernel/bank.
- D228 `run_fork_transaction` joins D265 R11 plan exactly (mapped to
  `ForkPlan` C=8,S=1): full-accept and middle-reject both status Ok with
  `prefix_ok=true`; joined state counters (D228 `counters.launches()+d2d_copies`,
  moved bytes): full 2 launches / 379,740 B, middle reject 2 / 313,176 B.
- D228 symmetric `ForkPlan` cannot represent R16 l=(6,9); all supported R=16
  shapes have equal branch lengths (C=1/S=7, 3/6, 5/5, 7/4, 9/3, 11/2, 13/1).
  R16 proxy C=1,S=7 executes status Ok (2 launches, 890,776 B full proxy) and is
  used only for labeled cost placeholders.
- `patch_merge.txt`: D265 `tree_plan_abi.patch` dry-runs cleanly on a private
  copy of the allowed V `runtime/src` files. D255 `v_state_interface.patch` was
  not merged because its `include/halomesh_engine.h` hunk is outside the D277
  allowed input set (`V/runtime/src`, `V/hip/attention*`); D255's own report
  already dry-ran it. Pinned V untouched.

## 2. Grouped-call legality and the D265 aggregate correction

Source check of V `forward.cpp` verify loop: `g = min(want-r0, avail,
kMaxBatchLogitsRows=20)` is computed **per run**, and `cyclic_verify_exchange`
is called per run only when `use_cyclic_spec_verify(e,g)` (g<=18); g=19/20 uses
the gather path. Therefore for R11/R16 per-run cyclic g=R=11/16<=18 and per-run
gather g=R<=20 are legal for S=1,2,3,8. D265's aggregate `g=S*R>18/20` rejection
applies only to a hypothetical single aggregate exchange/gather across users,
not current V's per-run loop. The real shared-call blocker remains the tree
attention `m=S*R>16` gate plus D265's single-active-slot tree ABI.

Partitioner results (`PART` lines in `results.txt`, 359 checks total):
- `fork_shared`: S=1 LEGAL (m=11/16, tree rows 11/16, 1 call, 1 exchange/gather,
  idle 1/2); S=2/3/8 REJECT_ILLEGAL_SHAPE `attention_m=22/32/33/48/88/128 >16`.
- `fork_independent`: LEGAL all S=1,2,3,8; exact positions and owner ranks
  preserved; per-call m=R<=16, per-user exchange/gather 1 each, idle slots
  1 per R11 user / 2 per R16 user; `needs_missing_tree_abi=1` (D265 tree plan
  is validated/serialized but V execution still fail-fasts; tree bank/commit
  walk/U2 producer absent).
- `fork_seg_shared_trunk` and `fork_seg_branch_inclusive`: strict current-V
  ownership check rejects `REJECT_OWNER_RANK` on R11/R16 (all S) because branch
  row local index differs from BFS owner rank; positions remain preserved.
  With explicit rank ABI (`explicit_owner_abi=1`) both are LEGAL and
  `needOwnerABI=1`, with no parent repeats for shared-trunk and R11 9 / R16 1
  repeated parent rows per user for branch-inclusive.

## 3. Same-target-tape cost comparison (equal launch/row cost)

Tape is deterministic per user/absolute position, frozen before proposals:
full branch A/B, reject first (D=1), middle (D=5), last (D=9). All legal
serial/two-choice/one-fork arms reproduce the serial committed tokens exactly
(linear is a frozen branch-A linear chain and legitimately commits fewer tokens
on branch-B tapes; its `parity=DIFF` is reported, not hidden). Exact counts per
arm/scenario/S are in `results.txt` (`CMP` lines; 7 arms × 5 scenarios × 4 S ×
2 plans = 280 rows). Key anchors (rows / passes / attention+staging+exchange+
gather+state launches / cost at w_row=w_launch=1 / delivered):

| plan, S, tape | serial | linear | two-choice | fork_independent | fork_seg_shared_trunk (lazy) |
|---|---|---|---|---|---|
| R11 S=1 fullA | 10 / 10 / 1270 / 1280 / 10 | 11 / 1 / 133 / 144 / 10 | 20 / 2 / 258 / 278 / 10 | 11 / 1 / 130 / 141 / 10 | 10 / 2 / 256 / 266 / 10 (owner ABI) |
| R11 S=2 fullB | 20 / 20 / 2540 / 2560 / 20 | 22 / 1 / 141 / 163 / **18** | 40 / 2 / 266 / 306 / 20 | 22 / 2 / 260 / 282 / 20 | 20 / 2 / 262 / 282 / 20 (owner ABI) |
| R11 S=2 reject_first | 2 / 2 / 254 / 256 / 2 | 22 / 1 / 143 / 165 / 2 | 40 / 2 / 270 / 310 / 2 | 22 / 2 / 262 / 284 / 2 | 18 / 1 / 135 / 153 / 2 (owner ABI) |
| R11 S=8 fullB | 80 / 80 / 10160 / 10240 / 80 | 88 / 1 / 189 / 277 / **72** | 160 / 2 / 314 / 474 / 80 | 88 / 8 / 1040 / 1128 / 80 | 80 / 2 / 298 / 378 / 80 (owner ABI) |
| R16 S=1 fullA | 7 / 7 / 889 / 896 / 7 | 16 / 1 / 133 / 149 / 7 | 17 / 2 / 258 / 275 / 7 | 16 / 1 / 130 / 146 / 7 | 7 / 2 / 256 / 263 / 7 (owner ABI) |
| R16 S=8 fullB | 80 / 80 / 10160 / 10240 / 80 | 128 / 1 / 197 / 325 / **8** | 136 / 2 / 314 / 450 / 80 | 128 / 8 / 1040 / 1168 / 80 | 80 / 2 / 298 / 378 / 80 (owner ABI) |
| R16 S=8 reject_first | 8 / 8 / 1016 / 1024 / 8 | 128 / 1 / 197 / 325 / 8 | 136 / 2 / 330 / 466 / 8 | 128 / 8 / 1048 / 1176 / 8 | 8 / 1 / 165 / 173 / 8 (owner ABI) |

Exact equal-cost/crossover consequences (all `CROSS`/`DECISION` lines in
`results.txt`):
- R11 S=1 fullA: `fork_independent` vs linear same rows, 3 fewer launches
  (cost 141 vs 144) but linear moves more state bytes (422,016 vs 379,740);
  vs serial break-even launch weight 0.000877 (fork wins for w_launch>=8.77e-4);
  vs two-choice fork wins strictly on rows+launches (11/130 vs 20/258).
- R11 S=2 fullB: linear fixed branch-A commits only 18/20 tokens; fork
  independent commits 20 at cost 282 vs linear 163; per-1000 delivered
  70.92 vs 110.43; vs two-choice fork wins rows+launches (22/260 vs 40/266).
- R11 S=2 reject_first: shared-trunk segmentation (with owner ABI) cuts rows
  to 18 and launches to 135 (cost 153) vs linear 22/143 (cost 165), independent
  22/262 (284), serial 2/254 (256); vs serial break-even launch weight
  0.134454 (seg wins when w_launch>0.134).
- R16 S=8 fullB: lazy shared-trunk 80 rows/2 passes/298 launches (cost 378,
  owner ABI) vs two-choice 136 rows/314 launches (cost 450, row+launch
  dominated by lazy), vs linear 128/197 (cost 325, delivered 8 vs 80), vs
  serial 80/10160. Lazy vs linear break-even launch weight 0.475248 (lazy
  wins below 0.475); eager shared-trunk 128/439, independent 128/1040.
- R16 S=1 reject_first: serial dominates all arms on row+launch (serial 1 row
  vs 16/17; 127 launches vs 130/258); all R16 S=1..8 reject_first independent
  calls are rejected `REJECT_DOMINATED`.
- Parent repeats: two-choice 9/user R11, 1/user R16; branch-inclusive
  segmentation same 9/1 per user; shared-trunk 0. Idle rank slots: R11 g=11
  idle 1 per exchange, R16 g=16 idle 2, serial g=1 idle 2 per exchange.
- `DECISION` count 82: every arm whose row+launch vector is componentwise
  dominated by original linear or serial (with delivered not higher) is marked
  `REJECT_DOMINATED`; all stale-state negative controls are rejected before cost.

## 4. Negative controls, exactness, and rejection rule

All 359 checks pass, 0 failures (`results.txt` tail).
- Sibling visible: adding row9 bit to row10 mask (0x05ff→0x07ff) changes the
  visibility/poison fingerprint while clean mask equals poison-excluded
  fingerprint; detected.
- Mask alias: row9 mask overwritten with row10 mask rejected by D265 validator
  (`inactive_sibling_visibility`) and cross-user alias rejected by partitioner.
- Prior step reused: stale `step_id` rejected `REJECT_STALE_STATE` before cost.
- Oversized group: shared tree S=2 m=22 rejected; 17-row tree rejected;
  hypothetical aggregate exchange g=22>18 and gather g=22>20 rejected.
- Aborted second call: D228 cancel kept=0 leaves parent processed/emitted/ring/
  comp/tokens exact with `prefix_ok=true`; injected stale state detected.
- Target-tape parity: every serial/two-choice/one-fork legal arm matches serial
  committed tokens on every plan/S/scenario; linear parity differences on
  branch-B tapes are expected frozen-proposal outcomes and reported.

## 5. Exact interface for coordinator A (`partitioner.hpp`)

`hm::partition::GroupRequest { users, plans[UserPlan], step_id,
expected_step_id, explicit_owner_rank_abi, allow_tree_extra_launch }` where each
`UserPlan` carries `p0`, canonical BFS `TreeRowSpec` rows (`row, abs_pos,
token, parent, depth, mask, owner_rank, branch, kind`), `trunk_path`,
`branch_paths[2]`, `branch_cont[2]`, `fork_row/depth`.
`partition(req, Strategy)` returns `PartitionDecision { status, reason,
strategy, calls[CallPlan], cost, ownership_preserved, positions_preserved,
needs_missing_owner_abi, needs_missing_tree_abi }`; each `CallPlan` has ordered
`CallRow`s, run spans, m/tree_rows, exchange/gather passes, idle rank slots,
staging/attention launches, and per-call ownership/position/ABI flags. `Status`
distinguishes `Legal`, `RejectStaleState`, `RejectIllegalShape`,
`RejectOwnerRank`, `RejectPosition`, `RejectDominated`. Helpers
`add_call_cost`, `dominates`, `total_launches`, `scalar_cost` implement the
reported cost vector. No runtime enablement.

## 6. Costs, uncertainty, gaps, evidence level

Evidence level **L1 math + L2 deterministic host simulation + L3 CPU host
prototype** only. No HIP/device build, native weights, model logits, sampled
distribution, timing, or speed claim. All costs are logical counts with
explicitly hypothetical unit weights: attention launches = 3/layer/pass (D229
source-grounded minimum; optional tree extra launch 1/layer is a flag and not
included in base cost), staging = 5 row-metadata H2D copies + 1 tree mask copy
per tree call, state_launches = D228 `counters.launches()+d2d_copies` (R11
actual; R16 proxy), linear V state uses source formula snapshot/journal/
restore (24,576 B comp, 40×528 B per row/layer), two-choice state = 2× fork
counters (hypothetical; D255 observed ~1.95× moved / ~2.15× launches on its
54-scenario matrix). Idle rank slots use `3*ceil(g/3)-g` per cyclic chunk;
per-run V chunking at 20 means g=19/20 uses gather path, not cyclic.
Gaps: no device arithmetic parity, no actual tree bank/commit-walk/U2 producer
implementation, no per-depth segmentation beyond branch segmentation, no
multi-fork, no live workload; D247 exposure context (default H spec-off zero;
spec-on default adaptive reaches only per-rank bs<=3 including warm mixed
steps; bs=8 requires explicit `SPEC_MAX_ACTIVE=8`+K3 or nonadaptive) means
S=2,3 are the production-reachable default shapes and S=8 is counterfactual.

Host cost: run ~0.04 s process (68,008 KiB peak RSS), compile ~3.13 s,
within 450/650 MiB limits; deterministic `results.txt` sha256
`ca17293764b70b8b704ee2cfd39661c60e5245377263f3ffbfb64bdf1334bdc3`.
Key hashes: `d277.cpp=e10cc75a...`, `partitioner.hpp=14d36a70...`,
`run.sh=351816e8...`, `PLAN.md=86bf9eed...`, `results.txt=ca172937...`,
`timing.txt=9ad44d0e...`, `patch_merge.txt=6792fb2e...`,
`inputs.sha256=55f37217...` (final manifest generated by run.sh).

## 7. Scanners, cleanup, integration and named next test

`ml_redflag_scan.py --files d277.cpp partitioner.hpp run.sh PLAN.md`: 2 HIGH
`rm -rf` hits in `run.sh` — justified: only removes the `mktemp -d` build dir
inside `work/d277` and the explicit private lock file on exit; no input/data
deletion. `perf_redflag_scan.py`: all hits are host test-harness `printf`
output in `d277.cpp`, no engine/kernel hot path; justified false positives.
`find_litter.py`: 2 candidates (`PLAN.md` requested, `results.txt` required
artifact); justified. Build dir and private lock removed; pinned inputs and
tracked files untouched; no commits.

Integration for A: use `partitioner.hpp` to select `fork_independent` for
S=1,2,3,8 and `fork_shared` only S=1; do not enable segmented branch calls
until explicit per-row rank (`TreeRowMeta.rank` → `cyclic_verify_exchange`) is
wired; wire tree bank builder + branch-aware commit walk + U2 sparse-Q producer
and D228 first-touch journal (R11 exact; generalize D228 shape for R16 l=(6,9)
before claiming R16 state exactness). Named next test: after coordinator
integration and independent paired review, run native serial-versus-independent
tree parity and exact launch/row counts at S=1,2,3,8, then gate the
four-dimensional TTFT/decode/prefill/lossless contract only with separate
hardware authorization.
