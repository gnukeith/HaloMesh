# D292 REPORT — D270 held-out outcomes through the source-bound D268 three-rank step

**Decision to coordinator A.** D270's equal-scheduled-row model was replaced with **equal
completed tasks** at one frozen D270 held-out eval task per family (`edit 500000`,
`code 510000`, `reason 520000`) run to identical stop `L=128` tokens on all arms (`S=3`
sequence slots, 3 ranks, gate on). The actual unchanged D268 `Replay::step` drove
production proposal shape, `pending_q_sparse`/draft consumption, verbatim
`verify_one_row`, journal/comp/page rollback, callbacks, and serial comparison. D270
held-out reachable outcome depths were frozen once (`frozen.txt` sha256
`e2ad315ad1ff407b597bb8f3dd0420aa0f3f897eaa1dee86d5e957c5d1204c81`) and replayed via
per-slot `miss_rel` (suffix miss steps via `no_propose`). Final full run:
`digest=e5e4d6aa8dea5df8 checks=60851 failures=0` on GCC 16.2.1 and Clang 23.1.8,
normalized output byte-identical, all 18 family×arm cases completing 384/384 tokens
and callbacks with serial/rank state exact. Mandatory early (`260`) and late (`118`)
rejections both observed. Real U2 two-choice and D270 `propose()` injection are
unavailable through D268's existing API; exact first missing API and tree refusal are
shown by executable `API_WITNESS`. No model speed/native parity claim.

## 1. Inputs, pins, accessibility

Outset check found **no missing referenced input**: `Q/d268` (+ `supplement.sha256`
and `inputs.sha256`), `Q/d270`, `Q/d225`, `Q/d260`, `Q/p8`, `Q/d247`,
`V=review/reference-v8/kernels/runtime/src` all present. `sha256sum -c --quiet` passed
at outset for d268, d270, d225, d260, p8, d247 manifests; d268 `supplement.sha256`
passed. `inputs.sha256` pins 88 read-only paths (briefs, all six packets, pinned
y21/y20 manifests/patches, all V runtime/src files); `run.sh` verifies it before and
after execution. Only designated inputs and own artifacts read/written. Pinned hashes:
`d268/caller.hpp` `d8a04adb…`, `d270/adapter.hpp` `28df8460…` (in manifest),
`d270/frozen.txt` `48f80e48…`, V `spec.cpp` `3c601545…`, `forward.cpp` `49c99a73…`,
`runtime_internal.hpp` `aeea9068…`, `engine.cpp` `eb9c89ef…`. D268's extractor
re-verified y21/y20 pins and V==y21 base hashes on every build.

## 2. What ran / exact command / artifacts

```sh
cd work/d292
bash run.sh        # verifies inputs+frozen pins, extracts slices, g+++clang++ build,
                   # runs --eval frozen.txt, normalizes/diffs, writes results.txt
# one-time freeze before evaluation: bash run.sh freeze (wrote frozen.txt)
```

Compile flags: `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math
-ffp-contract=off -pthread`; lock `cycle/limits/0` + `taskset -c 0`;
`ulimit -c 0 -f 16384`, runtime `ulimit -v 460800`, `TMPDIR=work/d292`; build/extracted
includes removed on exit. Observed full `run.sh` wall ~142 s (two compilers + two eval
runs); one eval binary wall `eval_wall_us=59,058,000` (59.06 s) including setup,
serial/state checks, controls and cleanup; per-case step loop `run_us` sum
`57,434,647.7` (57.43 s). Artifacts: `PLAN.md`, `REPORT.md`, `d292.cpp`, `run.sh`,
`frozen.txt`, `frozen.sha256`, `inputs.sha256`, `results.txt`, `manifest.sha256`.
Hashes: `results.txt` `6cac5ea1c3cefa42c01a235b1dea9dc2f5d09d163204af7c2c79c9abc106af23`;
`frozen.txt` `e2ad315ad1ff407b597bb8f3dd0420aa0f3f897eaa1dee86d5e957c5d1204c81`;
`d292.cpp` `af54cbaf2fe652990fe59ee53f6e813aae7b07bf3a03b0bd4ed5cfdcda10239f`;
`run.sh` `f57aabf71a9328ec160b03b8cb538fdd0b4d505b2c7ea01b3b4c3fed79638527`.

## 3. Frozen tasks and held-out outcomes (expected vs observed)

One D270 held-out eval seed per family (first eval seed in `Q/d270/frozen.txt`:
edit 500000, code 510000, reason 520000, task idx 0), same 16-token prompt history
for every arm/rank/slot, identical stop position `max_tokens=128`, `S=3` slots per
family run. Frozen schedules were computed before evaluation from D270
`adapter.hpp` target law/proposals for arms `ord, suffix, k2, k3, tc2, tc3`; each
schedule commits exactly 128 tokens/slot (`SUM` lines checked against parsed steps in
eval). D268 target is deterministic near-one-hot `T(seq,m)`, so every arm emits the
same `T` stream per slot; histories and stop positions are identical across arms.
D270's equal-1024-row model instead had unequal completed tasks/partial work (e.g.
code `ord` 8 tasks/1024 tokens vs `k3` 3 tasks/471 tokens + 87 partial; reason `ord`
8/1024 vs `k3` 6/881 + 113 partial). Here every family×arm case completed exactly 3
slots ×128 = **384 tokens, 384 callbacks, 0 partial**.

Per-step D268 observed checks (all cases passed, 0 failures): emitted tokens/slot ==
frozen `visited` and == `T(before+k)`; `plan_rows == S*rows`; `spec_verify == (rows>1)`;
`rollback_rows == S*(rows-visited)`; `rollback_slots == S` iff rejection;
`ring_restore_rows == S*min(rej,128)`; `comp_replays == S` iff rejection;
`verify_one_row_calls == S*visited` iff `rows>1`; `draws == S*visited` with per-slot
consumed draft index `r = 0..visited-1` in slot order and `verify_one_row == (rows>1)`;
callback event order/index/flags/token/step exact; final term `length`; per-step and
final `state_hash`, full stream and history vectors equal incremental serial model and
across all 3 ranks. Observed totals (`results.txt`):

| family | arm | steps | committed | rows sched | unsched rows | early | late | v1row | draws | rb slots/rows |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| edit | ord | 128 | 384 | 384 | 0 | 0 | 0 | 0 | 384 | 0/0 |
| edit | suffix replay | 68 | 384 | 402 | 18 | 0 | 2 | 246 | 384 | 12/18 |
| edit | k2 | 44 | 384 | 390 | 6 | 1 | 0 | 381 | 384 | 3/6 |
| edit | k3 | 33 | 384 | 396 | 12 | 1 | 1 | 384 | 384 | 6/12 |
| edit | tc2 replay | 82 | 384 | 735 | 351 | 47 | 23 | 384 | 384 | 210/351 |
| edit | tc3 replay | 75 | 384 | 891 | 507 | 40 | 7 | 381 | 384 | 204/507 |
| code | ord | 128 | 384 | 384 | 0 | 0 | 0 | 0 | 384 | 0/0 |
| code | suffix replay | 128 | 384 | 384 | 0 | 0 | 0 | 0 | 384 | 0/0 |
| code | k2 | 68 | 384 | 603 | 219 | 29 | 17 | 381 | 384 | 135/219 |
| code | k3 | 67 | 384 | 789 | 405 | 32 | 8 | 381 | 384 | 168/405 |
| code | tc2 replay | 67 | 384 | 594 | 210 | 27 | 18 | 381 | 384 | 132/210 |
| code | tc3 replay | 59 | 384 | 699 | 315 | 23 | 12 | 381 | 384 | 141/315 |
| reason | ord | 128 | 384 | 384 | 0 | 0 | 0 | 0 | 384 | 0/0 |
| reason | suffix replay | 94 | 384 | 453 | 69 | 6 | 3 | 159 | 384 | 30/69 |
| reason | k2 | 46 | 384 | 411 | 27 | 2 | 5 | 384 | 384 | 21/27 |
| reason | k3 | 38 | 384 | 456 | 72 | 6 | 0 | 384 | 384 | 27/72 |
| reason | tc2 replay | 63 | 384 | 561 | 177 | 23 | 13 | 381 | 384 | 108/177 |
| reason | tc3 replay | 58 | 384 | 684 | 300 | 23 | 9 | 381 | 384 | 129/300 |

Unscheduled work: `offers == dsched` in every row (e.g. edit suffix 198/198, code k2
399/399, edit tc3 666/666); no offered drafts left unscheduled. Scheduled-but-unused
rows (`unused = rows - committed`) equal rollback rows; zero in ordinary/code suffix
replay, up to 507/384 in edit tc3 replay. `D270` partial-task work is absent here.

## 4. Arm interpretation, unavailable modes, missing API

- **Ordinary**: D268 `spec_enabled=false` unchanged control, 128 steps/family, 384
  tokens, zero rollback/verify_one_row calls (count-1 target path), serial exact.
- **K2/K3**: D268 production proposal path with source-legal nondefault config
  `spec_enabled=true, adaptive=false, dspine2_k=2/3, multi_k=2/3, max_active=8,
  suffix_limit=0, min_cum_prob=0.30, mode=1, temp=1, top_p=1`. `DSPINE2_K` range
  1..8 and `SUFFIX_MAX_K` 0..512 verified in V `engine.cpp:1173,1176`. D270 held-out
  outcome depths were replayed by per-slot `miss_rel`; real D268 proposal shape
  (drafts/q sparse/pending count/plan rows) and `verify_one_row` consumption ran, but
  **replayed misses are forced acceptance schedules, not a real proposer**. K3 config
  matches D247 reachable `BATCH_SPEC_ADAPTIVE=0`/`DSPINE2_K=3`.
- **Suffix**: D270 suffix outcome schedule replayed on the K3 nonadaptive frame
  (`suffix_limit=0`) with D270 miss steps as `no_propose` ordinary rows (code suffix
  schedule had zero D270 suffix hits; edit/reason had 22/19). Separately, a **real D268
  suffix control** on a causal periodic-motif history (frozen edit palette motif
  repeated 3×, no future target oracle) executed actual `ngram_draft`: `SUFFIX_REAL
  hit=1 plan_rows=21 tokens=3 rb=3/18 v1row=0 draws=3 state=serial/ranks OK` — real
  suffix proposal shape 7 rows/slot, first rejection, 6 rollback rows/slot, one-hot
  verify path. D268 production suffix cannot reproduce D270's `cap=4` row shape
  (`suffix_min=4` needs 4+ drafts; production emits ≥5 rows) — explicit shape gap.
- **Two-choice U2 (TC2/TC3)**: **real U2 unavailable** in D268: `dspine2_mock`
  hard-codes one peak `30`/rest `-200` projection (`caller.hpp:1091-1110`) and
  `dspine2_select_token` derives q from that, while `d225::StepInput` has no external
  proposal/q/target hook. TC2/TC3 rows above replay D270 U2 outcome depths onto the
  D268 production K2/K3 frame; they are not a U2 proposer. Executable witness
  `API_WITNESS` shows V `verify_one_row` **can** consume a manually injected D270 U2
  sparse-q row (2 ids, q=.5/.5): `u2_verify_status=0 u2_verify_tok=113481
  u2_verify_acc=1`, proving compatibility at verification and isolating the missing
  caller integration API.
- **Best2 tree**: rejected executably for R=4/8/16 by actual `plan_ok` and
  `valid_spec_batch` (`tree_refused=3`); R=32 exceeds adapter attention limit 16
  (`tree32_R=32 tree32_limit=16`; V `attention.hip:385-386` / `pa.tree=nullptr`
  context from D270).
- **Exact first missing API**: `d225::StepInput` has no external proposal/ChainProp/
  q-row/target-law field (`step_input_proposal_hook=0 target_hook=0` via C++20
  `requires`), and `d225::Replay::step`/`make_plan`/`verify_commit_slot` only build
  from production `propose_batch`/`dspine2_mock`/`true_token`. No way to inject
  `d270::StepProposal`/`RowLaw` into the actual three-rank step without modifying the
  caller. This is the exact boundary between D268 and D270.

## 5. Actual nondefault configuration + controls

- Main configs above are source-legal nondefault runtime settings (spec on, adaptive
  off, explicit depths); report distinguishes them from stock H default spec off.
- **Adaptive control** (`adaptive=1,max_active=3,multi_k=2,dspine2_k=8,suffix_limit=0`,
  5 forced early-miss steps, code frozen prompt): observed total `plan_rows =
  9,9,9,3,3` (3 rows/slot then 1 row/slot after EMA/backoff shrink), serial/rank state
  exact, `ADAPTIVE_CONTROL … OK`. Shows D268 actual adaptive/backoff proposal state
  changes plan counts under replayed misses; D270's fixed-arm model does not include
  this, so adaptive schedules cannot match D270 rows without the same replay/API work.
- **Negative schedule detector**: forced miss with expected visited=3 gives
  observed visited=1 and `NEGCTL mismatch_detector=1` (detector fails closed on
  mismatch). Frozen schedule SUM lines and per-step sums are cross-checked; frozen
  file sha pinned (`frozen.sha256`) and verified before/after; inputs verified
  before/after; missing/corrupt frozen exits nonzero.
- Mandatory first/late rejections: 260 early (`miss=0`) and 118 late (deepest draft)
  observed across schedules; per-step rollback/ring/comp/pages and serial state
  checked. Edge: final clipping at `max_tokens=128` term length, no-propose suffix
  steps, code suffix zero-hit replay, ordinary zero-spec, U2 q verify witness, tree
  refusal, adaptive backoff.

## 6. Host cost (L3 only, no invented model rates)

All timing is host CPU-only mock near-one-hot target over full 129280-vocab
copy/verify; no device, HIP, RDMA, weights, tokenizer or client. `results.txt`
reports per-case full step sums and wall; representative observed host values
(µs unless noted):

| case | steps | step avg | step p99 | propose avg | prop→first cb avg | prop→first p99 | first event avg | step-loop run (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| edit ord | 128 | 19,459 | 25,492 | 1.81 | 9,156 | 12,067 | 9,158 | 5.78 |
| edit k2 | 44 | 14,277 | 17,725 | 617 | 8,418 | 10,671 | 9,035 | 1.76 |
| edit k3 | 33 | 18,250 | 19,936 | 805 | 9,038 | 13,881 | 9,844 | 1.45 |
| edit tc3 replay | 75 | 10,194 | 20,026 | 803 | 2,630 | 12,640 | 3,433 | 2.68 |
| code k2 | 68 | 10,350 | 16,901 | 622 | 3,334 | 10,735 | 3,956 | 2.44 |
| code k3 | 67 | 10,769 | 20,050 | 771 | 3,118 | 11,444 | 3,889 | 2.43 |
| reason k2 | 46 | 16,073 | 21,917 | 698 | 8,394 | 16,345 | 9,093 | 1.92 |
| reason k3 | 38 | 24,511 | 29,199 | 1,124 | 10,283 | 19,435 | 11,407 | 1.91 |

`prop→first = first_event_ns(rank0) - max_r propose phase ns` (approximate phase
boundary; excludes thread-start/barrier overhead; includes plan/parse/resolve/verify/
rollback/commit callback). Client receipt, target device work, RDMA and native
proposal rates are unknown, never zero. `run_us` includes case setup, serial model,
per-step checks and state hashing; eval wall includes all 18 cases + controls; full
`run.sh` ~142 s includes two compiler builds and two eval runs. No model tok/s claim.

## 7. Gaps, uncertainty, integration, named next test

- L1 math + L2 simulation + L3 host only; mock near-one-hot target and synthetic
  D270 laws; no native weights/device/Rust/HIP/RDMA, no client receipt, no sampled-law
  frequency claim, no native parity.
- Replayed K2/K3/TC2/TC3/suffix misses are **forced by `miss_rel`/`no_propose`** to
  match D270 held-out outcome depths; they do not implement a real D270/MA18 proposer
  and do not use D270 draft/q token values. Real D268 produced proposal shape/q was
  exercised only on the production mock projection; real suffix only on causal motif
  control (shape differs from D270 cap-4). Adaptive production schedules were not
  replayed across full D270 schedules (only 5-step control); adaptive/backoff changes
  rows under misses as observed.
- `DSPINE2_K=2` legality verified from source range; D247 specifically lists
  nonadaptive `DSPINE2_K=3` reachable, not a full D247 census for depth 2.
- **Integration for A**: use `work/d292` frozen tasks/frozen hash/results as the
  three-rank caller regression for future proposal APIs. **Named next test**: add the
  missing external proposal/target injection (e.g. `StepInput`/plan hook accepting a
  frozen `ChainProp` with `pending_drafts` + mapped `pending_q_sparse` rows and a
  target row-law callback, or a production U2-capable `dspine2_draft_batch` policy),
  then rerun these three frozen tasks and D270's full eval seeds with real proposal
  rows (including U2 q=.5/.5) and verify consumed index/rollback/serial plus native
  isolated dev A/B after paired review; no target/HIP work here.
