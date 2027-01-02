# D315 report: minimal R11 caller position/ancestor validation and later position failures

**Decision for coordinator A.** A minimal caller validation is buildable without widening
`StepPlan`, `hm_step_batch_t`, or the plan wire ABI. For the fixed one-fork R11 topology,
depth/parent/ancestor-mask/owner-rank tables are constants. The existing 64-bit
`StepPlan.tree_lo/tree_hi` fields, already serialized at `engine.cpp:1513-1514,1610-1611`
and copied from `hm_step_batch_t.tree_mask_lo/hi` at `engine.cpp:1737-1738`, carry a fixed
R11 topology/owner-rank seal (`tree_lo=0x52313101`, `tree_hi=0xa5a99e5d`). The standalone
validator in `d315.cpp` and the proposed `r11_caller_delta.patch` (forward.cpp only, no
struct or wire change) accept legal R11 rows at `forward.cpp:2826` by checking
`abs_pos=p0+depth`, the fixed parent/ancestor-mask closure, owner-rank census/table,
distinct sibling leaf tokens, stale history/anchor, and context span `p0+9<HM_CONTEXT_MAX`.
Linear plans keep the original row predicate; R16 and shared calls remain refused.

**Important integration boundary.** `r11_caller_delta.patch` is a caller validation delta
only, not runtime enablement. The fixture executes the real caller preconditions in source
order and then inventories later position consumers in the four assigned V files. The
first later executed position consumer that changes bytes after line 2826 is the Engram
row-history loop (`forward.cpp:2928-2944`, sibling row 9 enters row 10's history). The
first KV state failure is layer 0 window/ring row order (`forward.cpp:1164,1181,1190`,
row 10 maps to `p0+10` instead of `p0+9`, leaving sibling A at the canonical leaf slot).
Compression layers hit an exact count failure at odd `p0=127` (`gcount=6` vs `5`,
`index_n=69` vs `68`) and parity/record-slot sibling leaks at `p0=126/127/128`. Greedy
verification on branch-B full accept accepts 9 rows instead of the tree path's 10. The
patch must not be merged alone as an execution path; pair it with the later fixes or keep
a fail-fast until they land.

All results are L1 math + L2 host simulation + L3 CPU fixture only. No kernel, HIP build,
runtime enablement, weights, hardware, transport or inference speed claim.

## 1. Inputs and accessibility

At outset all referenced inputs were accessible and all archived input manifests passed
`sha256sum -c --quiet` (exit 0):
- `Q/d296`, `Q/d277`, `Q/d265`, `Q/d255`, `Q/d228` (all files pinned in `inputs.sha256`).
- `V/runtime/src/engine.cpp`, `forward.cpp`, `runtime_internal.hpp`, `spec.cpp`
  (hashes `eb9c89ef...`, `49c99a73...`, `aeea9068...`, `3c601545...`).
- Common briefs/dispatch (`wave-b.md`, `wave-c.md`, cycle and compare-v1 briefs,
  `review policy`, `frontier.md`, `events.md`, `dispatch/d315.md`).

No referenced input was missing. No other workspace, weight, payload, service, target or
private log was read. `inputs.sha256` pins 61 read-only files and is verified before and
after execution by `run.sh`. Pinned V was not edited; no commit was made.

## 2. What was built

Artifacts in `work/d315`:
- `d315.cpp`: standalone C++20 host fixture. Includes pinned D265 source with its main
  renamed, pinned D296 `r11_bridge.hpp`, and pinned D228/D255 headers through the bridge.
  It contains a faithful V `StepPlan`/`SeqState` subset with no new tree fields, the
  source-transcribed caller precondition, the fixed R11 validator/seal, negative controls,
  accepted-path state commits through pinned D228 `run_fork_transaction`, the later
  position consumer inventory, compression page boundary tests, and K2/K3 comparison.
- `r11_caller_delta.patch`: proposed source delta to `V/runtime/src/forward.cpp` only. It
  adds an anonymous helper with the fixed R11 topology/rank seal and replaces the
  `run.p0+run.count`/linear row check at `forward.cpp:2824-2827` only for a sealed R11
  plan; every other plan follows the original predicate. It uses existing `tree_lo/hi`
  fields and adds no struct fields, plan words or wire changes.
- `run.sh`: lock 8 / core 8 runner with required ulimits/env, input and manifest checks,
  patch dry-run, isolated build directory, deterministic `results.txt`, `timing.txt`,
  post-run checks, build cleanup and manifest generation.
- `PLAN.md`, `inputs.sha256`, `results.txt`, `timing.txt`, `REPORT.md`, `manifest.sha256`.

## 3. Source-bound caller predicate and validation

`d315.cpp` checks 79 exact source anchors in the four pinned V files. The key source
order for R11 at `forward.cpp:2756-2833` is:
1. `2764-2765`: multi-slot `valid_spec_batch` (engine.cpp:1568-1596).
2. `2766-2770`: single-slot spec rows and `rows[i].token_id == spec_drafts[i-1]`.
3. `2778-2779`: `slot.deferred` refusal.
4. `2822-2823`: `Run` construction and `run.p0 == seq.processed`.
5. `2824`: row-count context check `p0+count > HM_CONTEXT_MAX`.
6. `2826`: linear `abs_pos == run.p0 + k - i`.

Observed unchanged-V result at `p0=126/127/128`: all preconditions before 2825 pass (10/10
draft alignment, not deferred, processed=p0); the first rejection is
`forward.cpp:2826` row 10 with `abs_pos=p0+9` vs expected `p0+10`. This reproduces D296's
stated edge exactly for all three frames.

Fixed R11 validation (`validate_r11_candidate` / patch helper):
- Recognizes only the sealed 11-row single-slot spec-verify plan with no image rows.
- Requires slot kind=0, not deferred, slot pos=p0, token_count=11, no row kind/slot drift,
  tokens `< kVocab`, row 1..10 tokens equal `spec_drafts[0..9]`.
- Checks fixed depth table `{0,1,2,3,4,5,6,7,8,9,9}`, so `abs_pos=p0+depth`; sibling rows
  9 and 10 share `p0+9`; parent position equals child position minus 1.
- Checks fixed parent table `{-1,0,1,2,3,4,5,6,7,8,8}` and exact ancestor+self masks
  `{0x001,0x003,0x007,0x00f,0x01f,0x03f,0x07f,0x0ff,0x1ff,0x3ff,0x5ff}` (121 meaningful
  bit positions, 22 B `uint16_t` storage). No ancestor omission, inactive sibling bit,
  alias, bit11 width overflow, or sibling token duplicate is accepted.
- Checks owner ranks `row%3` with census 4/4/3 and the seal value
  `tree_hi=0xa5a99e5d` over depth/parent/mask/owner tables. Seal tamper falls back to
  the unchanged linear predicate and is rejected at row 10, never accepted.
- Checks stale history: `seq.processed==p0`, `history.end>p0`, `history.at(p0)` and
  `anchor` equal row 0 token. Stale processed is rejected earlier at line 2823.
- Checks context span `p0+9 < HM_CONTEXT_MAX`; `p0=1048566` is legal for the tree
  (max position 1048575), while `p0=1048567` is rejected. The unchanged line 2824 would
  reject `p0=1048566` because it uses row count 11 (`1048577`).

Patch semantics: `r11_path_plan(plan)` matches only the exact seal and 11-row shape. For
a sealed R11 plan, line 2824 uses `p0+kR11MaxDepth` and calls `valid_r11_path_run` before
the row loop; the row loop keeps `seq_id` checking and skips only the linear abs_pos
predicate for sealed R11. For every non-sealed plan, including legal linear 16-row plans,
the original context and linear abs_pos checks are unchanged. R16 with no seal still
rejects at row 2 (`abs_pos=p0+1` expected `p0+2`); R16 with an attempted R11 seal does not
match the 11-row shape and remains refused. Shared S=2 R11 (22 rows) fails
`valid_spec_batch` at line 2765 row 10 and also m=22>16 at the attention tree gate.
Patch dry-run on the pinned forward.cpp succeeded (`patch_dry_run=ok`).

Rank seal caveat: `tree_hi` is a topology/format/rank discriminator and checksum, not a
cryptographic MAC. V has no per-row owner field in `StepPlan`; cyclic verifier ownership
is implicit from row order, and validating the canonical 11-row BFS order fixes the
owner sequence 4/4/3. The D265 metadata view checks explicit owner/mask mutations in the
fixture.

## 4. Caller controls and negative mutations (all observed)

`results.txt` ends `CHECKS total=122 failures=0`.
- Caller precondition: unchanged V rejects R11 at line 2826 row 10 for p0=126/127/128;
  sealed validator accepts with 178 instrumented checks and legal progression
  `{p0..p0+8,p0+9,p0+9}`, parent+1, max span 10.
- Linear preservation: K2/K3 single-slot plans accepted by both unchanged and
  seal-enabled paths; linear multi-slot plan passes `valid_spec_batch`; linear 16-row
  plan is accepted as linear and not misread as R16.
- R16 refused: unchanged row 2; attempted R11 seal rejected as `REJECT_R16`.
- Shared S=2 R11 refused: `valid_spec_batch` false at row 10, m=22>16, validator
  `REJECT_SHARED`.
- Deferred slot rejected line 2779; draft mismatch rejected line 2769 row 10.
- Position/parent mutations rejected: row 10 linearized `p0+10`; row 5 shifted to
  `p0+6`; row 10 parent changed to 9; row 6 parent skipped to 4; parent-position check
  rejects before topology.
- Ancestor mutations rejected: row 10 mask ancestor omission `0x5ff -> 0x1ff`; row 10
  sibling leak `0x5ff -> 0x7ff`; row 9 alias `0x3ff -> 0x5ff`; bit 11 mask width.
- D255 7x8 packed mask ABI independently rejects R11 row 8 mask `0x1ff` (pack returns 0);
  11 rows need 121 mask positions / 22 B.
- Owner/seal mutations rejected: row 10 owner 0; swapped owners rows 9/10; seal bit
  tamper and missing seal both fall to linear row-10 refusal.
- Stale history rejected: processed mismatch line 2823; history token at p0 changed;
  anchor changed; history_end truncated; tree prefill duplicate position rejected at
  line 2867 row 10.
- Sibling token duplicate rejected shape row 10.
- No validation was bypassed or weakened to make any negative control pass.

## 5. Accepted path commit at p0=126/127/128 (pinned D228/D296)

`commit_case` uses pinned D296 `walk_r11` and `commit_r11`, which calls pinned D228
`run_fork_transaction`, then compares every state byte against the serial append oracle
(40-layer ring, comp state, page table/pages, live payload records, `eng_hist`,
`pos_tokens`, `emitted_tokens`, processed/emitted/anchor/finished, pool refs/free).
All 18 commit cases at p0=126,127,128 are exact (`diff=exact`):

| p0 | scenario | kept | moved B | launches | copied B | alloc/release | result |
|---:|---|---:|---:|---:|---:|---:|---|
| 126 | full accept B | 10 | 384,012 | 2 | 71,696 | 1/0 | exact; ring slot 7, page1 rec 199 winner B != loser A |
| 127 | full accept B | 10 | 379,740 | 2 | 70,628 | 1/0 | exact; ring slot 8, page1 rec 200 winner B != loser A |
| 128 | full accept B | 10 | 384,008 | 2 | 71,696 | 1/0 | exact; ring slot 9, page1 rec 201 winner B != loser A |
| 126/127/128 | full accept A | 10 | (control) | (control) | (control) | (control) | exact serial state |
| 126/127/128 | late failed sibling | 9 | (rollback) | (rollback) | (rollback) | (rollback) | exact; leaf ring=parent bytes, leaf record zero, both leaves evaluated |
| 126/127/128 | cancel kept 0 | 0 | (rollback) | (rollback) | (rollback) | 1/1 | exact parent state, page1 released |

The full-B moved/launch/copied counters match the archived D296 table for the same
three frames exactly. Publication checks confirm path positions are `p0..p0+9` with the
shared root once, no `p0+10` entry, winner-only ring/page/comp parity bytes, and loser
sibling bytes absent from live state. These are D228 host-model logical counters, not
device traffic or timing.

## 6. Later position consumer inventory and next exact failure

All consumers below were read in the assigned four V files; 19 inventory entries are
printed in `results.txt`. "Next failure" tests assert the pinned V formula fails, not
that R11 succeeded.

| id | source (V/runtime/src) | R11 issue / observed witness | disposition |
|---|---|---|---|
| engine_builder | engine.cpp:1568-1596,1878-1891 | builder emits `abs_pos=start_pos+k`, no tree fields; R11 needs internal producer. deferred possible at 1878. | pre-caller gap; not patched |
| row_pos_staging | forward.cpp:2906 | `pos[r]=rows[r].abs_pos` is per-row correct. | safe at staging only |
| specpages | forward.cpp:2846; runtime_internal.hpp:1713-1726 | SpecPages uses rows=11 vs position span 10; p126/127/128 equal (page1), p118 and p246 overcount one page, p1048566 gives page 8192 (OOB) vs 8191 valid; rollback keep=0 at start=0 underflows to 33554432 > 8191. | next after caller; needs span fix |
| prefill_history | forward.cpp:2865-2867 | row index `i` and `history.end == abs_pos+1` assume linear; a tree prefill at p0=126 rejects row 10 line 2867. | exact error for tree prefill; decode skips loop |
| engram_history | forward.cpp:2928-2944 | sequential `eng_hist_step` over all BFS rows inserts loser row 9 into row 10 history; prefix capture `pos[r]+1==end` fires twice at same abs_pos. Fails p126/127/128 row 10. | **first later source-order failure** |
| window_ring | forward.cpp:1164,1181,1190,1252 | row 10 linear position `p0+10` vs canonical `p0+9`; row 9 loser writes canonical slot 7/8/9, winner B writes extra slot 8/9/10; w_end `p0+10` vs max `p0+9`; ensure_pages row span. | **first KV state failure** |
| compression_groups | forward.cpp:1195-1196,1212,1235 | gcount uses `(p0+cnt)/2-p0/2`; at p0=127 gcount=6 vs canonical 5; compression_step gets 11 rows at contiguous p0; fill_group_bounds linear groups. | exact count failure at p127; leaks at 126/128 |
| compression_pages | forward.cpp:1207-1210,1252,1262,1266; runtime_internal.hpp:1713-1719 | `spec_comp_save` row-index save; page ensure/used_pages use row count; row10 full record index 200/201/202 vs canonical 199/200/201 (row9 loser occupies canonical full record); parity last rows differ; p127 index_n=69 vs 68; p118/246 extra page. | page/compression boundary failure |
| attention_tree | forward.cpp:1357,1404,1446,1460; spec.cpp:451 | `pa.tree=nullptr` (3 explicit plus multi zero-init); no uint16 ancestor mask reaches kernel; row10 canonical mask 0x5ff excludes sibling 9 but linear visible mask 0x7ff includes it. | sibling KV visibility leak |
| attention_window_batch | forward.cpp:1324-1330; runtime_internal.hpp:1829-1853 | `win_span` uses w_end=p0+10 (11 positions vs 10); AttentionBatch `end=p0+count` and `groups=end/cr` =69 vs 68 at p127 (shared/multi path; single slot bypasses batch append). | later bank/count mismatch |
| index_query | forward.cpp:1063,1303 | `(p0+cnt)/cr` gives n=69 vs canonical 68 at p127; near threshold p0=1015 V enables idx_q (513>512) while canonical is 512 (not >512). | index count boundary |
| index_queries_dist | forward.cpp:723-726 | per-row abs_pos correct; `lengths[count-1]` assumes nondecreasing positions. R11 depths are nondecreasing, so safe for this shape only. | safe note |
| headrows | forward.cpp:3042-3048; runtime_internal.hpp:871-900 | valid R11 needs flags=3 on all rows so head.size=11=rows; removing emit flag on leaf gives head.size=10 != rows and exact E_PROTOCOL line 3048. | validation preserved |
| verify_mode | forward.cpp:3067-3070 | greedy passes; sampled R11 with no sparse-Q (10 rows) returns SpecVerifyMode::Missing and exact E_PROTOCOL line 3070; U2 sparse-Q producer absent. | exact returned error (sampled) |
| verify_rows | forward.cpp:3063-3238; runtime_internal.hpp:1664-1669 | `drafts[r]` and `greedy_commit_count` are row-linear; branch-B fork target token 1 differs from row 9 draft token 0. | branch-dependent commit mismatch |
| greedy_commit | forward.cpp:527-547,3090 | branch-B full accept flat accepts 9 rows vs tree kept 10, drops leaf/bonus; branch-A full accept coincidentally accepts 10 (control). | exact commit failure |
| rollback | forward.cpp:3240-3278; runtime_internal.hpp:1713-1726,1207-1210,3255 | valid_rows row-prefix and `run.row0` journal/comp restore; kept=9 restores 2 assumed positions vs canonical 1; full branch-B prefix row 9 token0 differs from winner row10 token1; processed offset 136 vs 137. `spec_valid_rows(11,0)=1` cannot express cancel. | rollback/state leak |
| mtp_predecessor | forward.cpp:3021,3290,2258,2224-2258,2962-2985; spec.cpp:298-318 | `mtp_seed`/`save_predecessor` use `run.row0+valid_rows-1` (row9 loser vs winner row10); prefix capture `run.row0+end-p0-1` maps to row9; dspine2/yoco spans use row0/count. | branch sibling predecessor leak |
| targetbatch_prompt | forward.cpp:1831; runtime_internal.hpp:1898-1912 | `TargetBatch`/`prompt_projection`/`prompt_shape` index rows by row number; row10 maps to 137 vs canonical 136 if sliced/prefill; single-tile decode kind0 does not cut. | latent slice error |
| verify_collective | forward.cpp:2383,3203,3213 | run.count=11>9 skips sharded unfiltered Q; cyclic g=11<=18 and gather=11<=20 legal; sparse-Q producer absent. | shape note |

Next exact failures exposed as tests:
- **Source order after line 2826:** `forward.cpp:2928-2944` Engram row history includes
  loser sibling row 9 in row 10's history at p126/127/128.
- **KV state:** `forward.cpp:1164-1190` window ring row mapping first mismatches at row
  10 (`p0+10` vs `p0+9`); canonical leaf slot receives loser row 9.
- **Compression page boundaries:** at p127 `gcount=6` vs 5 and `index_n=69` vs 68; at
  p126/127/128 full compressed record index differs and parity last rows differ; page
  spans overcount at p118/p246 and OOB at p1048566; p254/255/256 page-256 seam shows
  the same parity/record leak with count delta only at odd p255.
- **Returned error path:** sampled R11 without U2 sparse-Q returns `HM_ENGINE_E_PROTOCOL`
  at `forward.cpp:3070`; greedy branch-B full accept completes with accepted=9 vs kept=10
  from flat commit at `forward.cpp:527-547,3090`.
- **Rollback/predecessor:** branch-B row-prefix rollback and MTP/predecessor saves pick
  loser row 9 instead of winner row 10.

No check was bypassed to force a success path. The fixture only checks that the pinned V
formulas produce these exact failures.

## 7. Added work vs ordinary K2/K3 (projected vs actual)

**Projected from source arithmetic (L1/L2, not device timing):**

| arm (same 10-token branch-B path) | passes | scheduled rows | committed | unused | attention launches | staging | exchange | gather | idle rank slots |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R11 one tree call | 1 | 11 | 10 | 1 | 120 | 6 | 1 | 1 | 1 |
| linear K2 | 4 | 12 | 10 | 2 | 480 | 20 | 4 | 4 | 0 |
| linear K3 | 3 | 12 | 10 | 2 | 360 | 15 | 3 | 3 | 6 |

**Actual measured in this host fixture:**
- Caller validation checks (instrumented conditions/rows): R11 seal + D265 metadata
  178 checks / 11 rows; linear K2 12 checks / 3 rows; linear K3 14 checks / 4 rows. R11
  validation is scalar host work only; it adds no row, launch, staging or collective.
- Host validation loop (7 interleaved trials, 20,000 calls each, all trials retained, no
  warmup discarded): R11 median about 55 ns/call vs K2 13 ns and K3 14 ns in the recorded
  run; this is host fixture timing and is not an inference speed claim.
- D228 accepted commit logical counters at p0=126/127/128: moved 384,012 / 379,740 /
  384,008 logic bytes, 2 state launches, copied scratch 71,696 / 70,628 / 71,696 B,
  alloc/release 1/0. These are host-model counters, not measured GPU traffic.
- Complete fixture process in the recorded run: about 0.03 s elapsed, peak RSS 46,316 KiB,
  compile about 3.85 s (all in `timing.txt`; timing varies by run).

Projected R11 saves attention launches (120 vs 480/360), staging (6 vs 20/15), collectives
(1 vs 4/3) and scheduled rows (11 vs 12) versus linear K2/K3 over the same 10 committed
tokens. The validation overhead is small in scalar operations compared with those
projected calls, but this fixture does not measure any device time and does not establish
a 3x whole-step gain. D296 archived V linear state byte model numbers were not re-run
here and are not claimed as independently verified by this study.

## 8. Gaps, uncertainty, limits

- No V execution, HIP compile, device traffic, native weights, logits, sampling law or
  sampled distribution parity. All V behavior is a source-transcribed CPU model with
  exact source anchors and pinned hashes.
- `YocoPlan` body is in schedule.cpp, outside the assigned four V files; only its call
  sites and arithmetic at forward.cpp:2951/2955/2962-2985 were inspected and listed.
- R11 fixed topology is the D265 synthetic shape; arbitrary future tree shapes need their
  own topology/ABI design, not this seal. D265 `tree_plan_abi.patch` remains the wider
  metadata proposal for general trees; it is not used or duplicated here.
- `r11_caller_delta.patch` is source-delta dry-run verified only; it was not compiled
  against HIP headers because no upstream/HIP build is allowed.
- The seal is a public topology/format checksum, not a cryptographic authenticator.
- Synthetic page/record/compression bytes from pinned D228 geometry are not real KV
  activations; exact state equality is host byte equality.

## 9. Integration and named next test for coordinator A

1. Keep `r11_caller_delta.patch` scoped to caller validation. Do not merge it as runtime
   enablement while later consumers remain linear; pair it with fixes for the inventory
   above or keep a guarded fail-fast after validation.
2. Next implementation target: path-specific position plumbing in the first failing
   consumers, in source order: Engram per-ancestor history (`forward.cpp:2928-2944`),
   window ring / compression group and page spans (`forward.cpp:1164-1266`), tree mask
   bank (`pa.tree`), branch-aware commit/rollback (`forward.cpp:3048-3294`), and
   predecessor/capture row mapping. Preserve D255/D265/D296/D315 negative controls.
3. Named next test for coordinator A: wire the minimal caller validator plus the fixed
   path consumers into a separate reviewed change, then run the same R11 fixture at
   p0=126/127/128 plus p0=118,246,254,255,256 and context edge 1048566/1048567; require
   exact serial state, sibling isolation, compression parity/record equality, linear
   K2/K3 non-regression, R16/shared refusal, and then only under separate hardware
   authorization gate native logits/state parity and the four-dimensional TTFT/decode/
   prefill/lossless contract. No runtime enablement or speed claim before that.

## 10. Reproduce, hashes, scanners and cleanup

Command: `cd work/d315 && bash run.sh` (re-execs under
`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/8 taskset -c 8`; verifies
inputs/manifests before and after; compiles with
`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`;
dry-runs the patch on a private forward.cpp copy; writes deterministic `results.txt` and
non-deterministic `timing.txt`; removes the build directory; writes `manifest.sha256`).

Deterministic result: `CHECKS total=122 failures=0`; `results.txt` hash is recorded in
`manifest.sha256` (repeated runs are byte-identical). Patch dry-run: `patch_dry_run=ok`.
Cleanup: build directory removed by trap; only requested artifacts plus manifest remain
in `work/d315`; pinned inputs and tracked files untouched; no commits. `find_litter.py`
on `work/d315` reports only requested `PLAN.md` and captured `results.txt` as expected
artifacts. `perf_redflag_scan.py` hits are host fixture `printf` output plus the required
`-DNDEBUG` release flag string in `run.sh`; no engine/kernel hot path exists.
