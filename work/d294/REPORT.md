# D294 REPORT — complete synthetic evidence survives one integrated path

Owner `work/d294` only, lock/core 2, one job, strict synthetic CPU. Coordinator F consumer.
[Local workflow details omitted.]
reports/patches/headers + d241/md6 + V runtime/src. All manifests/supplements verified rc=0
at start (d266/d272/d241/md6 supplements are empty files as noted; d263/d278/d289 supplements
nonempty, verified). No missing input. Originals untouched (base candidate in work/d294/base).

## Command / result
`bash work/d294/run.sh` → **rv=0, ~37 s wall, <450 MiB**, all under
`flock -x .../limits/2 taskset -c 2`, `ulimit -c 0 -f 16384`, `TMPDIR=work/d294/out`.

| stage | observed |
|---|---|
| composed candidate f20+D263+D278+D266 fuzz=0 | exact hashes: decision_capture `c0b843fa…`, spec_telemetry `648483df…`, forward `86f194b3…`, runtime_internal `68b1b983…`, prefix `d00991f4…`, spec `93b55306…` |
| integrated harness (real extracted patched source) | **cpp checks=5950 failed=0** (all D278 C++/formula/tuple scenarios kept) + **INTEGRATED cases=23 all as expected**** |
| independent verifier `src/verify_integrated.py` | **checks=108 failures=0** (statuses, key surface, words, frame `smp` 9-field, sharded honest draw0, mixed origins) |
| D263 controls on composed headers | 139/0 + JSON 26/0 (64KiB exact 61×1060, refused 65537, clamp, write-fail, determinism) |
| D278 smp controls | 551/0 + JSON 11/0 (max 1137≤1280, exact 65536, 65537 refused v1) |
| D289 full-score | 148/0, 36 cases (all 32 controls + 4 bench) |
| D272 fake-transport | 286/0 + mutation 20/0 |
| D266 lifecycle base vs patched | 124/0 vs 146/0, mem +13312 B |
| ordinary disabled bytes base f20 vs composed | byte-identical `9fe34897…f8d22` |
| two-edit guards (4 builds) | all flip paired case: NO_HISTORY→stage logits/sub history, NO_EVIDENCE/SMP-draw/COMMIT→EQUAL |

## Fixed comparison order (per-row binding for mixed slots)
1. **history_state**: ordered_inputs(7 meta fields) → active_mask → epoch(13: step_id,
   per-slot kv_generation, prefix_scope/start/end, token_end, cuts[7]) → full ordered
   history(header state/begin/end/owner + `[0,end)` words) → sampling_mode.
2. **rank_evidence**: exact split 43104/43104/43072, stride≥width (rank2 32-word padding
   ignored), affirmative 3-bit mask both arms; missing → UNKNOWN earliest rank.
3. **logits**: D289 `compare_arms` per row (fixed 1024-word chunks, uint32 bit compare,
   never fetch padding/missing); last shard rank2 local43071 + non-top local17 caught.
4. **selection_draw**: origin/path/chosen/sampled/draws/draw_id/relation/accepted/flags +
   pick prs/winner/winner_rank; null compared: one-sided known/unknown → UNKNOWN; sharded
   sample (origin2 path11 draws0 draw_id0) → **UNKNOWN selection_draw local5** (never fill 0).
5. **commit_cancel**: committed/cancelled/refused/finished/status + per-row ev/out token.

**First conflicting binding witness:** D289 `Observation` holds ONE `Epoch` and ONE `History`
for all rows; a real mixed-slot step has per-row (slot) epoch/scope and per-seq history, and
D272 `finalize_pick_batch` requires every `PickTrace` row `ranks_present==7`, which rejects a
valid all-sampled mixed batch (prepare placeholder prs=0, observed st=9). D294 binds epoch/
history per row and only calls D272 finalize on exchanged picks; all-sampled keeps rel=no_pick.
No production observer fabricated: all observations are parsed from actual emitted frames +
real patched SeqState/dec_picks.

## Required controls observed (aggregate only)
`int_equal_single` EQUAL words 129280; `int_equal_mixed_slots` EQUAL words 258560 (row0
greedy org1/out77, row1 sample org2/out99); `int_mid_prefix_flip` MISMATCH history 0/-1/1239
(5+mid1234) while tail-only digest [32000,33024) equal (baseline blind) and full D266 chain
differs; `int_last_shard_nonwinner` MISMATCH logits 0/2/43071 (top at rank0 local0);
`int_ordinal0_non_top_17` MISMATCH logits 0/0/17 with 40-row words 5,171,200; `int_legal_
all_zero_equal` EQUAL words129280 vs `int_rank_absent_all_zero` UNKNOWN rank_evidence 0/2/0
(same zero payload); `int_missing_gpu_draw` UNKNOWN selection_draw 0/-1/5 + frame smp
`[2,11,0,410,"0000…",0,3,0,1]`; one-sided draw MISMATCH local4; origin unknown side UNKNOWN
local0, origin diff MISMATCH local0, known draw diff MISMATCH local5; mixed slot epoch/scope/
mode/history MISMATCH row1 locals 1/2/0/8; `int_rejected_callback` MISMATCH commit_cancel
local2 vs accepted (event emitted once); `int_cancelled` MISMATCH local1; equal cancel EQUAL;
stage priority state<logits, logits<commit, evidence<logits verified; disabled config frame
byte-equal with hostile note and no `decisions`, off-chain stays 0.

## Byte / timing overhead (L2+L3, median of 3 CPU-time repeats incl clone+prep+compare)
- Actual patch bytes: DecisionRecord 336→360 B (+24 B `SampleTrace`); D278.smp JSON group
  ~61-77 B/row → observed decision JSON **622 B** mean / **628 B** max on real decoded rows
  (greedy+sampled); worst synthetic all-fields max **1137 B ≤ 1280**; exact 61×1060 = 65536 B
  line accepted, 65537 refused marker.
- D294 seam wrapper: `sizeof(IntRow)+sizeof(LogitGen) = 376+104 = 480 B/row` (no heap in
  comparator; logits generated on demand; frame bytes 2290 single-row, 3189 mixed 2-row).
- Compare: 1 row 0.27-0.30 ms, 8 rows 2.18-2.56 ms, 128 rows 35.7-37.1 ms (≈2.15-2.24 ns/word
  two arms, ~132 MB read at 128 rows); fixed D289 workspace 8192 B + 24 B Result; D266 structs
  +13312 B/engine; D272 log 1544 B stack, 0 wire bytes.

## Gaps / next for F
L2 extracted-source + L3 host; no HIP/engine build/real weights; synthetic sessions not
qualified; sharded residual draw still host-invisible → UNKNOWN by design; D289 single-Epoch/
History binding needs per-row wrapper (or schema v2 per-row slot state) before production;
next: wire per-row epoch/history adapter + D272 filtered finalize into capture, rerun this
suite + real unfused/sampled capture.
