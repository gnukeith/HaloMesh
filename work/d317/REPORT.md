# D317 REPORT — exact multi-frame ordinal join for paired prefix replay

Owner `work/d317` only; lock/core 10; one job; coordinator F is integration owner and
[Local workflow details omitted.]
HIP/Cargo, target, hardware, real weights, or input edits. Evidence level: **L2 synthetic
simulation + L3 host execution of source-extracted patched f20 frames/headers**. Nothing
here is approved, qualified, or a speed/parity claim.

## 1. Inputs verified at outset (all accessible, none missing)

`Q/d307`, `d294`, `d289`, `d278`, `d263`, `d266`, `d272`, `d241`, `md6`, `d306`,
`cycle/pinned/f20`. Every named `manifest.sha256` passed `sha256sum -c --quiet`; nonempty
`supplement.sha256` files passed; f20 manifest SHA-256 is
`5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a`.
`out/inputs.sha256` binds 27 read-only inputs; `out/pins.sha256` binds the composed
F20+D263+D278+D266 candidate (decision_capture `c0b843fa…`, spec_telemetry `648483df…`,
forward `86f194b3…`). No other workspace opened; no input modified.

## 2. Command, result, exact cost

```bash
cd <isolated checkout>
bash work/d317/run.sh
```

`run.sh` verifies all input manifests, copies pinned `f20/candidate` into private
`work/d317/base/candidate`, applies D263+D278+D266 patches with `--fuzz=0`, extracts exact
source slices, builds with
`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`, runs
under `flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/10 taskset -c 10`
with `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d317/out`, then
runs `mutate_check.sh` (same lock/core) and writes `out/checksums.txt`.

Final run (`/usr/bin/time -v bash work/d317/run.sh`): **rv=0**, wall **61.09 s**, user
**57.36 s**, sys **3.42 s**, max RSS **495,868 KiB** including the g++ compile. Main
harness: **D294 integrated 23 cases / 5950 checks / 0 failed**, **D307 29 cases / 13350
checks / 0 failed**, **D317 37 cases / 31971 checks / 0 failed**; total main-harness cpp
checks **45,321 failed=0**. D307 elapsed 1.348 s; D317 elapsed **0.917 s** (917,363,822 ns),
harness peak RSS **334,524 KiB** (<450 MiB). Output folder ~720 KiB, logs ~20 KiB;
`out/d317_results.jsonl` 5,928 B. Synthetic frames/histories stay in memory and in
unlinked tmpfiles; artifacts contain only aggregate verdicts, coordinates, word/count
totals, sizes and timing — no raw scores, tokens, seeds, prompts, histories or frames.

Exact artifact hashes (stable source/input):
`src/d317_join.hpp 623d5408…581c1`, `src/d317_tests.hpp db96fcd8…c71c`,
`src/harness.cpp 4b8bb728…25bb`, `src/integrated.hpp 3f49d1ea…4513`,
`src/logit_compare.hpp 73560323…d480`, `src/rank_evidence_adapter.hpp 98afd961…5bc2d`,
`src/d307_tests.hpp 0cded5ab…6953`, `src/extract_sources.py 71eff0a3…329a2`,
`run.sh 0663ab7d…b943`, `mutate_check.sh 91575400…30e7`. Output hashes are in
`out/checksums.txt`.

## 3. Decision / falsifier and observed result

Hypothesis H1: joining actual multi-frame DecisionRecord JSON by exact key
`(run, seq_id, alloc_gen, ordinal, rank)` with `emitted_in_run == ordinal`, requiring all
three ranks and ordinal 0..N-1, and comparing **ordinal-major** returns EQUAL only when
every global ordinal has equal cumulative original history, prefix reuse claim, rank
evidence, bitwise three-shard logits, selection/draw, callback census, completion-after-step
and EOS evidence; otherwise it returns the globally earliest ordinal's genuine MISMATCH or
prior UNKNOWN at exact `(stage, sub, ordinal, rank, local)`.

Rival falsified: D307's single-step/local-ordinal=0 window and D294's stage-major
whole-arm comparison. The new join finds cold first divergence at global ordinal **165**
(rank 2, local 43071) and warm first divergence at global ordinal **120** (rank 0, local
17), preserves cumulative history and callback/completion evidence, rejects permutation/
duplicate/missing/rank-silence/reuse/EOS/frame-limit negatives, and returns an earlier
ordinal's logits difference before a later ordinal's state difference (D294 stage-major
would report the later state difference first). No false EQUAL, no false difference, no
wrong global coordinate observed.

## 4. Expected vs observed — all 37 D317 records

Coordinates are `verdict stage/sub/ordinal/rank/local`; `words` is fully-equal ordinals ×
129,280. `n1/n2/n3` are aggregate counts (frame counts, word/count totals or timings).

| case | observed |
|---|---|
| `d317_struct_sizes` | INFO none/-/-1/-1/-1 words=0 n=256/1216/96 |
| `cold_equal_166` | EQUAL none/-/-1/-1/-1 words=21460480 n=7/9/166 |
| `cold_equal_166_cost` | INFO none/-/-1/-1/-1 words=0 n=7/9/9349814 |
| `cold_equal_166_compare_ns` | INFO none/-/-1/-1/-1 words=0 n=57304459/166/166 |
| `cold_first_mismatch_165` | MISMATCH logits/logits/165/2/43071 words=21331200 |
| `warm_equal_121` | EQUAL none/-/-1/-1/-1 words=15642880 n=6/8/121 |
| `warm_equal_121_cost` | INFO none/-/-1/-1/-1 words=0 n=6/8/121 |
| `warm_first_mismatch_120` | MISMATCH logits/logits/120/0/17 words=15513600 |
| `cold_mismatch_164_negative` | MISMATCH logits/logits/164/1/1024 words=21201920 |
| `warm_mismatch_119_negative` | MISMATCH logits/logits/119/2/43071 words=15384320 |
| `permutation_equal_166` | EQUAL none/-/-1/-1/-1 words=21460480 n=7/10/166 |
| `repeated_seq_normal_joined` | INFO none/-/-1/-1/-1 words=0 n=166/166/16 |
| `repeated_seq_duplicate_negative` | UNKNOWN join/duplicate_key/40/1/0 words=5171200 |
| `repeated_seq_cross_run_equal` | EQUAL none/-/-1/-1/-1 words=1551360 n=2/2/12 |
| `repeated_seq_cross_run_mismatch` | MISMATCH logits/logits/3/0/17 words=1163520 |
| `missing_earlier_row_negative` | UNKNOWN join/missing_row/50/-1/-1 words=6464000 |
| `missing_rank_silence_negative` | UNKNOWN rank_evidence/rank_evidence/60/2/0 words=7756800 |
| `rank_evidence_missing_bit_negative` | UNKNOWN rank_evidence/rank_evidence/40/2/0 words=5171200 |
| `rank_progress_delayed_equal` | EQUAL none/-/-1/-1/-1 words=21460480 n=7/9/166 |
| `identical_prefix_claimed_reuse_mismatch` | MISMATCH history_state/reuse/0/-1/0 words=0 |
| `prefix_reuse_missing_history_negative` | UNKNOWN history_state/reuse/0/-1/0 words=0 |
| `history_original_early_flip_negative` | MISMATCH history_state/history/21/-1/25 words=2714880 |
| `callback_census_mismatch_negative` | MISMATCH callback/callback/30/-1/2 words=3878400 |
| `callback_shared_vs_independent_negative` | MISMATCH callback/callback/0/-1/0 words=0 |
| `completion_after_step_equal` | EQUAL none/-/-1/-1/-1 words=21460480 n=7/9/166 |
| `completion_missing_negative` | UNKNOWN completion/completion/70/-1/0 words=9049600 |
| `completion_status_mismatch_negative` | MISMATCH completion/completion/80/-1/1 words=10342400 |
| `eos_equal` | EQUAL none/-/-1/-1/-1 words=6593280 n=3/3/51 |
| `eos_hit_mismatch_negative` | MISMATCH commit_cancel/eos/50/-1/8 words=6464000 |
| `eos_id_param_mismatch_negative` | MISMATCH commit_cancel/eos/0/-1/7 words=0 |
| `frame_over_72_rows_negative` | UNKNOWN join/frame_limit/24/0/73 words=3102720 |
| `later_state_vs_earlier_logits` | MISMATCH logits/logits/10/2/43071 words=1292800 |
| `earlier_state_vs_later_logits` | MISMATCH history_state/history/10/-1/14 words=1292800 |
| `earlier_logits_vs_later_missing_row` | MISMATCH logits/logits/40/0/17 words=5171200 |
| `d317_frame_bounds` | INFO none/-/-1/-1/-1 words=0 n=72/50999/379 |
| `d317_illegal_frame_rows` | INFO none/-/-1/-1/-1 words=0 n=73/0/0 |
| `d317_total` | INFO none/-/-1/-1/-1 words=0 n=917363822/334524/31971 |

Every expected verdict/stage/sub/ordinal/rank/local/words matched; the single initial
failure during development was a wrong test expectation for the cross-run second-request
mismatch (`3*129280` vs correct `6+3 = 9*129280`), fixed and rerun; no join guard was
weakened.

## 5. Negative / edge controls and two-edit mutation checks

- **Positive 165/120 and negative boundaries:** cold equal 166 (words 21,460,480), cold
  first mismatch 165 rank2/local43071; cold mismatch 164 rank1/local1024; warm equal 121
  (words 15,642,880), warm first mismatch 120 rank0/local17; warm mismatch 119 rank2/
  local43071.
- **Burst partitions / rank progress:** arms use different partitions (styles of 72, 71,
  61, 60, 55, 44, 37, 33, 29, 18; max legal rows **72**, max frame bytes **50,999** ≤
  65,536; 379 frames built), frame and row permutations, and delayed rank-2 progress;
  all equal controls return EQUAL. A deliberate 73-row frame returns UNKNOWN
  `join/frame_limit/24/0/73` (local=73 rows).
- **Repeated sequence IDs:** 166 same-`seq_id` ordinals join as 166 distinct keys (not
  collapsed); duplicate `(run,seq,gen,ordinal,rank)` returns UNKNOWN duplicate_key;
  two requests with same `seq_id` and different runs join as 12 ordinals and a mismatch in
  the second request reports its request run and ordinal 3.
- **Missing earlier row / per-rank silence:** missing ordinal 50 returns UNKNOWN
  `missing_row` at 50 before a later logits mismatch at 100; omitted rank-2 record at
  ordinal 60 returns UNKNOWN `rank_evidence` at (60,2,0) before a later mismatch at 120;
  rank-evidence bit missing at 40 returns UNKNOWN at (40,2,0).
- **Identical prefix vs claimed reuse:** warm arms have identical 8-token restored prefix
  and identical frame prefix fields; changing only `claimed_reuse` 8→4 returns MISMATCH
  `history_state/reuse/0/-1/0`; claiming reuse 9 > 8-token base returns UNKNOWN reuse.
- **Original cumulative history:** flipping absolute history position 20 first enters the
  history at global ordinal 21 and returns MISMATCH `history_state/history/21/-1/25`
  (`5+20`), proving history is cumulative rather than local-ordinal=0.
- **Callback/completion/EOS:** callback suppressed/refused/accepted census difference
  returns MISMATCH `callback` (including shared-vs-independent 56/1/10 vs 65/1/1 at
  ordinal 0); completions delivered after step frames in reverse order return EQUAL and
  count 166 bound; missing completion at 70 returns UNKNOWN `completion`; status change
  at 80 returns MISMATCH `completion` local1; EOS at 50 equal returns EQUAL; EOS hit
  mismatch returns MISMATCH `commit_cancel/eos/50/-1/8`; `eos_id` 1→2 with no hit returns
  MISMATCH `commit_cancel/eos/0/-1/7`.
- **Global earliest ordinal:** arm B with logits mismatch at 10 and history mismatch at 20
  returns ordinal 10 logits; reverse returns ordinal 10 history; logits mismatch at 40
  with missing row at 50 returns ordinal 40 logits.
- **Two-edit guard mutations (`bash work/d317/mutate_check.sh`):** five guards removed in
  temporary copies, each paired negative control failed as required:
  `no_duplicate` → `repeated_seq_duplicate_negative`;
  `no_missing_rank` → `missing_rank_silence_negative`;
  `no_reuse` → `identical_prefix_claimed_reuse_mismatch`;
  `no_callback` → `callback_census_mismatch_negative`;
  `no_eos` → `eos_hit_mismatch_negative`. Summary in `out/mut_results.txt`; temporary
  copies deleted.

## 6. Preserved prior checks, gaps, integration and named next test

- Preserved unchanged: D294 integrated 23/5950/0 (all prior controls, disabled config,
  one-row benchmark 1/8/128) and D307 29/13350/0 (bursts, frame boundary, 409600 ring
  false-equal evidence, callbacks, EOS, windows). The join is an additional layer; no
  D294/D307 comparator or D308/D309 field was modified.
- Gaps/uncertainty: synthetic CPU source-extracted frames only; no HIP/engine build,
  real weights, target, or real log tape. Step/slot scheduler fields are treated as
  frame artifacts (not compared across differing burst partitions); epoch step_id is
  normalized to global ordinal+1. Rank evidence/callback/completion/reuse sidecars are
  synthetic fields around actual DecisionRecord JSON; they do not claim production
  instrumentation readiness. The historical stock cold-165/cached-120 cause remains
  unknown; this artifact only validates join/diagnostic semantics. Peak RSS including
  g++ is 495,868 KiB (650 MiB cap); harness itself is 334,524 KiB (<450 MiB).
- Integration: coordinator F can consume `src/d317_join.hpp` as the multi-frame join
  layer over `DecisionRecord`/`D294 IntRow` and `out/d317_results.jsonl` as aggregate
  expected/observed evidence. Keep D308/D309 field work separate.
- Named next test for F: feed a real multi-frame paired capture (including per-rank frames,
  callback/completion events and restored-prefix rows) into `join_replay`/`compare_replays`
  and require the same ordinal-major earliest-decision verdict; add production capture for
  callback/completion census and reuse claims before promoting synthetic L2/L3 evidence to
[Local workflow details omitted.]
  this assignment makes no approval or deployment claim.
