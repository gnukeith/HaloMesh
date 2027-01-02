# D230 REPORT · skip unconsumed Y20 merge rows (critical A, owner d230)

**Decision: ACCEPT minimal Y20 delta.** Skip every row `(b,j)` with `j >= max_count`
(batch `max_b slots[b].count`). No packet/vote/assertion/precision/cleanup change; no new
consensus. Source delta 2 files (+~40 LOC), deterministic test + 2 independent host witnesses.
At bs=1/2/4/8 uniform d=1..8 over 3 trials: path/y20 median 1.54–1.55x, path/y12 1.98–2.05x
(full dispatch = counts scan + full 3-rank packet deinterleave/gather + merge + output).
bs8 d1: y20 346us -> path 63us (5.5x), y12 209us (path 3.3x); gather floor 21us so merge-only
is 7.9x and total saving remains 284us/call. bs8 d8 (no skipped rows): path 349.6 vs y20
349.6us (ratio 0.997, 0.3% overhead). Median paired all 600 jobs: 1.486x vs y20 (min 0.966),
1.984x vs y12.

## Live-set proof (all later reads)
Rows `(b,j)` layout `[b][8]`, k=1024. `max_count` from batch counts before gather.

| consumer | rows read | bound |
|---|---|---|
| prefix `dspine2_pass1_prefix_lengths` | sampled: slot b j=0..target_k[b]-1 (break) | target_k<=count<=max_count |
| slot0 sparse/greedy `select_token` | (b,0) | 0<max_count |
| tail bulk pack (dspine2.cpp 2130-2143) | j=1..eff-1, all b copy id; compact scan only j<target_k[b]; noncompact score_shard reads ids all b; select only j<target_k[b]&active | eff=max target_k<=max_count |
| rejected/verify/forward | copied `pending_drafts`, `pending_q_sparse`; no merged pointer retained | poison staging after pack -> accept count unchanged |
| ordered spine (`dspine2_spine_hop`) | separate call rows=bs*7,k=16, default depth 8 clamps to cover all rows | unchanged exact vs V ordered |
| graph replay / amortized tail | fixed step_ids pointers + copied bits; rerun identical | unchanged |
| cancellation/slot reset / next depth | next call rewrites only new live rows; dead pages guard/old bytes unobservable | transitions 8->1->5->3->2->8 match |

Dead rows: path writes nothing; initialized poison 0xDEADBEEF stays; variants filled
UINT_MAX/-inf/NaN/subnormal/high-id/±0 are never read (mprotect PROT_NONE on dead row pages
during all consumers). Live mutation changes output; all-sentinel live row returns sentinel
and select returns E_HIP; high-id/subnormal/NaN live rows fall back generic then resume fast
at next block; ordered fallback path uses `next_row` and matches V sort.

## Delta (`y20-skip.diff` + `y20-skip-tests.diff`; full `y20-skip-full.diff`)
- `dspine2_allgather_topk` / `dspine2_merge_topk`: optional `max_depth` default 8; reject 0/>8
  at allgather; merge depth0 returns untouched; caller passes `max_count`.
- fast helper loops blocks `r0+=8`, `r in [max(r0,start), r0+min(depth,rows-r0))`; preserves early
  exceptional return and WipeGuard; no per-row depth test in loop.
- generic loop update `merge_run(next_row(r+1))` skips dead tail; ordered/k_out<=64/fallback all
  covered; ordered default 8 with rows=bs*7 covers every row (same as V).
- test `test_dspine2_y20_skip_depth` zero-fuzz deterministic 8 shapes (uniform/ragged bs1..8
  d1..8) x 4 patterns (finite, ties/±0, sentinel/error, live high-id/subnormal/NaN): exact full
  sequence live rows, poison dead, clamp 1000, reused-buffer transitions, prefix/select/sparse,
  tail pack/compact, rejected, ordered+spine, live error. Applied hashes verified by dry-run.

## Evidence artifacts (all run on core 9 lock 9, gcc and clang PASS)
- `bound2.cpp` (generated from pinned p7 fixture + path/gather arms): `./bound2 check` 200 cases
  PASS; 3x `./bound2 time` 24,001 rows each -> `summary.csv` (6000 paired stat rows),
  `report_numbers.txt`. Arms: 0 V8full, 1 Y20full, 2 Y12skip, 3 path, 4 gatherfloor.
- `witness.cpp`: `WITNESS PASS cases=164 live=7008 dead=3360` (independent extracted real
  select/prefix + guarded pages + production pack loop).
- `test_delta_runner.cpp` + `delta_test_func.inc`: `D230 y20 skip tests PASS` (gcc/clang).
- `cand_dspine2.cpp`, `cand_runtime_internal.hpp`, `cand_test_runtime.cpp`: patched hashes
  eb9aa84…/54b3f2a…/2d764e5…; patch dry-run on pinned y20 candidate clean.

## Costs/conditions/uncertainty
- Envelope per full dispatch: save=(y20-path)/y20; merge-only speedup after
  subtracting gather floor: d1 7.9x, d2 4.0x, d3 2.66x, d4 2.01x, d5 1.60x, d6 1.32x, d7 1.14x,
  d8 1.004x; gather+scan is 21-25us bs8 (~6-7% at d8, 34% at d1), savings do NOT vanish.
- Ragged maxd4: path 185-187 vs y20 347 vs y12 768us (1.87x/4.1x); ragged maxd8 no skip:
  344-346 vs 345-349 (1.004-1.009x) vs y12 1498-1508 (4.35x). Samples (sampled mode early prefix
  stop) can have eff_max_count<max_count; max_count bound leaves that unsplit and is the named
  next lever (stage prefix row-by-row or compute per-slot target before tail).
- Slower pairs: path/y20 0.3% at d8; pattern0-3 bs8 totals 35-55/576 slower pairs each (all at
  d8 tail; median ratios 1.38-1.72x). Noise handled Latin/cyclic blocks 24 pairs/job x3.
- Limitations L3 host: fixture stubs allgather as memcpy deinterleave; doesn't measure RDMA wire
  or overlap with GPU tail_h/gu (V comment overlaps that GPU work on CPU pass1). Production host
  merge is called once per greedy/sampled group; saving ~5us*bs*md_skipped (bs8 d1 284us).
- No lossless/model speed claim; next: coordinator apply `y20-skip-full.diff` on y20 candidate,
  cross-build full test_runtime, measure actual `dspine2_draft_batch` wall with overlap and
  real count distribution; consider lazy eff bound only if prefixes stop well below max_count.
