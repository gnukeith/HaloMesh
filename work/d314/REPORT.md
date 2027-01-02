# D314 REPORT — corrected verifier inside the equal-completion replay

**To coordinator A (integration owner/consumer).** Workspace `work/d314`, lock/core 7,
dev CPU L3 only. `Q=.../review/cycle/compare-v1`, `V=.../review/reference-v8/kernels`.
No missing referenced input at outset; no pinned/tracked/engine edit, commit, network,
device, weights or agent. Frozen `Q/d292/frozen.txt` sha256 `e2ad315a…c1204c81`; all
supplied manifests (`p10`, `d292`, `d268` + supplement, `p9`, `d293`, `d303`) and
`p9/base.sha256` (in d268 dir) verified before/after (`inputs.sha256` 118 paths).

## 0. Answer

**Correcting the verifier mixer changes only draw words, nothing else, in equal completed
work.** P10 `bind.py` rebound `verify_one_row.inc` (`Rng vrng(fwd_mix64(seed^step*gamma^
seq<<32^emitted^salt))`) and `caller.hpp` seed observer (`seed = fwd_mix64(...)`) with
exact anchors; D292 replay is byte-for-byte same work and digest:
`digest=e5e4d6aa8dea5df8 checks=60851 failures=0` on GCC 16.2.1 and Clang 23.1.8
(normalized identical), plus `OBS_CHECK checks=34560 failures=0` each. Legacy control
(old `spec.cpp` mixer in verifier+observer) reproduces the same digest/checks; normalized
legacy-vs-corrected output differs **only** 14 `OBS … sig=` tokens (all `verify_one_row`
arms, one per case). All 4,989 verify-row seeds/w1 (+w2 on rejects) change; 1,923
ordinary/single-row draws unchanged. Serial target draw match stays **0/4,989** verify
rows (both mixers); pure ordinary arms 3×384 match serial exactly, while 243/1,923 ord
draws inside spec/suffix replays drift by `plan.step_id`. Mixed adverse masks (42 runs,
S=1/3/8, 8 masks on S=3) likewise: tokens/state/rollback identical, every verify row
seed/w1 changed, serial seed/w1 match 0, first drift always `@0/0/1`. No unfiltered GPU
word claimed; proposals remain forced replayed shapes.

## 1. Command / artifacts / anchors

```sh
cd work/d314 && bash run.sh              # all: build 4 bins, eval 4x, masks 2x, summary
# phases executed here: bash run.sh eval ; bash run.sh masks ; bash run.sh summarize
```
Compile `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
-pthread` under `flock -x …/limits/7 taskset -c 7`, `ulimit -c 0 -f 16384`, `ulimit -v
460800`, `TMPDIR=work/d314`; build dirs removed. `run.sh` asserts old inc has
`Rng vrng(mix64(` and old observer `seed = mix64(`, applies `Q/p10/bind.py` on a copy,
asserts new has `fwd_mix64` only, re-checks `verify_one_row.inc == forward.cpp:3133-3201`
and `forward.inc == forward.cpp:496-506` (rename-normalized) anchored to pinned y21
sources. Observer recomputes old spec-mix and new fwd-mix seed/w1/w2 and checks recorded
`DrawEvent` equals variant formula, draws count/w2 presence, row token=`true_token`,
serial `filtered_rng(seed,2+m,seq,m)` seed/w1/step, and writes `sig` over actual
seed/w1/w2/draws. Original D292 CHECK counter/digest untouched.

Artifacts: `PLAN.md`, `REPORT.md`, `d314.cpp`, `run.sh`, `summarize.py`, `inputs.sha256`,
`legacy_eval.txt`, `corrected_eval.txt`, `masks.txt`, `old_vs_new.diff`, `summary.txt`,
`manifest.sha256`. Pinned source anchors: `p10/bind.py`, `p10/observe.py`,
`d268/extract.py`, `d268/caller.hpp`, `V/forward.cpp 49c99a73…`, `V/spec.cpp 3c601545…`,
`V/math.cpp ce7a3619…`, `d292/d292.cpp af54cbaf…`.

## 2. Common temp>0 filtered equal-completion replay (S=3, 128 tok/slot/family)

All 18 family×arm cases: 384 tokens/callbacks, rows/rb/widths identical legacy vs
corrected. `first_on` = first old→new diff (stage@step/slot/r), `first_ser` = first
corrected→serial diff, `first_drift` = first physical-step≠serial-step draw. Widths are
observed `plan_count` values; maxk = observed ds max draft width.

| fam | arm | steps | rows | unused | rb rows | v1row | widths | maxk | first_on | first_ser | first_drift |
|---|---|---:|---:|---:|---:|---:|---|---:|---|---|---|
| edit | ord | 128 | 384 | 0 | 0 | 0 | 1 | 0 | none | none | none |
| edit | suffix | 68 | 402 | 18 | 18 | 246 | 1,4 | 3 | verify_mix64@28/0/0 | row0_mixer@28/0/0 | drift@28/0/1 |
| edit | k2 | 44 | 390 | 6 | 6 | 381 | 1,3 | 2 | @0/0/0 | row0_mixer@0/0/0 | drift@0/0/1 |
| edit | k3 | 33 | 396 | 12 | 12 | 384 | 4 | 3 | @0/0/0 | row0_mixer@0/0/0 | drift@0/0/1 |
| edit | tc2 | 82 | 735 | 351 | 351 | 384 | 2,3 | 2 | @0/0/0 | row0_mixer@0/0/0 | drift@2/0/1 |
| edit | tc3 | 75 | 891 | 507 | 507 | 381 | 1,4 | 3 | @0/0/0 | row0_mixer@0/0/0 | drift@2/0/1 |
| code | ord | 128 | 384 | 0 | 0 | 0 | 1 | 0 | none | none | none |
| code | suffix | 128 | 384 | 0 | 0 | 0 | 1 | 0 | none | none | none |
| code | k2 | 68 | 603 | 219 | 219 | 381 | 1,2,3 | 2 | @0/0/0 | row0_mixer@0/0/0 | drift@0/0/1 |
| code | k3 | 67 | 789 | 405 | 405 | 381 | 1,2,4 | 3 | @0/0/0 | row0_mixer@0/0/0 | drift@0/0/1 |
| code | tc2 | 67 | 594 | 210 | 210 | 381 | 1,2,3 | 2 | @0/0/0 | row0_mixer@0/0/0 | drift@0/0/1 |
| code | tc3 | 59 | 699 | 315 | 315 | 381 | 1,4 | 3 | @0/0/0 | row0_mixer@0/0/0 | drift@0/0/1 |
| reason | ord | 128 | 384 | 0 | 0 | 0 | 1 | 0 | none | none | none |
| reason | suffix | 94 | 453 | 69 | 69 | 159 | 1,4 | 3 | verify_mix64@20/0/0 | row0_mixer@20/0/0 | drift@20/0/1 |
| reason | k2 | 46 | 411 | 27 | 27 | 384 | 2,3 | 2 | @0/0/0 | row0_mixer@0/0/0 | drift@1/0/1 |
| reason | k3 | 38 | 456 | 72 | 72 | 384 | 4 | 3 | @0/0/0 | row0_mixer@0/0/0 | drift@1/0/1 |
| reason | tc2 | 63 | 561 | 177 | 177 | 381 | 1,3 | 2 | @0/0/0 | row0_mixer@0/0/0 | drift@1/0/1 |
| reason | tc3 | 58 | 684 | 300 | 300 | 381 | 1,3,4 | 3 | @0/0/0 | row0_mixer@0/0/0 | drift@1/0/1 |

(=`verify_mix64(seed,w1)` and `phys_step<serial` in `summary.txt`.)
Totals: `TOTALS cases=18 early=260 late=118`; per family early/late: edit 89/33 (live
late: suffix2,k3 1,tc2 23,tc3 7), code 111/55 (k2 17,k3 8,tc2 18,tc3 12), reason 60/30
(suffix3,k2 5,tc2 13,tc3 9). Ordinary arm: 128 steps, zero miss/verify/rollback/draw
mismatch, 384/384 serial exact per family. Controls unchanged: `SUFFIX_REAL hit=1
plan_rows=21 rows/slot=7`; `ADAPTIVE_CONTROL plan_rows=9,9,9,3,3` (widths 3→1/slot);
`API_WITNESS tree_refused=3 tree32_R=32 u2_verify_status=0 tok=113481 acc=1` same old/new;
`NEGCTL mismatch_detector=1`.

## 3. Draw kinds / serial target words vs physical step

`KIND_TOTALS` (all 18 common cases; 6,912 draws = 3×128×18): ordinary/single-row
n=1923, verify-accept n=2790, verify-reject n=1326, bonus n=873; verify total 4,989.

| kind | n | step=serial | seed=serial old/new | w1=serial old/new | draws=1 | old≠new seed/w1 |
|---|---:|---:|---:|---:|---:|---:|
| ord | 1923 | 1680 | 1680/1680 | 1680/1680 | 1923 | 0/0 |
| accept | 2790 | 42 | 0/0 | 0/0 | 2790 | 2790/2790 |
| reject | 1326 | 24 | 0/0 | 0/0 | 0 (2 draws) | 1326/1326 |
| bonus | 873 | 0 | 0/0 | 0/0 | 873 | 873/873 |

- **Verify rows** use `mix64(seed ^ plan.step_id*gamma ^ seq<<32 ^ (emitted+r) ^ salt)`
  old=spec mix vs new=forward mix; both differ from serial `filtered_rng(seed,2+m,seq,m)`
  (double forward mix, no salt) at **row0 even when step matches** (first_ser
  `row0_mixer` on every non-ordinary arm; at edit/tc2,3 first vrow step0). Seed **and**
  w1 differ for all 4,989; first_on is first verify row of each arm (`@0/0/0`, suffix
  `@28`/`@20` where first rows>1). Physical step equals serial only 66/4989 verify rows
  (42 accept+24 reject on first-row/rare one-token steps; bonus row never).
- **Ordinary/single-row path** uses `filtered_rng(step=plan.step_id)`; exact 384/384 on
  the three ordinary arms and code suffix (zero multi-row steps), plus edit/reason suffix
  until first suffix hit. 243/1923 ord-kind draws drift because physical schedule step
  ≠ per-sequence serial step after multi-token/reject steps (edit suffix 54, reason
  suffix 165, 24 single-row steps inside k2/k3/tc2/tc3). First drift is at row r=1 of
  the first multi-token step (`@0/0/1`, `@1/0/1` or `@2/0/1`).
- **Late rejection** (miss=rows-2, e.g. edit k3 1, code k3 8, reason tc2 13 …) and
  bonus rows follow the same verify key; corrected mixer flips w1/w2 but one-hot target
  leaves emitted token/rollback identical. No token/state/rollback/callback delta old vs
  new anywhere (`old_vs_new.diff` has 14 pairs of `sig=` lines only).

## 4. Mixed exceptional / adverse mask replay (temp=1 filtered)

Schedule: 40 equal steps/slot = 8 ordinary rows=1 (t%5==4) + 32 rows=4; every slot total
4-token deficit 8 so all complete exactly 128 on final step (no clipping). Bit s set
(adverse): rejections early d0 ×1 + mid d1 ×1 + late d2 ×3 (deficit 3+2+1+1+1=8);
clear (benign): late d2 ×8. Runs per family: S=1 {1}; S=3 all 8 masks 0..7; S=8
{0,1,3,8,255} = 14/family, 42 total. Work/state counts family-invariant:

| S | mask | tok | rows | v1 | rb slots/rows | comp | slotrej ord/E/M/L/A | widths | first_on | first_ser | first_drift | old≠new seed/w1 (per S) |
|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|
| 1 | 1 | 128 | 136 | 120 | 5/8 | 5 | 8/1/1/3/27 | 1,4 | @0/0/0 | row0_mixer@0/0/0 | @0/0/1 | 120/120 |
| 3 | 0 | 384 | 408 | 360 | 24/24 | 24 | 24/0/0/24/72 | 1,4 | @0/0/0 | row0_mixer@0/0/0 | @0/0/1 | 360/360 |
| 3 | 1,2,4 | 384 | 408 | 360 | 21/24 | 21 | 24/1/1/19/75 | 1,4 | @0/0/0 | row0_mixer@0/0/0 | @0/0/1 | 360/360 |
| 3 | 3,5,6 | 384 | 408 | 360 | 18/24 | 18 | 24/2/2/14/78 | 1,4 | @0/0/0 | row0_mixer@0/0/0 | @0/0/1 | 360/360 |
| 3 | 7 | 384 | 408 | 360 | 15/24 | 15 | 24/3/3/9/81 | 1,4 | @0/0/0 | row0_mixer@0/0/0 | @0/0/1 | 360/360 |
| 8 | 0 | 1024 | 1088 | 960 | 64/64 | 64 | 64/0/0/64/192 | 1,4 | @0/0/0 | row0_mixer@0/0/0 | @0/0/1 | 960/960 |
| 8 | 1,8 | 1024 | 1088 | 960 | 61/64 | 61 | 64/1/1/59/195 | 1,4 | @0/0/0 | row0_mixer@0/0/0 | @0/0/1 | 960/960 |
| 8 | 3 | 1024 | 1088 | 960 | 58/64 | 58 | 64/2/2/54/198 | 1,4 | @0/0/0 | row0_mixer@0/0/0 | @0/0/1 | 960/960 |
| 8 | 255 | 1024 | 1088 | 960 | 40/64 | 40 | 64/8/8/24/216 | 1,4 | @0/0/0 | row0_mixer@0/0/0 | @0/0/1 | 960/960 |

All 42: tokens=`128*S` exact per slot, callbacks=tokens, state_hash==serial & 3 ranks
every step (local 3-thread), final term=2 all, `draws=rows` tokens; verify rows 120*S
(S=1:120; S=3:360; S=8:960) all old≠new seed/w1; serial seed/w1 match **0**; ord draws
(8*S) step_eq **0** (physical `plan.step_id` ahead after rows4 steps) though draws=1 and
token=T; `OBS_CHECK` masks 209,658 checks/0 fail, GCC==Clang normalized. Per-family
wall (ms, 14 configs): edit S1 243.9 / S3 5,757.2 / S8 9,665.4; code 247.2 / 5,763.1 /
9,670.7; reason 255.7 / 5,883.7 / 9,915.2 (g++ masks run 113.7 s total, no speed claim).

## 5. What changes (work / cost / validation / next state)

- **Work:** zero delta: rows, unused, rb, ring, comp, v1row, draws, plan widths, proposal
  offers, callbacks, events, tokens, terms identical legacy vs corrected; same 42 mask
  work counts. `old_vs_new.diff` only `OBS … sig=` on the 14 non-ordinary cases.
- **Cost:** same instructions (one add in mixer); host sum wall_us legacy 23,827,893 vs
  corrected 23,040,463 (ratio 0.967), step_us 293,091 vs 281,233 (0.9595), run_us
  58,946,708 vs 58,026,981 (0.984) — single-run host jitter, **no speed/gain claim**;
  eval_wall 60.53 s vs 59.58 s. Mask phase 113.7 s g++ / same clang normalized.
- **Validation:** 60,851 original + 34,560 observer checks pass both variants/compilers;
  digest unchanged `e5e4d6aa8dea5df8` (message includes per-case steps/tokens/final state
  hashes + API witness); suffix/adaptive/negctl unchanged; old binding would fail
  corrected formula asserts and vice versa (D314_FWD compile-time assertion).
- **Next-step state:** per-step state_hash/stream/history/ranks equal serial unchanged;
  resumption after rollback unchanged. Draw state itself is derived, not stored; the only
  next-step effect is the corrected mixer changes all verify words; physical-vs-serial
  coordinate drift remains (first drift row1) until D293 serial-coordinate delta.

## 6. Negative/edge controls, gaps, integration

Controls: legacy D292 digest control; old/new formula asserts in `OBS_CHECK`; 3 ordinary
arms + code suffix zero-verify exact; suffix edit/reason delayed first verify @28/@20;
late/early/all-accept; mixed masks mask=0 benign-late vs mask=7/255 all-adverse vs
mask=1/8 single-slot; S=1/3/8; equal 128 completion; final term2; serial/rank state every
step. No unfiltered GPU Gumbel word run or counted; synthetic peaked one-hot rows only
(nondeg token flip needs D303 witness); misses replayed not real proposer; mask schedule is
synthetic equal-completion (rows4/1 cycle), not D270 frozen arms; device/client/RDMA
unknown. Threshold false positive: none observed.

**Integration A:** keep `Q/p10/bind.py` anchors in D292/caller builds; expected digest
control `e5e4d6aa8dea5df8` still valid with correct mixer; use `OBS`/`KIND_TOTALS` as
draw-parity evidence. **D305** owns isolated rejection cost (not measured here beyond
rollback row/slot counts). **Named next test:** apply D293 `serial_next_step`+ordinary
sampler to d314 equal-completion replay and require 4,989/4,989 verify + 1,923/1,923 ord
serial seed/w1/step match with same digest/work; then paired review before engine patch.
