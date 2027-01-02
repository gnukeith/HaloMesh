# D305 REPORT — causal cost of one miss in the matched 3-rank caller

**Decision for coordinator A.** Equal targets `9/27/81` per stream, real D268
plan→parse→resolve→verify→rollback→callback loop (+ `active_mask` stop/carry/arrival seam):
one forced miss always adds **exactly +1 step**. For S=3/8 greedy the other streams finish on
the clean step, leave the batch, and all pay one **single-active ragged catch-up step**:

| single miss (any N=9/27/81) | catch-up rows per miss | catch-up step median | plan/order churn after finish |
|---|---:|---:|---|
| first draft (K2 d0, deficit 2) | 2 (1 draft+bonus) | **0.68–0.72 ms** | 1 active-order shrink + 1 plan change |
| last draft (K2 d1, deficit 1) | 1 (`spec_verify=0`, exact no-propose) | **0.32–0.35 ms** | same |
| S=1 solo K8 (no waiters) | 8 / 1 | **+2.3–2.5 ms** (full solo step) | 1 total plan change, 0 post-finish |

Staggered all-stream masks keep every stream active in the catch-up step (`[2,1,1]` K2 or
`[2,1,1,1,1,1,1,1]`, `spec_verify=1`): still +1 step, but it is a **full ragged batch step**
(~3.1–3.2 ms S8, ~1.44 ms S3; +2.4 ms S8 N9 wall) instead of the 0.7 ms singleton step.
Unequal stops hide a short-stream miss from session wall (S3 {9,27,81}: slot0 finish step
2→3, session stays 15 steps, slot2 unchanged); a long-stream miss extends session 15→16
(S3) / 27→28 (S8) and all finished users' session clock +1. Arrival is mask-dependent:
S8 N9 clean 8 steps (each new slot solo K8) vs arrival_miss 10 (+2; slot0 loses solo K8
while later slots arrive); N27/N81 miss is fully hidden (steps 16→16 / 34→34, slot0 finish
9 vs clean 6). Plan/order changes counted from real plan signatures (below).

## 1. Inputs accessible / pins / reproduce

At outset every referenced input was readable (no missing): `Q/{p9,d268,d270,ma18,d225}`,
`../reference-v8/kernels/runtime/src` (V), `cycle/pinned/{y21,y20}`; all five input manifests
verify (`sha256sum -c --quiet`). Pins in `inputs.sha256` (27 paths, verified before+after
run) include: D268 `caller.hpp d8a04ad…`, `extract.py a3a8893…`; P9 `driver.cpp 3bf2116…`;
D270 `REPORT 84a3f2e…`; MA18 `REPORT 0bb7a9a…`; D225 `REPORT d6720a6…`;
`pinned/y21/manifest a52b7fd…`, `pinned/y20/manifest 8d4acbe…`; V spec `3c601545…`,
forward `49c99a73…`, engine `eb9c89ef…`, math `ce7a3619…`, prefix `7aa43b57…`,
dspine2 `64846281…`, runtime_internal `aeea9068…`.

Run: `cd work/d305 && bash run.sh` (lock/core 8, ulimit, output-dir TMPDIR, temp build
removed, verifies inputs + local caller = D268 caller + `caller.patch` by cmp, builds g++
16.2.1 + clang++ 23.1.8, writes `results.txt`). Full run **173.8 s** wall on core 8.
Artifact hashes:

| file | sha256 |
|---|---|
| `PLAN.md` | `90b9952d6308a943755cf3a7cd254114dfc339b56d62c869b69fe60b8d4633c6` |
| `d305.cpp` | `66445915f240fc6ef3c7035cd1b8102e63d7563e526d41b7f7c285fd1c037e16` |
| `caller.hpp` (patched) | `5917b317e5a4e272327347170d45ec59a962890b645200de468c47090c04c8c1` |
| `caller.patch` | `b72fdcbff17ba188e1ae5f461fb68099e8350b765a2c1db9ef3b7923e1bcaaef` |
| `extract.py` | `a3a8893342f09e113bb6a2b0c6c56047a0a7dcb9eb0b1f68a1395b81a19b08e6` |
| `run.sh` | `732cbb4e085f34c8fc064a6bec956a4fedb46db6f9959b69ffa168ac9036f586` |
| `inputs.sha256` | `632f82ba768d5f1e15e4038096fe65c651fdc3d44109b5c0c8b4f6008578d3b5` |
| `results.txt` | `f54a57fe1f43df834f7456b2e9b7771754b5e7ed5f28962eb3e5854207e2ca8d` |

**Exact seam** (`caller.patch`, 25 lines): `StepInput.active_mask` compacts `hm_step_batch_t`
slots/`inline_tokens`/`req[]` to active original slots and passes `active=nreq` to
`propose_batch` (so a finished stream really leaves `batch_draft_counts`/`draft_cap`/gate
descriptor). `0xffffffff` = D268 behavior; verified by cmp in `run.sh`.

## 2. Status / counts

`CONTROLS y21_vs_y20_pairs=76 no_propose_vs_ordinary_pairs=18 det_digest=9cf62dc1a495c79e
checks=1373306 failures=0`; g++ and clang++ normalized outputs identical; 185 scenarios × 5
reps = 925 runs, greedy+filtered, S∈{1,3,8}, N∈{9,27,81}, Y21/Y20 selectors. Checked every
step/rank/stream: status 0/0/0, gate_rounds=1, gate_timeouts=0, gate_bytes>0,
inner_mismatch=0, events/terms/emitted/draws equal across 3 ranks, full `SlotState` rank0=
rank1=rank2=serial after every step (ring/comp/pages/eng hist/stream/track/term), events
ordinal `1+m` (full-history e0=1) exact `true_token`, flags=0, exact target count, rollback
rows/slots = planned count−emitted, ring_restore=rollback_rows, comp_replays=rollback_slots,
plan count = `min(remaining, 1+min(remaining-1, active==1?8:2))`, plan_rows=sum counts,
spec_verify=any(count>1), filtered `verify_one_row_calls` = emitted rows in count>1 steps
(draws=tokens; greedy calls/draws=0), inactive slots frozen == serial (carry), final history
vectors == serial.

## 3. Observed main matrix (greedy Y21, medians us; wall [min,max] in results)

| S N | clean steps/wall | first +step / post-step | last-draft +step / post-step | final-step +step / post-step | stagger +step / final-step |
|---|---|---|---|---|---:|
| 1 9 | 1 / 2590 | 2 / 0 | 2 / 0 | 2 / 0 | 2 / 2264 |
| 1 27 | 3 / 7936 | 4 / 0 | 4 / 0 | 4 / 0 | 4 / 2446 |
| 1 81 | 9 / 23902 | 10 / 0 | 10 / 0 | 10 / 0 | 10 / 2310 |
| 3 9 | 3 / 8051 | 4 / 724 | 4 / 342 | 4 / 712 | 4 / 1442 |
| 3 27 | 9 / 22736 | 10 / 676 | 10 / 318 | 10 / 680 | 10 / 1436 |
| 3 81 | 27 / 68021 | 28 / 715 | 28 / 326 | 28 / 708 | 28 / 1472 |
| 8 9 | 3 / 20430 | 4 / 724 | 4 / 347 | 4 / 716 | 4 / 3114 |
| 8 27 | 9 / 58209 | 10 / 720 | 10 / 335 | 10 / 730 | 10 / 3231 |
| 8 81 | 27 / 172081 | 28 / 706 | 28 / 333 | 28 / 708 | 28 / 3189 |

Post-step = median wall of step(s) after first stream finished (= sole active catch-up step
for single miss; 0 for S1 because it has no waiter; 0 for stagger because all finish in the
ragged final step, whose cost is the last column). Total wall medians are noisy at large N
(host jitter; e.g. clean S8 N81 [171312,180464], first [173934,178712], stagger
[181558,185910]); primary causal evidence is deterministic +1 step, exact plan shapes,
rollback counts, and the isolated catch-up step.

Plan/order changes after a stream finishes (SCEN `plan_chg/post_finish_steps/
plan_after_finish/order_after_finish`):
- single miss S3/S8: `1/1/1/1` — 1 post-finish catch-up step, active ids shrink, ragged plan
  signature changes (`[3,3,3]→[2]`/`[1]`; S8→`[2]`/`[1]`); S1 `1/0/0/0` (no finished waiter).
- stagger S3 `[2,1,1]`, S8 `[2,1,1,1,1,1,1,1]`: `1/0/0/0` total plan change on final
  ragged step; rollback rows 5 (S3) / 12 (S8), slots 3 / 8.
- unequal S3/S8 clean: `2/…/2/2`; miss-short `3/…/2/2` (S8 3), miss-long `3/…/3/3`
  (S8 3/3); unequal clean session 15/27 steps, miss-short 15/27 (hidden), miss-long 16/28.
  Finish steps S3 clean/miss-short/miss-long: slot0 2/3/2, slot1 8/8/8, slot2 14/14/15;
  S8: slot2/5 26/26/27, slot5 stays 26.
- arrival clean/miss: S3 N9 3→5 steps `(pchg 2→4, post 2→1)`, S3 N27 11→11,
  S3 N81 29→29, S8 N9 8→10, S8 N27 16→16, S8 N81 34→34; N27/N81 finish steps S3
  slot0 6→9 while session unchanged (debt absorbed by later arrivals).

## 4. Selector comparison (clean/miss same det/plan/rollback)

Y21 vs Y20 live rows/proposals/tokens/events/plan changes/rollback identical on all 76
pairs, every miss mask (first/last/final/stagger/clean). Greedy wall save Y21 (clean;
first_rej similar): S3 N9 16.6% (8051 vs 9649), N27 19.1%, N81 21.8%; S8 N9 21.4%,
N27 23.2%, N81 23.1%; merge stage S3 N9 298 vs 886 us, S8 N81 6590 vs 25360 us; S1 merge
~0.1 ms too small vs ~2.5–24 ms solo step (save −1.4..+1.9% = noise). Filtered lossless
verify_one_row path (S3 N9 clean 63.1 ms Y21 / 62.7 Y20; verify 49.8 ms of it = 79%) dilutes
merge: Y21 saves 8.5% at S3 N27, 5.0% S3 N81, 8.9% S8 N9, −0.7% S3 N9 / −4.0% S1 N9 noise;
verify calls 27 clean, 27 first (deficit2), 26 last-draft (count1 catchup via verify_one_hot;
draws still 27), stagger 26. Ordinary/no-propose controls: no merge, verify 0; wall delta
no_propose−ordinary between −175..+747 us over 9–81 steps (noise), identical tokens/states/
steps/plan counts.

## 5. Controls / expected vs observed / gaps

- **Negative/edge controls:** duplicate-token stream, ordinal-gap stream, plan/order-sig
  mutation each caught (`mutation control` checks); wrong/missing rank agreement/out-of-order
  not exercised here (D268 legacy covers gate reject); arrival/finish freeze verified via
  serial equality of inactive slots; filtered vs greedy both real paths; ragged catch-up
  `[2,1,1]` + count1 no-propose natural path exercised; no_propose==ordinary det digest on
  18 pairs; Y20/Y21 det pair 76.
- **Expected vs observed:** predicted +1 step for every single miss/stagger → observed
  everywhere; predicted deficit2 catch-up count2 / deficit1 count1-no-propose → observed
  (`rb 2/1`, verify calls filtered 27 vs 26); predicted no waiters S1 / waiters S≥3 → post-step
  0 for S1, 0.7/0.3 ms for S3/S8; predicted unequal/arrival hiding when longer stream exists
  → observed (dsteps 0 for arrival N27/81, unequal short; +1 unequal long); Y20/Y21 only merge
  cost → observed.
- **Uncertainty / gaps:** L3 host only (mock projection + full-vocab scalar verify); no
  device/HIP/RDMA/weights. 5 reps sequential per scenario in fixed order (not shuffled); total
  wall medians jitter 1–2% at long N (sometimes sign-flipped), so use steps/plan/post-step.
  Filtered catch-up post-step 2.8–5.0 ms (full-vocab sampler, single core) vs greedy 0.7 ms.
  Unequal long miss session wall median difference noisy (S3 1.1 ms, S8 1.1 ms). Unknown:
  real GEMM/attn/MoE/head/readback/DSpine2/RDMA/HIP/tokenizer; proposal quality; sampled law.
- **Integration to A:** miss debt is not a full batch step for equal stops: other users wait
  only the singleton catch-up step (~0.7 ms greedy first/final, ~0.33 ms last-draft
  no-propose; ~3.2 ms if all streams stagger and share ragged catch-up). Charge +1 round to
  missed stream and `post_wall` wait to finishers; count one plan/order transition after first
  finish (S≥3); don't charge S1 wait. Y21 selector independent of miss mask (keep it).
  **Named next test:** D292 task tapes through this `active_mask` driver with shuffled
  clean/miss trial order + native weights to replace mock post-step with device step and
  confirm whether a real tokenizer/readback shifts catch-up step cost.
