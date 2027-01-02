# D314 PLAN — run the corrected verifier inside the equal-completion replay

Owner `work/d314`, lock/core **7**, coordinator A integration consumer. Inputs read-only:
`Q/p10`, `Q/d292`, `Q/d268` (+ `supplement.sha256`), `Q/p9` (+ `base.sha256`),
`Q/d293`, `Q/d303`, `Q/d270/adapter.hpp`, `V/runtime/src` where
`Q=.../review/cycle/compare-v1`, `V=.../review/reference-v8/kernels`. No frozen
edits, engine edits, commits, network, devices, weights, HIP/Rust, or agents.

## Decision / question

D292's 60,851-check equal-completed-task replay (3 families × 6 arms × 128 tokens ×
S=3, digest `e5e4d6aa8dea5df8`) ran the old D268 extraction: `verify_one_row` and the
`DrawEvent` seed observer resolved `mix64` to `spec.cpp` (no gamma add), while the real
`forward.cpp:3133-3201` lambda uses forward's `mix64` (initial `+= 0x9e37...`); P10
rebound `verify_one_row.inc` + `caller.hpp` seed observer with exact source anchors.
Question: does the corrected binding change any equal-completed work, costs, validation
or next-step state in D292, and what exactly do its target words do vs the physical
step and the consecutive serial `filtered_rng` target coordinate?

## Experiment

1. **Legacy control preserved.** Compile unchanged `Q/d292/d292.cpp` against old
   `Q/d268/extract.py`; must print `digest=e5e4d6aa8dea5df8 checks=60851 failures=0`
   with g++ and clang++ normalized identical.
2. **Corrected helper+observer.** Same `d314.cpp` (D292 replay + in-memory observer)
   built after `Q/d268/extract.py` + `Q/p10/bind.py`; anchors asserted: `verify_one_row.inc`
   == `forward.cpp:3133-3201`, `forward.inc` == `forward.cpp:496-506`, both
   `Rng vrng(fwd_mix64(` and observer `seed = fwd_mix64(` patched, old build asserts
   unpatched forms. Observer recomputes old=spec mix64 and new=forward mix64 seeds/w1/w2,
   verifies recorded `DrawEvent` equals the variant formula, verifies `draws`/w2/row kind,
   compares physical `plan.step_id` vs serial `(2+m, m)` `filtered_rng` seed/w1, and
   compares old/new w1/in-memory accepted arithmetic. All original D292 CHECKs stay
   counted (`60851`); observer asserts kept separately (`OBS_CHECK`).
3. **Per family × arm common temp>0 filtered replay**: first old→new differing
   stage/slot/r only (no seeds/words), first corrected→serial differing stage/slot/r,
   planner widths reached (`plan_counts` set, max_k, rows/slot), early/late/accept counts,
   ordinary arm exactness, serial-word equality counts by row kind (ordinary/accept/
   reject/bonus), next-step same state hash & rank parity.
4. **Mixed exceptional / adverse masks**: fixed pattern rows=4 with miss cycle
   `{-1,-1,0,1,2}` (late=2) + every 8th ordinary rows=1, per-step adverse mask over S
   slots (bit set → frozen miss pattern, clear → all-accept), temp=1 filtered; adaptive
   stagger so all S slots complete exactly 128 tokens (finished slots cancelled on a
   later step while one next slot finishes; cancel state compared separately). Report
   per family: S=1 mask {1}; S=3 all 8 masks {0..7}; S=8 masks {0,1,3,8,255}.
   Report old/new seed+word diff, serial step/seed/w1 match, planner widths, rollback/
   v1row/draws, costs, first diff slot only, tokens/state parity, next-step state.

## Hypothesis / rival / falsifier

H: with correct forward mixer, every equal-completed work count, token, state hash,
callback, rollback and next-step state is unchanged from legacy `e5e4d6aa8dea5df8`
(peaked one-hot rows make tokens invariant), while every `verify_one_row` draw seed/w1/w2
changes (row-0 equal-step mixer still differs from serial `filtered_rng`), ordinary
count=1 draws match serial `(2+m,m)` exactly, late-reject rows show step drift
`plan.step_id < 2+m`, and only the U2 `API_WITNESS` out token/digest may move.
R: corrected mixer matches serial words at row0 (false: salt+single vs double mix), or
changes an emitted token/state/rollback on non-one-hot? (peaked rows: assert no), or
planner width/adaptive control differs.

Falsifiers: legacy digest/checks mismatch; any corrected original CHECK fails; any
observed DrawEvent seed/w1/w2 != variant source formula; old==new at a verify row; any
ordinary draw != serial; any token/state/work delta on corrected replay; any wrong
rollback/next-step state in mixed masks; any GCC/Clang normalized output diff.

## Exactness / cost

`flock -x cycle/limits/7 taskset -c 7`, `ulimit -c 0 -f 16384`, `TMPDIR=work/d314`,
`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -pthread`,
RSS `<650 MiB`, build dir removed. Cost: full 18-case eval wall/step/verify/stage totals
old vs new; mask suite per family/S/mask wall/step; work counts/bytes exact; timings L3
host only, noise declared, no model speed claim. No raw seeds/words/histories/logits in
results/REPORT; aggregate counts + stage/slot/r labels only.

## Deliverables / next decision

`PLAN.md`, `REPORT.md`, `d314.cpp`, `run.sh`, `inputs.sha256`, `results.txt` (legacy
control, corrected common, masks same), `summary.txt`, `manifest.sha256`. Next test:
D305 isolated rejection cost (already owned) + coordinator A binds corrected p10
extract/bind into the three-rank caller; no unobserved GPU Gumbel word counted as success.
