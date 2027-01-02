# D332 PLAN — reject mismatched or missing stream identities

Owner `work/d332` only; lock/core 7; one job; coordinator F is integration owner/consumer.
Synthetic CPU only; no hardware/network/HF/Cargo/service/target/approval/delegation/commits.
Inputs verified at outset: `Q/d324,d317,d308,d309,d307,d278,d266,d263` manifests/supplements
rc=0; `cycle/pinned/f20` manifest `5f8cee64...e235a` rc=0; none missing (`Q/d324/out` and
`Q/d317/out` are intentionally absent, regenerated in our own scratch).

## Decision / falsifier
Baseline = unchanged `Q/d324/src` (D309 history + D308 output + D324 join), freshly rerun on
composed F20+D263+D278+D266. Reproduce red residuals: slot_id swap EQUAL, duplicate slot_id
EQUAL, 72 rows + empty slots EQUAL, ordinal-field mutation EQUAL.
Correction = minimal additive delta to `integrated.hpp` + fixture adapters only (no F20 edit,
no `FrameSlot`/`IntRow` size change): parse strict `slot`+`alloc_gen` owner identity sidecar
per slot (uint64 gen, presence/null/overflow flags), validate each arm's slot list
(missing/null/overflow/out-of-range >=256/duplicate slot id/duplicate owner generation),
compare ordered `(slot_id, alloc_gen)` identity (measured mismatch at earliest slot index),
require slots when rows>0, and compare parsed per-row ordinal fields (`o`, `emitted_in_run`,
`in.pl`) with malformed/missing sentinels (UNKNOWN) vs valid difference (MISMATCH).
Fail-closed: malformed/missing identity -> UNKNOWN; valid differing identity/ordinal ->
MISMATCH; valid sparse round-local IDs in same order -> EQUAL.

Falsifier: any remaining EQUAL on D324 swap/dup/empty/ordinal pins; any EQUAL on null,
overflow, out-of-range, order change, empty decisions, ordinal mutation, duplicate owner,
late cancellation; malformed treated as measured mismatch or vice versa; any regression in
old D294 23 / D307 29 red / D308 44 / D309 99 / D324 79 controls; any raw data leak; budget/RSS
breach; missing full-validation price.

## Artifact / command
`bash work/d332/run.sh`: verifies manifests, composes F20+D263+D278+D266 in isolated
`work/d332/scratch`, builds baseline `Q/d324/src` and candidate `src/`, runs both under
`flock -x .../limits/7 taskset -c 7` with `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror
-fno-fast-math -ffp-contract=off`, `ulimit -c 0 -f 16384`, `TMPDIR=out`,
`PYTHONDONTWRITEBYTECODE=1`; runs D294/D307/D308/D309/D324 verifiers + new `verify_d332.py`;
records baseline vs candidate equal compare median/spread and identity-validation ns cost.
Deliver `patch/d332_stream_identity.patch`, `src/d332_tests.hpp`, REPORT.md with first
remaining false green or verified coverage, statuses, cost and named next test for F.
