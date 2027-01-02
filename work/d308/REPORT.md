# D308 REPORT — reject missing delivery and termination evidence

Owner `work/d308` only; lock/core 0; one job. Synthetic CPU only; no instrumentation,
service, HIP/Cargo, target, network, delegation or commits. Raw IDs, frames and scores
stayed in memory; `out/` contains only aggregate verdicts, coordinates, counts and bytes.

## Inputs verified at outset (all accessible, none missing)
`Q/d307` (and `Q/d307/manifest.sha256`), `Q/d294`, `d289`, `d278`, `d263`, `d266`, `d272`,
`d241`, `md6` manifests/supplements all `sha256sum -c --quiet` rc=0. `cycle/pinned/f20`
manifest hash `5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a`
verified; `sha256sum -c` rc=0. D307 baseline reproduced from `coord.sh` in own scratch
with embedded lock/core 15 retargeted to assigned 0/0: 29/29 ordinal and non-timing
fields agree with `Q/d307/out/d307_results.jsonl`, INTEGRATED cases=23 checks=5950
failed=0, D307 cases=29 checks=13350 failed=0.

## Patch (smallest synthetic source change)
`patch/d308_delivery_termination.patch` applies with `patch --fuzz=0 -p1` to the copied
D307 fixture source. It changes only `src/integrated.hpp` and `src/d307_tests.hpp`:
- `IntRow`: adds presence-flagged ordered callback outcome (`cb_present`,
  `cb_outcome`: 1 accepted, 2 refused, 3 suppressed, 4 unattempted, 0 missing) and
  stop settings (`stop_present`, `max_tokens`, `eos_id`, `eos_hit`).
- `ParsedDec`: parses emitted `sp` and `ds` groups from each decision JSON.
- `IntArm` / `FrameSlot`: adds frame completeness (`frame_present`, decision/slot keys,
  decision count), explicit `decisions_refused` marker fields (`count`, `need_bytes`,
  `limit_bytes`, short form count), truncation detection (top-level/array closure), and
  per-stream slot outcome, stop, delivery census with explicit-null distinction, plus
  fixture final state (`finished`, `emitted`).
- `compare_integrated`: after existing commit/cancel checks (preserving all old
  coordinates) adds stages `Completeness`, `Delivery`, `StopSettings`, `FinalState`:
  frame/stream completeness and refused/truncated marker; ordered per-output callback
  outcomes; per-stream delivery counts; per-decision stop settings; per-stream final
  state. Missing evidence returns `UNKNOWN`; missing is never defaulted to zero; explicit
  null is distinct from missing and from numeric zero; refused/truncated markers never
  return `EQUAL` (identical refused markers still yield `UNKNOWN`).
- Fixture adapters (`d307_tests.hpp`, `integrated.hpp` builders): record ordered callback
  outcomes from the actual `TokenSink` callback log plus latch/suppression reconstruction,
  parse frame slots/markers in memory, and bind per-stream final state. `make_window_arm`
  binds explicit complete synthetic evidence. Bench/expanded-row fixture arms update
  `frame_decision_count` to match their synthetic row count. No history check or history
  field was modified (D309).

Extraction gap made explicit: the pinned candidate frame/decision JSON carries per-stream
delivery counts and decision stop settings, but no per-output callback outcome. The
fixture adapter captures the ordered callback outcomes from actual callback invocations
(and sink latch suppression); any missing/unknown outcome is 0 and fails closed as
`UNKNOWN delivery callback_missing`. Executable fail-closed controls below exercise it.

## Command / artifacts
`bash work/d308/run.sh` (all compilation, extraction and runs under
`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/0 taskset -c 0`;
`ulimit -c 0 -f 16384`; `PYTHONDONTWRITEBYTECODE=1`; flags
`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`):
rc=0. Recreates pinned F20+D263+D278+D266 in own scratch, runs baseline unchanged D307
and candidate patched D308, compares against `Q/d307`, copies aggregate outputs to `out/`,
and removes `scratch/`. Artifacts: `PLAN.md`, `REPORT.md`, `run.sh`, `compare_d308.py`,
`patch/d308_delivery_termination.patch`, `out/{baseline,candidate}/`,
`out/compare_summary.txt`, `out/inputs.sha256`, `out/*.log`.

## Exact counts and overhead (measured)
| metric | baseline D307 | candidate D308 |
|---|---|---|
| integrated controls | cases=23 checks=5950 failed=0 | cases=23 checks=5950 failed=0; `integrated.jsonl` byte-identical |
| D307 suite | cases=29 checks=13350 failed=0 | cases=44 checks=18623 failed=0 |
| delta | — | +15 cases, +5273 checks |
| `sizeof(IntRow)` | 272 B | 288 B (+16 B) |
| wrapper row bytes (IntRow+LogitGen) | 376 B | 392 B (+16 B) |
| process peak RSS (`ru_maxrss`) | 334,400 KiB | 334,484 KiB (+84 KiB) |
| suite `elapsed_ns` (includes extra tests) | 1,303,346,864 | 1,743,264,224 |
| full72 equal single compare `n2` | 40,653,594 ns | 38,564,612 ns (ratio 0.9486; single sample, noise; no speed claim) |

Candidate adds one O(rows + slots) evidence scan per compare (plus equal-cost comparisons
of vectors); the full72 timing is single-sample and not a performance claim. Baseline and
candidate stderr are empty; all outputs within resource limits.

## Expected vs observed (all statuses)
Old D307 controls kept; only the known evidence gaps changed, with separate coordinates:
- `burst_shared_vs_independent_callback`: `EQUAL` -> `MISMATCH delivery callback_outcomes
  ordinal=58 rank=-1 local=0` (ordered outcomes first differ at stream7; shared census
  56/1/10 vs independent 65/1/1).
- `burst_eos_param_diff`: `EQUAL` -> `MISMATCH stop_settings stop_settings ordinal=0
  rank=-1 local=1` (`eos_id` differs).
- `refused_frame_false_equal`: `EQUAL` -> `UNKNOWN completeness frame_refused ordinal=-1
  rank=-1 local=3` (55-decision refused marker; identical marker fields still never equal).
- `burst_history_409600_early_flip` stays `EQUAL`; ring-flip coordinate stays history
  local 6789 and truncated history stays `UNKNOWN history_state history local 65541`
  (D309 untouched).
- All other 26 old rows keep verdict/stage/sub/coordinates/words (timing fields excluded
  per `compare_d308.py`); integrated 23 rows and all checks unchanged.

New D308 controls (all `CHECK`-asserted and passed):
- missing evidence: `d308_missing_frame` `UNKNOWN completeness frame_missing 0/-1/0`;
  `d308_missing_callback` `UNKNOWN delivery callback_missing 0/-1/0`;
  `d308_missing_stop` and `d308_missing_vs_zero_stop` `UNKNOWN stop_settings
  stop_settings_missing 0/-1/0`; `d308_missing_final` `UNKNOWN final_state
  final_state_missing 0/-1/0`.
- same-count permutation: `d308_same_count_permutation` `MISMATCH delivery
  callback_outcomes 0/-1/0` (swapped accepted/suppressed outcomes, identical totals).
- EOS after refusal: `d308_eos_after_refusal_equal` `EQUAL`; `d308_eos_after_refusal`
  `MISMATCH delivery callback_outcomes 33/-1/0` (refusal at index2 vs index5 of EOS
  stream; both finish with EOS).
- shared instances: `d308_shared_instances` `EQUAL` (two builds sharing one sink
  topology, census 56/1/10); `d308_shared_instance_census` `MISMATCH delivery
  delivery_census 0/-1/0` (per-stream census swapped, totals preserved).
- empty-vs-zero: `d308_empty_vs_zero` `UNKNOWN completeness frame_missing 0/-1/0`;
  `d308_zero_equal` `EQUAL` (explicit zero frame rows/slots); `d308_truncated_frame`
  `UNKNOWN completeness frame_truncated 0/-1/0`; `d308_refused_vs_zero` `UNKNOWN
  completeness frame_refused -1/-1/0`; `d308_refused_vs_missing` `UNKNOWN completeness
  frame_missing 0/-1/0`.

## Gaps / next for F
Synthetic extracted-source L2/L3 only; no hardware, weights, network or real payloads.
Per-output callback outcomes require fixture capture (source frame lacks them); frame
completeness/marker checks assume the observed single-step JSON layout. No history
changes (D309) and no review/approval performed. Coordinator F: integrate the patch into
the composed harness, keep D309 history suite alongside, and if real source evidence is
required for callback order, expose an ordered per-output delivery field in the producer
frame; until then keep fail-closed `callback_missing` and run this additive suite plus
D294/D309 controls.
