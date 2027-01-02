# D324 REPORT - join full original-history and output witnesses in one comparison

Owner `work/d324` only; lock/core 7; one job; coordinator F is integration owner/consumer.
Synthetic CPU L2/L3 on extracted f20+D263+D278+D266 source; no F20 library edit, hardware,
network, shared edits, deployment, approvals, messages, delegation or commits. Outputs are
aggregate verdicts, coordinates, counts and bytes only; no raw tokens, scores, seeds or frames.

## Inputs verified at outset (all accessible; none missing)
All manifests `sha256sum -c --quiet` rc=0: Q/d309, d308, d307, d294 (+supplement), d289
(+supplement), d278 (+supplement), d263 (+supplement), d266 (empty supplement noted),
d272 (empty supplement noted), d241, md6; `cycle/pinned/f20` manifest hash
`5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a` and tree rc=0.
Composed candidate pins exact: decision_capture `c0b843fa...`, spec_telemetry `648483df...`,
forward `86f194b3...`, runtime_internal `68b1b983...`, prefix `d00991f4...`, spec `93b55306...`.
D309+D308 patch stack applied fuzz=0; `patch/d324_join_witnesses.patch` applies fuzz=0 to a
fresh D309+D308 composed source and reproduces `src/{integrated.hpp,d309_tests.hpp,harness.cpp,
d324_tests.hpp}` byte-for-byte.

## Decision / changes (fixture-side only)
One comparison, `d294::compare_integrated_stream(a,b,wa,wb)`, now carries BOTH:
1. D309 history witness per decision at `ordered_inputs/history_state` (original `[0,len)` in
   fixed 1024-word chunks, request/reuse/pages/append/ring/observer, actual coordinate
   `5+abs_pos`), and
2. D308 output/stop/unknown fields (frame completeness, refused/truncated markers, ordered
   per-output callback outcomes, delivery census, per-decision stop settings, final state).
No F20 runtime file was changed. Fixed integration bug: `compare_integrated_stream` no longer
falls back to legacy `hist_tokens` when witness vectors are absent/empty for nonempty rows;
missing, short, extra, one-sided or zero-row-nonempty witnesses now return UNKNOWN
`history_state/history`. D309 direct tests and D308 44-case suite remain intact; legacy
`compare_integrated` retains its original D294/D307 behavior for the old regression controls.

## Independent red baseline reproduction (`out/baseline/d307_results.jsonl`, 29 cases)
Command: `bash work/d324/run.sh` builds unchanged Q/d307 source against the same composed
candidate and runs under `flock -x .../limits/7 taskset -c 7`.

| red witness | baseline D307 observed |
|---|---|
| `burst_history_409600_early_flip` | **EQUAL** false equal, words 9,308,160 |
| `burst_history_409600_ring_flip_coord` | MISMATCH history local **6789** (true 400005) |
| `burst_shared_vs_independent_callback` | **EQUAL** false equal, words 8,661,760 |
| `burst_eos_param_diff` | **EQUAL** false equal, words 8,661,760 |
| `refused_frame_false_equal` | **EQUAL** false equal (two different refused frames) |

## Expected vs observed (candidate run)
`bash work/d324/run.sh` -> rv=0, 20.4 s wall (19.2 s user), peak RSS **334,492 KiB
(326.7 MiB < 450 MiB, < 650 MiB)**. Independent verifiers: D308 COMPARE PASS (44/23/29
pinned 29/29); D294 VERIFY checks=91 failures=0 (35 extra frame-delta checks skipped because
out/delta/frames.jsonl is not emitted here); D309 VERIFY checks=316 failures=0,
d307_agree=29/29; D324 VERIFY checks=552 failures=0.

| suite/delta | observed |
|---|---|
| D294 integrated controls | cases=23 checks=5950 failed=0 (integrated.jsonl byte-identical to baseline) |
| D307 29 baseline cases inside candidate | cases=44 checks=18623 failed=0 (+15 D308 cases, +5273 checks) |
| D309 streaming history controls | cases=99 checks=18743 failed=0 |
| D324 joined controls | cases=87 checks=19744 failed=0 (79 controls + 4 residual pins + INFO totals) |
| D308 changed controls | callback shared/indep -> MISMATCH delivery/callback_outcomes 58/0; eos_id -> MISMATCH stop_settings/stop_settings 0/local1; refused -> UNKNOWN completeness/frame_refused -1/local3 |
| D324 72-row/8-stream equal | EQUAL; history words 29,491,488; logits words 9,308,160 |
| D324 409600 flips | pos0 r18 local5; pos100 r0 local105; pos400000 r36 local400005; last r63 local409604; appended last r71 local409612 |
| D324 lengths 0/65535/65536/65537/409600 | equal all EQUAL; first/last flips at exact local 5 and 5+L-1 (partial last chunks 65539/65540/65541) |
| D324 missing history | empty/one-side/short/extra/observer/stale/cancel/source/chain/short-fetch all UNKNOWN (empty witnesses row 72 -> history 0/-1/-1); never legacy fallback |
| D324 unknown frames | missing/truncated/refused/different marker/missing decisions/slots/count/slot/outcome/failed/stop/callback/census/final all UNKNOWN; refused same marker still UNKNOWN local3; null-vs-zero census MISMATCH local4 |
| D324 simultaneous faults | history r36 local400005 wins over later row50 meta, logits r10, callback r2, stop r3, final s2; meta r5 wins when earlier; history r0 wins over meta r5; ordered_inputs r0/local1 wins over history r5; logits r10 wins over callback r2 (fixed stage order); delivery r2 before stop; stop r1 before final s2 |
| D324 mismatch vs unavailable | history mismatch r0 local105 beats later missing frame; missing history beats later logit mutation; missing frame beats later callback mismatch; history r0 local15 beats missing frame |
| D324 duplicated/late status | callback permutation MISMATCH delivery r2; delivery census +1 MISMATCH r0/local0; late final/cancelled outcome MISMATCH final_state r7 local0/2; duplicate decision count UNKNOWN frame_decisions 72; slot count mismatch UNKNOWN stream_slots 0 |

Fixed stage order preserved: state(ordered_inputs/active_mask/epoch/history/request/reuse/
append/ring/sampling_mode) -> rank_evidence -> logits -> selection_draw -> commit_cancel ->
completeness -> delivery -> stop_settings -> final_state, with ascending actual row ordinal
inside each stage and fixed field order inside a row. Largest ordinal/slot reporting is by
the contract above; actual absolute coordinates are used (never ring alias 6789).

## Cost / uncertainty
- `sizeof(IntRow)=288 B`, `sizeof(FrameSlot)=52 B`, `sizeof(Witness)=184 B`; fixed history
  chunk workspace 8,192 B; 72 witness metadata 13,248 B + ring snapshots 2,097,152 B + page
  ids/contexts (D309 measurement). Legacy materialization avoided: 117,965,952 B/arm.
- Joined equal 72-row compare (history + logits + output fields, 3 CPU-time repeats median):
  **127,342,449 ns**; history words 29,491,488, logits words 9,308,160. Single-core host
  timing only; no speed/parity claim; D308 baseline/candidate full72 ratio 0.978 is noise.
- Peak RSS 334,492 KiB; D324 total elapsed 3.216 s CPU (includes ~2,000 word-level controls
  and multiple 409600-token witnesses). No raw data in `out/`.

## Smallest remaining false equal (pinned, not fixed here)
`residual_duplicate_slot_id` in `out/d324_results.jsonl`: on the identical 72-row joined
frame, changing **one** `uint32_t` field, `slots[7].slot_id` 7 -> 0 (duplicated stream status
id), returns **EQUAL** (words 9,308,160; 125,869,347 ns). Same root cause:
`residual_slot_id_swap` (slot ids 0/7 swapped) also returns EQUAL (126,666,463 ns), while
`d324_slot_count_mismatch` correctly returns UNKNOWN. Cause: D308 parses
`FrameSlot.slot_id_present/slot_id/slot_id_null` but `compare_integrated_impl` never compares
slot identity values, null flags, uniqueness or order. Also pinned:
`residual_nonempty_rows_empty_slots` returns **EQUAL** for 72 rows with `frame_slots_present`
true and `slots=[]` (missing stream status/census evidence is fail-open; 125,946,882 ns), and
`residual_json_ordinal_fields_ignored` returns **EQUAL** when parsed frame `json_emitted/
json_ems/json_pl` change (126,080,841 ns; D317 owns upstream ordinal joins).
Reproducer: `bash work/d324/run.sh`, cases named above in `out/d324_results.jsonl`.
Minimal fix cost: compare existing `slot_id` present/null/value and reject duplicate/null/
out-of-order slots for nonempty rows (and require nonempty slot status when rows>0); O(8)
slot comparisons, 0 B new wire bytes, FrameSlot layout unchanged (52 B), zero allocation.
The pinned compares are dominated by the 29.5M history words and 9.3M logit words; the added
slot scan is sub-microsecond [INFERENCE from 8-iteration scan, not separately timed].

## Controls kept / gaps / named next test for F
Kept all D294 23, D307 29 red baseline, D308 44 (+15), D309 99 direct, D324 79+4 controls and
their independent verifiers; md6 inputs untouched and manifest-clean (md6's Python ordinal-join
controls were not rerun; D317 owns separate upstream ordinal joins). Synthetic host-only; no
HIP/real weights/target/service. Named next test for coordinator F: integrate
`patch/d324_join_witnesses.patch` over D309+D308, then fix D308 `FrameSlot` identity/duplicate/
empty-slot validation and compare parsed frame ordinal fields; rerun this suite and require
the four residual pins to become UNKNOWN/MISMATCH while all 23/44/99/79 controls stay green.
