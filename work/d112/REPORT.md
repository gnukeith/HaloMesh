# D112 REPORT — smallest exact v1-compatible split-summary framing

## Result
- Starting base: F13 header (reverse `-p1` of `f14/delta_f14_vs_f13.patch` on `f14/spec_telemetry.hpp` at `f13base/runtime/src/spec_telemetry.hpp`).
- Candidate header: `src/spec_telemetry.hpp` (`sha256 5116690d7a5a3371182603c5bc5a7408a4b7bde300d0d390a1ea9ea9a4ce553e`).
- Change (+118 / -51 diff lines): keep the v1 schema exactly (same keys, bucket names `1/2/3-4/5-8/9+`, all 23 group fields, units, detail kinds, accounting, 4096 cap). Split-summary selection now tries:
  1. full-name form;
  2. F13 compact delivery-alias form (`a/r/s/u/n/i/ok`, `cb`, `phase_scope` alias `batch_nonadd;no_cb`);
  3. compact form with only redundant trailing fractional zeros stripped from `%.6f` numbers (`32768.000000` -> `32768`, `0.000000` -> `0`, `102.400000` -> `102.4`). Same `%.6f` rounding, same JSON numeric value, same unit; no field or value removed.
  If none fits `<= 4096`, the summary is not emitted; `split.summary_missing` increments, end reports `summary_written:false`, and the terminal drain returns false. Detail frames still emit and remain exactly accounted.
- Added framing gates `fits_split_frame` for summary, detail frames, and terminator (never emit an oversized piece).
- F14's `kind:"bucket"` frames are not introduced and its deferral machinery is not included.

## Current path / cost and why this shape
- Inline path is unchanged (`<= kInlineAggregateBytes` 12288 -> one frame; `<= kMaxRecordBytes` 65536).
- Split path: F13 compact summary exceeded 4096 only on the last frames in the ordinary long_mixed workload: 2048 steps 4150 B, 8192 steps 4210 B.
  - After candidate: 2048 steps 3971 B (179 B shorter), 8192 steps 4035 B (175 B shorter). All 290 frames of each stream are `<= 4096`.
  - Parsed JSON of the candidate summary is deep-equal to the F13 summary (numerically identical fields), and all 288 detail frames are identical; only the end frame's `bytes_attempted`/`bytes_written` health counters shrink by the summary byte delta (expected ledger accounting).
- Field elimination was rejected: v1 does not explicitly mark bucket groups or baseline group/top-level fields as optional; omitting them would break the reader contract and would lose bucket values when injected detail drops occur. Trailing-zero removal is the only lossless, schema-neutral reduction used.

## Worst-case impossibility (explicit proof)
- `tests/lower_bound_proof.py` constructs a saturated value-complete v1 summary (all u64 fields = `2^64-1`, every nonzero field retained, compact v1 delivery aliases, every derived double conservatively replaced by 1-char `0`, and even the three empty containers removed):
  - result minimum **7681 bytes** (full form 7719 bytes), bucket groups alone 3351 bytes, against the **4096** cap (+3585 bytes over).
- Therefore no value-complete v1 summary can represent the saturated/high-scale all-census worst case; explicit failure is required. Candidate behavior in the white-box sweep: largest fit digits = 1/1 (4093-byte compact form); from digits 2 onward no form fits and the candidate fails explicitly (`summary_missing++`, `summary_written:false`, drain false, no oversized frame). Detail/terminator gates remain far below bound (max detail 1131 B, end 1620 B).

## Verification (all on CPU 6, one job, `ulimit -f 16384`, `ulimit -v 819200`)
Command: `bash tests/run.sh` — exit 0, `D112 RESULT: PASS` (`out/run.log`).
- `long_mixed` against candidate: steps 32/128/512/2048/8192 summary bytes `3974/4073/4052/3971/4035`, all `too_long=0`; F13 base negative control fails `too_long=1` at 2048/8192.
- `long_run` candidate: 32..8192 all `too_long=0`.
- `f13_adverse_framing` unchanged against candidate: `f13_checks=16082 failures=0`; frame log byte-identical to F13 base; original validator `validation_errors=0`.
- `d90/review_regression` unchanged against candidate: `review_checks=1509 failures=0`; original validator `validation_errors=0` (frame capture count varies across runs due its concurrent socket test; deterministic test assertions pass).
- D112 `alt_contract_test`: `alt_contract_checks=283308 failures=0`, including long_mixed, fixed-6 numeric round-trip exactness (C `strtod` equality), scale sweep, saturated explicit failure, loss accounting.
- Original unchanged `d90/validate_frames.py`:
  - `alt_lm_2048.jsonl`: frames=290, validation_errors=0
  - `alt_lm_8192.jsonl`: frames=290, validation_errors=0
  - `alt_failure_saturated.jsonl`: frames=515 (514 details + end, no summary), validation_errors=0
  - F14 negative control `f14_frames.jsonl`: frames=295, exactly 5 `bad detail kind 'bucket'` errors (reproduces coordinator finding).
- Independent parser/reconstruction (`tests/reconstruct_check.py`):
  - long_mixed 2048/8192: bucket ints exact, additive ms reconstructed via exact decimal->ns equal to summary buckets, derived `committed_per_ms` within printed rounding, summary totals equal saturated bucket sums, compact summary delivery equals full-name terminator delivery, `phase_scope` alias equals full scope.
  - lossless compare: summary JSON deep-equal and details equal to F13 for both streams (bytes 4150->3971, 4210->4035).
  - saturated failure stream: no summary, valid details/end, all detail indices/accounting exact, reconstructed steps saturated at `2^64-1`.

## Assumptions / counterargument / limits
- Assumes JSON numeric equality (same value/unit, fewer redundant fractional digits) is compatible with the v1 reader; verified with C `strtod` equality and Python JSON deep equality. Fixed `%.6f` remains for full-name forms, inline frames, detail frames, step frames, and terminators.
- Counterargument: deferring buckets to detail frames (F14) would fit far larger summaries, but v1's validator/reader only accepts detail kinds `by_S`, `slot`, `generation`; no schema-supported bucket detail representation exists without changing the reader/validator, which is prohibited.
- `f14_split_bound.cpp` is not a v1 test: it asserts the rejected `kind:"bucket"` contract, so it fails by construction and was not weakened or edited.
- `f13_sink_mixed_overflow.cpp` was not built because its generated F12 slice includes (`../gen/*.inc`) are absent; `f13_adverse_framing` (the F13 adverse test) and d90 regression were run instead.
[Local workflow details omitted.]

## Artifacts (relative to `work/d112/`)
- `PLAN.md`, `REPORT.md`
- `src/spec_telemetry.hpp` candidate; `f13base/runtime/src/spec_telemetry.hpp` reconstructed F13 base
- `out/candidate_delta_vs_f13.patch`
- `tests/run.sh`, `tests/alt_contract_test.cpp`, `tests/long_dump.cpp`, `tests/reconstruct_check.py`, `tests/lower_bound_proof.py`, `tests/inputs/*`
- `out/run.log`, `out/*.log`, `out/alt_lm_2048.jsonl`, `out/alt_lm_8192.jsonl`, `out/alt_failure_saturated.jsonl`, `out/lm_f13_2048.jsonl`, `out/lm_f13_8192.jsonl`, `out/checksums.txt`
