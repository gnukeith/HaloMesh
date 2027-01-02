# D332 REPORT — reject mismatched or missing stream identities

Owner `work/d332` only; lock/core 7; one job; coordinator F is integration owner/consumer.
Critical F engineering, synthetic CPU L2/L3 on extracted F20+D263+D278+D266 source.
No F20 library edit (`sizeof(IntRow)=288`, `sizeof(FrameSlot)=52`, `sizeof(Witness)=184`
unchanged); no hardware/network/HIP/Cargo/target/service/approval/commit.

## Inputs / command / hashes

All referenced inputs accessible at outset, none missing: `Q/d324,d317,d308,d309,d307,
d278,d266,d263` manifests + nonempty supplements `sha256sum -c --quiet` rc=0;
`cycle/pinned/f20` manifest `5f8cee64...e235a` tree rc=0. `Q/d324/out` and `Q/d317/out`
are intentionally omitted, so D324 red was regenerated fresh in `work/d332/out/baseline_d324`
(`bash work/d332/run.sh`, rv=0, ~45 s wall incl. all verifiers/timing repeats).

Input binds: `out/inputs.sha256`; composed candidate pins: `out/pins.sha256`
(`decision_capture c0b843fa…`, `spec_telemetry 648483df…`, `forward 86f194b3…`).
`patch/d332_stream_identity.patch` applies `--fuzz=0` to fresh `Q/d324/src` and reproduces
`src/{integrated.hpp,d307_tests.hpp,d309_tests.hpp,d324_tests.hpp,d332_tests.hpp,harness.cpp,
verify_d324.py,verify_d332.py}` byte-for-byte (checked in `run.sh`).
Source hashes: `integrated.hpp 8203be08…`, `d332_tests.hpp 2e502511…`,
`verify_d332.py 7cae9fd1…`, `verify_d324.py b65f906e…`, `run.sh 59d523f8…`,
`patch b24912b1…`. All output hashes in `out/checksums.txt`.

Composed pins `patch/d263+d278+d266` applied fuzz=0; extraction `logs/extract.out`.
Commands: baseline D324 = `Q/d324/src/harness.cpp`; baseline D307 = `Q/d307/src/harness.cpp`;
candidate = `src/harness.cpp`; all `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror
-fno-fast-math -ffp-contract=off -DD263_DELTA`, `ulimit -c 0 -f 16384`,
`TMPDIR=work/d332/scratch`, `PYTHONDONTWRITEBYTECODE=1`, `flock -x .../limits/7 taskset -c 7`.

## Decision / minimal correction (fixture side only)

`compare_integrated_impl` now:
1. **Ordered slot identity** (`validate_stream_slots`, Completeness after frame/count checks,
   earliest slot index): require slot_id key present, non-null, `<=UINT32_MAX`, `<256`
   (`spec_telem::kMaxSlots`), `alloc_gen` key present, non-null, no decimal overflow; reject
   duplicate slot_id and duplicate `alloc_gen` owner within an arm; then compare ordered
   `(slot_id, alloc_gen)` (measured MISMATCH local 0/1). `slot_id`/`alloc_gen` parse is strict
   decimal with overflow detect; malformed/over-range/duplicate/null -> UNKNOWN.
   `FrameSlot` layout is unchanged; owner gen lives in parallel `IntArm::slot_owner` (16 B/slot).
2. **Missing slots**: nonempty decision rows (`na>0`) with empty slot list -> UNKNOWN
   `stream_slots` ordinal 0 local 4; zero-row/zero-slot legal empty step stays EQUAL.
3. **Row ordinals** (State, per row after RowMeta fields): compare parsed frame `"o"`,
   `"emitted_in_run"`, `"in.pl"` (`json_emitted/json_ems/json_pl`); absent/null -> Missing
   sentinel and overflow/width violation (`>u32`, `>u8`) -> Overflow sentinel -> UNKNOWN
   `frame_ordinal` local 0/1/2; valid different values -> MISMATCH local 0/1/2.
4. **Strict evidence parse**: slot/alloc_gen/delivery/marker decimals overflow-checked;
   mixed null/number or >u32 delivery -> `delivery_census_missing` UNKNOWN; invalid stop
   code (`<0/>4`) -> UNKNOWN `stream_slots` local 5; outcome invalid (`<=0/>6`) ->
   `stream_incomplete`; refused markers overflow -> absent. No new wire bytes; invalid values
   are never wrapped or defaulted to 0.

Contract: **malformed/missing identity -> UNKNOWN** (even identical on both arms);
**valid differing identity/ordinal -> MISMATCH** at earliest slot/row; valid sparse round-local
IDs in the same order -> EQUAL; earlier stage/row wins (State -> rank -> logits -> selection ->
commit -> completeness -> delivery -> stop -> final).

## Baseline red reproduced fresh (`out/baseline_d324/d324_results.jsonl`)

| D324 residual pin | baseline | corrected D332 |
|---|---|---|
| `residual_slot_id_swap` | EQUAL ("-" -1/-1/-1, words 9,308,160, 129.9 ms) | MISMATCH completeness/stream_identity 0/-1/0 |
| `residual_duplicate_slot_id` | EQUAL (133.8 ms) | UNKNOWN completeness/stream_identity 7/-1/7 |
| `residual_nonempty_rows_empty_slots` | EQUAL (132.6 ms) | UNKNOWN completeness/stream_slots 0/-1/4 |
| `residual_json_ordinal_fields_ignored` | EQUAL (128.8 ms) | MISMATCH history_state/frame_ordinal 0/-1/0 |

D307 red baseline preserved (`out/baseline/d307_results.jsonl`): 29/29 match `Q/d307` ref
(excluding timing); D308 COMPARE PASS: shared vs independent -> MISMATCH delivery 58/-1/0,
EOS param -> MISMATCH stop_settings 0/-1/1, refused marker -> UNKNOWN frame_refused -1/-1/3,
history early flip EQUAL / ring 6789 / truncated 65541 unchanged.

## Expected vs observed — candidate full matrix (all green)

| suite | observed |
|---|---|
| D294 integrated | cases=23 checks=5950 failed=0 (`verify_integrated` 91/0) |
| D307 29 red + D308 15 | cases=44 checks=18623 failed=0; `Q/d307` 29/29 pinned diff |
| D309 streaming history | cases=99 checks=18743 failed=0; verify 316/0, d307_agree=29/29 |
| D324 joined controls | cases=87 checks=19744 failed=0 (79 controls + 4 residuals + totals); **all 83 non-residual rows identical verdict/coords/words to baseline**; verify_d324 552/0 |
| D332 new matrix | cases=70 checks=21051 failed=0; verifier 537/0, 64 controls + 6 INFO |
| process | peak RSS 334,692 KiB (326.8 MiB); harness stderr empty; D332 elapsed 3.02 s |

New D332 statuses (all `expected == observed`, full JSONL in `out/d332_results.jsonl`):

- **Equal/positive**: `d332_burst72_equal` (EQUAL words 9,308,160, hwords 29,491,488),
  `d332_sparse_round_local_equal` (slot ids {2,9,17,64,127,200,254,255}),
  `d332_mini_plain_equal`, `d332_parsed_slots_base_equal`, `d332_parsed_ordinal_equal`,
  `d332_empty_decisions_zero_rows_equal`, `d332_late_cancel_parsed_equal`.
- **Slot identity measured MISMATCH**: `d332_sparse_order_change` 2/-1/0,
  `d332_owner_order_change` 0/-1/1, `d332_slot_record_reorder` 0/-1/0,
  `d332_mini_slot_order_swap` 1/-1/0, `d332_mini_owner_mismatch` 3/-1/1,
  `d332_mini_slot_reorder` 2/-1/0, `d332_parsed_order_change` 3/-1/0,
  `d332_late_cancel_owner_mismatch` 7/-1/1 (all completeness/stream_identity).
- **Null / missing**: `d332_parsed_slot_null` 3/-1/1, `d332_parsed_slot_key_absent` 3/-1/0,
  `d332_parsed_ownergen_missing` 3/-1/4, `d332_parsed_ownergen_null` 3/-1/5,
  `d332_dual_null_not_equal` 5/-1/1, `d332_late_cancel_null_slot` 7/-1/1
  (all UNKNOWN completeness/stream_identity; parsed null cancelled record never EQUAL).
- **Overflow / range**: `d332_parsed_slot_overflow_u32/u64` 3/-1/2,
  `d332_parsed_ownergen_overflow` 3/-1/6, `d332_parsed_slot_out_of_range` 3/-1/3,
  `d332_parsed_slot_huge_range` 3/-1/3,
  `d332_delivery_overflow` + `d332_delivery_null_mix` -> UNKNOWN delivery/
  delivery_census_missing 3/-1/0.
- **Duplicate owner**: `d332_dup_owner_one_side` + `d332_dup_owner_both` 4/-1/8,
  `d332_dup_slot_both` 7/-1/7, `d332_parsed_dup_slot_id` 3/-1/7,
  `d332_parsed_dup_owner_gen` 3/-1/8, `d332_dual_dup_slot_not_equal` 6/-1/7,
  `d332_dual_dup_owner_not_equal` 6/-1/8 (all UNKNOWN completeness/stream_identity).
- **Empty decisions/slots**: `d332_empty_decisions_nonempty_rows` -> UNKNOWN
  completeness/frame_decisions 1/-1/0; `d332_one_row_empty_slots` + residual -> UNKNOWN
  stream_slots 0/-1/4; `d332_empty_decisions_missing_one_side` -> frame_decisions 0/-1/0;
  `d332_empty_slots_key_missing_zero_rows` -> frame_slots 0/-1/0;
  `d332_empty_decisions_zero_rows_equal` EQUAL.
- **Ordinal mutation**: `d332_residual_json_ordinal_fields`/`d332_ordinal_o_mutation`/
  `d332_parsed_ordinal_mutation` -> MISMATCH history_state/frame_ordinal 0/-1/0;
  `d332_ordinal_ems_mutation` 5/-1/1, `d332_ordinal_pl_mutation` 71/-1/2,
  `d332_ordinal_earliest_row` 3/-1/0; missing one/both -> UNKNOWN 0/-1/2 / 0/-1/0;
  ems overflow -> UNKNOWN 0/-1/1; parsed overflow -> UNKNOWN 0/-1/0; parsed `pl:null` ->
  UNKNOWN 0/-1/2.
- **Malformed stop/outcome**: `d332_parsed_stop_invalid` -> UNKNOWN completeness/stream_slots
  3/-1/5; `d332_parsed_outcome_invalid` -> UNKNOWN stream_incomplete 3/-1/0.
- **Late cancellation**: valid identity cancel equal; cancel vs plain parsed -> MISMATCH
  delivery/delivery_census 7/-1/4 (explicit-null delivery differs); cancel vs plain same
  delivery -> MISMATCH final_state/final_state 7/-1/2 (outcome); null-slot cancel -> UNKNOWN
  completeness/stream_identity 7/-1/1 (null slot); owner change -> MISMATCH 7/-1/1.
- **Precedence**: `history_row0_before_json_row5` -> MISMATCH history 0/-1/105;
  `json_row0_before_history_row5` -> frame_ordinal 0/-1/0; `history_before_identity` ->
  history 0/-1/105; `logits_before_identity` -> logits 10/2/43071; `identity_before_delivery`
  -> stream_identity 2/-1/0; `identity_before_final` -> 0/-1/0; `identity_earliest_index`
  -> UNKNOWN stream_identity 2/-1/3 (earlier than later slot5 swap).

## Cost / uncertainty (single-core 7, CPU-time CLOCK_PROCESS_CPUTIME_ID)

- **Validation checks isolated**: `validate_stream_slots` median **161 ns** (20,001 reps;
  8 slots: 544 B scanned incl. owner sidecar; min/median noise ~tens ns).
- **Strict frame parser**: `parse_frame_evidence` median **433,382 ns** on the real 51,785 B
  72-decision/8-slot frame (51 reps; ≈119 MB/s scan, one pass, no second JSON parse; adds
  slot_owner vector alloc 128 B once then reuses capacity).
- **Full joined equal compare** (72 rows, 29,491,488 history + 9,308,160 logit words):
  alternating process runs baseline D324 4 runs median **130.02 ms** (127.0–140.8),
  candidate 3 runs median **132.07 ms** (130.7–132.5) -> **+2.05 ms / +1.58%**; in-process
  9 reps median 130.69 ms (min 129.54, max 173.75 outlier). Ablation builds disabling the
  added checks still show ~+4 ms, so the delta is a conservative layout/heap-order upper
  bound; the new check itself is ~0.16 µs.
- **Legacy `compare_integrated` full72** (`burst_full72_equal.n2`): baseline median 32.56 ms
  (31.7–33.8) vs candidate 36.23 ms (35.9–36.4), **+11.3%** (same layout/heap effect; no
  semantic change to legacy path). The single-sample `compare_d308` ratio is 1.08–1.17.
- **Memory**: `SlotOwner` 16 B; `IntArm` 184 B (+ vector header 24 B + 16 B/slot heap =
  152 B for 8 streams); `IntRow/FrameSlot/Witness` unchanged 288/52/184; no per-row alloc;
  peak RSS 334,692 KiB < 450 MiB (same as baseline 334,612 KiB; +80 KiB noise).
- Uncertainty: CPU timing ±3–5% across runs; synthetic frames only; no real tape.

## Gaps / first remaining false green / next test

Verified coverage: D324 4 pins + 64 D332 controls + all preserved D307/D308/D309/D294/D324
controls; no false green in exercised slot status/owner/ordinal/empty/cancel matrix.
Smallest remaining false green (not fixed here, named for D317/F): **decision-row owner
fields** `s` (plan slot), `g` (alloc_gen), `sl` (slot_index), `es` (engine slot), `seq` in the
decision JSON are not stored/validated against the frame slot `(slot, alloc_gen)` owner; only
row `RowMeta`/epoch + `json_*` ordinals + frame slot list are compared. Mutating only one
row's JSON `g`/`es` (keeping IntRow meta/epoch) still compares EQUAL by construction; D317's
multi-frame join owns upstream `(run,seq,alloc_gen,ordinal,rank)` binding.
Named next test for coordinator F: parse/store per-row `(seq, engine_slot, alloc_gen,
plan_slot)` in `IntRow`/sidecar, require each row owner matches a unique frame slot owner and
that duplicated row owner across two slots fails UNKNOWN, then rerun `run.sh` + `verify_d332`
and require the new row-owner mutation controls red->fixed with old 23/44/99/87 counts green.
Integration: apply `patch/d332_stream_identity.patch` over D324/D309/D308 composed tree
(keeps 52 B FrameSlot/288 B IntRow); consume `src/d332_tests.hpp` + `verify_d332.py`;
no test-gate removals (old 79+44+99+23 controls identical, residual pins flipped as intended).
