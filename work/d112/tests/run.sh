#!/usr/bin/env bash
# D112 bounded CPU6, one job, 800 MiB, 16 MiB file cap runner.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CYC="/tmp/hm-delivery-study.CoKUaGGX/review/cycle"
IN="$ROOT/tests/inputs"
OUT="$ROOT/out"
SRC="$ROOT/src"
BASE="$ROOT/f13base/runtime/src"
F14="$CYC/f14"
mkdir -p "$OUT"
ulimit -f 16384
ulimit -v 819200
CXX="g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -pthread"
FAIL=0
note() { printf '%s\n' "$*"; }
run_logged() { local log="$1"; shift; "$@" > "$log" 2>&1; }
must() { # <description> <command...>
  local desc="$1"; shift
  "$@"
  local rc=$?
  if [ "$rc" -ne 0 ]; then
    note "FAILED($rc): $desc"
    FAIL=1
  else
    note "OK: $desc"
  fi
}

# 1. Build candidate and base binaries.
$CXX -I "$SRC" "$IN/long_mixed.cpp" -o "$OUT/long_mixed_alt" || exit 2
$CXX -I "$BASE" "$IN/long_mixed.cpp" -o "$OUT/long_mixed_f13base" || exit 2
$CXX -I "$SRC" "$IN/long_run.cpp" -o "$OUT/long_run_alt" || exit 2
$CXX -I "$SRC" "$IN/f13_adverse_framing.cpp" -o "$OUT/f13_adverse_alt" || exit 2
$CXX -I "$BASE" "$IN/f13_adverse_framing.cpp" -o "$OUT/f13_adverse_base" || exit 2
$CXX -I "$SRC" "$IN/review_regression.cpp" -o "$OUT/d90_reg_alt" || exit 2
$CXX -I "$SRC" "$ROOT/tests/alt_contract_test.cpp" -o "$OUT/alt_contract_test" || exit 2
$CXX -I "$SRC" "$ROOT/tests/long_dump.cpp" -o "$OUT/long_dump_alt" || exit 2
$CXX -I "$BASE" "$ROOT/tests/long_dump.cpp" -o "$OUT/long_dump_f13base" || exit 2
$CXX -I "$F14" "$IN/f14_split_bound.cpp" -o "$OUT/f14_test" || exit 2

# 2. Run candidate test suites on CPU 6.
must "long_mixed alt (32..8192, all frames <=4096)" \
  run_logged "$OUT/long_mixed_alt.log" taskset -c 6 timeout 120 "$OUT/long_mixed_alt"
if grep -q 'too_long=1' "$OUT/long_mixed_alt.log"; then note "FAILED: long_mixed saw too_long=1"; FAIL=1; fi
must "long_run alt" \
  run_logged "$OUT/long_run_alt.log" taskset -c 6 timeout 120 "$OUT/long_run_alt"
must "f13 adverse framing alt" \
  run_logged "$OUT/f13_adverse_alt.log" taskset -c 6 timeout 120 "$OUT/f13_adverse_alt" "$OUT/f13_adverse_alt.frames"
must "d90 original review_regression alt" \
  run_logged "$OUT/d90_reg_alt.log" taskset -c 6 timeout 180 "$OUT/d90_reg_alt" "$OUT/d90_reg_alt.frames"
must "D112 alt_contract_test" \
  run_logged "$OUT/alt_contract_test.log" taskset -c 6 timeout 180 "$OUT/alt_contract_test" "$OUT"

# 3. Dump large streams (2048/8192) from candidate and F13 base.
for s in 2048 8192; do
  must "long_dump alt $s" \
    run_logged "$OUT/alt_lm_$s.out" taskset -c 6 timeout 120 "$OUT/long_dump_alt" "$s" "$OUT/alt_lm_$s.jsonl"
  must "long_dump f13base $s" \
    run_logged "$OUT/lm_f13_$s.out" taskset -c 6 timeout 120 "$OUT/long_dump_f13base" "$s" "$OUT/lm_f13_$s.jsonl"
done

# 4. Original validator on all candidate streams.
for f in "$OUT/f13_adverse_alt.frames" "$OUT/d90_reg_alt.frames" "$OUT/alt_lm_2048.jsonl" \
         "$OUT/alt_lm_8192.jsonl" "$OUT/alt_failure_saturated.jsonl"; do
  b="$(basename "$f")"
  must "original validator: $b" \
    run_logged "$OUT/validate_$b.log" python3 "$CYC/d90/validate_frames.py" "$f"
done

# 5. Independent reconstruction + lossless numeric comparison vs F13.
must "independent reconstruction (long_mixed 2048/8192 + failure stream)" \
  run_logged "$OUT/reconstruct.log" python3 "$ROOT/tests/reconstruct_check.py" \
    "$OUT/alt_lm_2048.jsonl" "$OUT/alt_lm_8192.jsonl" "$OUT/alt_failure_saturated.jsonl"
for s in 2048 8192; do
  must "lossless JSON-equality compare $s" \
    run_logged "$OUT/compare_$s.log" python3 "$ROOT/tests/reconstruct_check.py" --compare \
      "$OUT/lm_f13_$s.jsonl" "$OUT/alt_lm_$s.jsonl"
done

# 6. Lower-bound proof for unrepresentable saturated worst case.
must "saturated v1 lower-bound proof" \
  run_logged "$OUT/lower_bound.log" python3 "$ROOT/tests/lower_bound_proof.py"

# 7. Negative controls.
taskset -c 6 timeout 120 "$OUT/long_mixed_f13base" > "$OUT/long_mixed_f13base.log" 2>&1
rc=$?
if [ "$rc" -eq 0 ] || ! grep -q 'too_long=1' "$OUT/long_mixed_f13base.log"; then
  note "FAILED: F13 base negative control did not fail the byte bound"
  FAIL=1
else
  note "OK: F13 base negative control fails byte bound (exit $rc, too_long=1)"
fi
must "f13 adverse base run" \
  run_logged "$OUT/f13_adverse_base.log" taskset -c 6 timeout 120 "$OUT/f13_adverse_base" "$OUT/f13_adverse_base.frames"
if ! cmp -s "$OUT/f13_adverse_alt.frames" "$OUT/f13_adverse_base.frames"; then
  note "FAILED: adverse frames changed"; FAIL=1
else
  note "OK: adverse frames byte-identical to F13 base"
fi
# (d90 includes a concurrent socket drain, so its captured frame count is
# intentionally racy; only deterministic adverse/ordinary frames are compared.)
# F14 negative control: its own test passes, but its 5 bucket detail frames
# fail the unchanged original validator.
taskset -c 6 timeout 120 "$OUT/f14_test" "$OUT/f14_frames.jsonl" > "$OUT/f14_test.log" 2>&1
python3 "$CYC/d90/validate_frames.py" "$OUT/f14_frames.jsonl" > "$OUT/f14_validator.log" 2>&1
rc=$?
if [ "$rc" -eq 0 ] || [ "$(grep -c "bad detail kind 'bucket'" "$OUT/f14_validator.log")" -ne 5 ]; then
  note "FAILED: F14 validator negative control did not show 5 bucket-kind errors (rc=$rc)"
  FAIL=1
else
  note "OK: F14 negative control reproduces 5 bad detail kind 'bucket' errors"
fi

# 8. Record checksums of candidate, tests and read-only inputs.
sha256sum "$SRC/spec_telemetry.hpp" "$ROOT/tests/"*.py "$ROOT/tests/"*.cpp "$ROOT/tests/run.sh" \
  "$IN/"* > "$OUT/checksums.txt"

if [ "$FAIL" -ne 0 ]; then
  note "D112 RESULT: FAIL"
  exit 1
fi
note "D112 RESULT: PASS"
