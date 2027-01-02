#!/usr/bin/env bash
# D203 C19 reproduction: pin verify, patch apply, permanent test delta red/green,
# and D191 source-slice guard check (original 45 -> candidate 0 -> mutant 45).
set -u
OUT="$(cd "$(dirname "$0")" && pwd)"
STUDY="${HM_STUDY:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}"
P="$STUDY/pinned/c18/candidate"
D="$STUDY/compare-v1/d191"
LOCK="$STUDY/limits/3"
cd "$OUT"
RUN=".run"
REC="receipts"
rm -rf "$RUN"
mkdir -p "$RUN" "$REC" "tmp"
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$OUT/tmp"
FLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"
run() { flock -x "$LOCK" taskset -c 3 "$@"; }
t0=$(date +%s%N)

# 1. Pinned input integrity and patch application.
( cd "$STUDY/pinned/c18" && sha256sum -c --quiet manifest.sha256 ) > "$REC/verify-pin.txt" 2>&1
rc_pin=$?
cp -a "$P" "$RUN/c19"
( cd "$RUN/c19" && patch -p1 --forward < "$OUT/c19.patch" ) > "$REC/apply-patch.txt" 2>&1
rc_patch=$?
if grep -q "offset\|fuzz" "$REC/apply-patch.txt"; then rc_patch=98; fi
cp -a "$RUN/c19" "$RUN/mutant"
cp "$P/runtime/src/forward.cpp" "$RUN/mutant/runtime/src/forward.cpp"
diff -qr "$RUN/c19" "$RUN/mutant" > "$REC/mutant-diff.txt" 2>&1
rc_mutdiff=$? # expected 1: only forward.cpp differs from candidate

# 2. Permanent runtime/tests checks.
mkdir -p "$RUN/gen_c19" "$RUN/gen_mutant" "$RUN/gen_pinned"
run python3 "$RUN/c19/runtime/tests/extract_split_kv.py" "$RUN/gen_c19/split_host.inc" > "$REC/extract-c19.txt" 2>&1
rc_ex_c19=$?
run python3 "$RUN/mutant/runtime/tests/extract_split_kv.py" "$RUN/gen_mutant/split_host.inc" > "$REC/extract-mutant.txt" 2>&1
rc_ex_mut=$?
run python3 "$P/runtime/tests/extract_split_kv.py" "$RUN/gen_pinned/split_host.inc" > "$REC/extract-pinned.txt" 2>&1
rc_ex_pin=$?

run g++ $FLAGS -I "$RUN/gen_c19" -I "$RUN/c19/runtime/include" -I "$RUN/c19/runtime/src" \
  -I "$RUN/c19/include" -I "$RUN/c19/transport/include" \
  "$RUN/c19/runtime/tests/test_split_kv.cpp" -o "$RUN/test_split_kv_c19" > "$REC/compile-c19-test.txt" 2>&1
rc_cc_c19=$?
run g++ $FLAGS -I "$RUN/gen_mutant" -I "$RUN/mutant/runtime/include" -I "$RUN/mutant/runtime/src" \
  -I "$RUN/mutant/include" -I "$RUN/mutant/transport/include" \
  "$RUN/mutant/runtime/tests/test_split_kv.cpp" -o "$RUN/test_split_kv_mutant" > "$REC/compile-mutant-test.txt" 2>&1
rc_cc_mut=$?
run g++ $FLAGS -I "$RUN/gen_pinned" -I "$P/runtime/include" -I "$P/runtime/src" \
  -I "$P/include" -I "$P/transport/include" \
  "$P/runtime/tests/test_split_kv.cpp" -o "$RUN/test_split_kv_pinned" > "$REC/compile-pinned-test.txt" 2>&1
rc_cc_pin=$?
run g++ $FLAGS -I "$RUN/c19/runtime/include" -I "$RUN/c19/runtime/src" -I "$RUN/c19/include" \
  -I "$RUN/c19/transport/include" \
  "$P/runtime/tests/test_split_kv_faults.cpp" -o "$RUN/test_split_kv_faults" > "$REC/compile-faults.txt" 2>&1
rc_cc_faults=$?

rc_run_c19=99; rc_run_mut=99; rc_run_pin=99; rc_run_faults=99
if [ "$rc_cc_c19" -eq 0 ]; then
  run /usr/bin/time -o "$REC/run-c19-test-time.txt" -f 'elapsed_s=%e maxrss_kb=%M' "$RUN/test_split_kv_c19" \
    > "$REC/run-c19-test.txt" 2>&1; rc_run_c19=$?
fi
if [ "$rc_cc_mut" -eq 0 ]; then
  run /usr/bin/time -o "$REC/run-mutant-test-time.txt" -f 'elapsed_s=%e maxrss_kb=%M' "$RUN/test_split_kv_mutant" \
    > "$REC/run-mutant-test.txt" 2>&1; rc_run_mut=$?
fi
if [ "$rc_cc_pin" -eq 0 ]; then
  run /usr/bin/time -o "$REC/run-pinned-test-time.txt" -f 'elapsed_s=%e maxrss_kb=%M' "$RUN/test_split_kv_pinned" \
    > "$REC/run-pinned-test.txt" 2>&1; rc_run_pin=$?
fi
if [ "$rc_cc_faults" -eq 0 ]; then
  run /usr/bin/time -o "$REC/run-faults-time.txt" -f 'elapsed_s=%e maxrss_kb=%M' "$RUN/test_split_kv_faults" \
    > "$REC/run-faults.txt" 2>&1; rc_run_faults=$?
fi
mut_mismatch=$(grep -c '^guard mismatch ' "$REC/run-mutant-test.txt" 2>/dev/null || true)

# 3. D191 source-slice check, adapted only to bind production idx_src.
mkdir -p "$RUN/check/split_check" "$RUN/check/orig" "$RUN/check/cand" "$RUN/check/mutant"
cp "$OUT/check/split_check.cpp" "$RUN/check/split_check/split_check.cpp"
run python3 "$D/extract_indep.py" "$P" "$RUN/check/orig/guard.inc" > "$REC/extract-guard-orig.txt" 2>&1
rc_ex_go=$?
run python3 "$D/extract_indep.py" "$RUN/c19" "$RUN/check/cand/guard.inc" > "$REC/extract-guard-cand.txt" 2>&1
rc_ex_gc=$?
run python3 "$D/extract_indep.py" "$RUN/mutant" "$RUN/check/mutant/guard.inc" > "$REC/extract-guard-mutant.txt" 2>&1
rc_ex_gm=$?

SRC="$RUN/check/split_check/split_check.cpp"
run g++ $FLAGS -I "$RUN/check/orig" -I "$D" -I "$P/runtime/include" -I "$P/runtime/src" \
  -I "$P/include" -I "$P/transport/include" "$SRC" -o "$RUN/split_check_orig" \
  > "$REC/compile-split-check-orig.txt" 2>&1
rc_cc_so=$?
run g++ $FLAGS -I "$RUN/check/cand" -I "$D" -I "$RUN/c19/runtime/include" -I "$RUN/c19/runtime/src" \
  -I "$RUN/c19/include" -I "$RUN/c19/transport/include" "$SRC" -o "$RUN/split_check_cand" \
  > "$REC/compile-split-check-cand.txt" 2>&1
rc_cc_sc=$?
run g++ $FLAGS -I "$RUN/check/mutant" -I "$D" -I "$RUN/mutant/runtime/include" \
  -I "$RUN/mutant/runtime/src" -I "$RUN/mutant/include" -I "$RUN/mutant/transport/include" \
  "$SRC" -o "$RUN/split_check_mutant" > "$REC/compile-split-check-mutant.txt" 2>&1
rc_cc_sm=$?

rc_sc_o=99; rc_sc_c=99; rc_sc_m=99
if [ "$rc_cc_so" -eq 0 ]; then
  run /usr/bin/time -o "$REC/run-split-check-orig-time.txt" -f 'elapsed_s=%e maxrss_kb=%M' "$RUN/split_check_orig" \
    > "$REC/run-split-check-orig.txt" 2>&1; rc_sc_o=$?
fi
if [ "$rc_cc_sc" -eq 0 ]; then
  run /usr/bin/time -o "$REC/run-split-check-cand-time.txt" -f 'elapsed_s=%e maxrss_kb=%M' "$RUN/split_check_cand" \
    > "$REC/run-split-check-cand.txt" 2>&1; rc_sc_c=$?
fi
if [ "$rc_cc_sm" -eq 0 ]; then
  run /usr/bin/time -o "$REC/run-split-check-mutant-time.txt" -f 'elapsed_s=%e maxrss_kb=%M' "$RUN/split_check_mutant" \
    > "$REC/run-split-check-mutant.txt" 2>&1; rc_sc_m=$?
fi

# Include-binding proof: preprocessed guard expression must come from the
# candidate-extracted guard (hash) and not the stale d191 copy.
run g++ $FLAGS -E -I "$RUN/check/orig" -I "$D" -I "$P/runtime/include" -I "$P/runtime/src" \
  -I "$P/include" -I "$P/transport/include" "$SRC" > "$REC/preprocessed-orig.ii" 2> "$REC/preprocess-orig.err"
run g++ $FLAGS -E -I "$RUN/check/cand" -I "$D" -I "$RUN/c19/runtime/include" -I "$RUN/c19/runtime/src" \
  -I "$RUN/c19/include" -I "$RUN/c19/transport/include" "$SRC" > "$REC/preprocessed-cand.ii" 2> "$REC/preprocess-cand.err"
run g++ $FLAGS -E -I "$RUN/check/mutant" -I "$D" -I "$RUN/mutant/runtime/include" \
  -I "$RUN/mutant/runtime/src" -I "$RUN/mutant/include" -I "$RUN/mutant/transport/include" "$SRC" \
  > "$REC/preprocessed-mutant.ii" 2> "$REC/preprocess-mutant.err"
bind_orig=$(grep -c -F 'split_request.distributed = idx_src && cr_u != 0u' "$REC/preprocessed-orig.ii" || true)
bind_cand=$(grep -c -F 'split_request.distributed = idx_src && cr_u != 0u' "$REC/preprocessed-cand.ii" || true)
bind_mut=$(grep -c -F 'split_request.distributed = idx_src && cr_u != 0u' "$REC/preprocessed-mutant.ii" || true)
rm -f "$REC/preprocessed-orig.ii" "$REC/preprocessed-cand.ii" "$REC/preprocessed-mutant.ii"

ms_o=$(grep -o 'world3_mismatches=[0-9]*' "$REC/run-split-check-orig.txt" | head -1 | cut -d= -f2)
ms_c=$(grep -o 'world3_mismatches=[0-9]*' "$REC/run-split-check-cand.txt" | head -1 | cut -d= -f2)
ms_m=$(grep -o 'world3_mismatches=[0-9]*' "$REC/run-split-check-mutant.txt" | head -1 | cut -d= -f2)
ms_o=${ms_o:-x}; ms_c=${ms_c:-x}; ms_m=${ms_m:-x}

# Candidate tree, artifact, and guard extraction hashes (relative paths only).
( cd "$RUN/c19" && find . -type f | sort | xargs sha256sum ) > "$REC/candidate-files.sha256"
( cd "$OUT" && sha256sum c19.patch check/split_check.cpp ) > "$REC/artifact-hashes.txt"
{
  ( cd "$RUN" && sha256sum check/orig/guard.inc check/cand/guard.inc check/mutant/guard.inc )
  printf '%s  d191/guard.inc\n' "$(sha256sum "$D/guard.inc" | cut -d' ' -f1)"
  printf '%s  d191/split_check.cpp\n' "$(sha256sum "$D/split_check.cpp" | cut -d' ' -f1)"
} > "$REC/guard-hashes.txt"

rm -rf "$RUN" "tmp"
t1=$(date +%s%N)
wall_ms=$(( (t1 - t0) / 1000000 ))

cat > "$REC/summary.txt" <<EOF
D203 C19 reproduction (core 3, serialized, CPU host only, no HIP/device)
pinned c18 manifest=8f431a26363a50c83a430e8b3d90d5a8f65679b7b203f91932505365d3869445
verify_pin=$rc_pin (expect 0)
patch_apply=$rc_patch (expect 0, no offset/fuzz)
mutant_diff_rc=$rc_mutdiff (expect 1: forward.cpp only)
extract: c19=$rc_ex_c19 mutant=$rc_ex_mut pinned=$rc_ex_pin (expect 0 0 0)
compile: c19_test=$rc_cc_c19 mutant_test=$rc_cc_mut pinned_test=$rc_cc_pin faults=$rc_cc_faults (expect 0s)
run: c19_test=$rc_run_c19 (expect 0) mutant_test=$rc_run_mut (expect 1, mismatches=$mut_mismatch expect 45) pinned_test=$rc_run_pin (expect 0) faults=$rc_run_faults (expect 0)
guard_extract: orig=$rc_ex_go cand=$rc_ex_gc mutant=$rc_ex_gm (expect 0 0 0)
split_check_compile: orig=$rc_cc_so cand=$rc_cc_sc mutant=$rc_cc_sm (expect 0 0 0)
split_check_run: orig=$rc_sc_o (expect 2, world3_mismatches=$ms_o expect 45) cand=$rc_sc_c (expect 0, world3_mismatches=$ms_c expect 0) mutant=$rc_sc_m (expect 2, world3_mismatches=$ms_m expect 45)
guard_binding_expr: orig=$bind_orig cand=$bind_cand mutant=$bind_mut (expect 0 1 0)
wall_ms=$wall_ms
EOF
cat "$REC/summary.txt"
if [ "$rc_pin" -ne 0 ] || [ "$rc_patch" -ne 0 ] || [ "$rc_mutdiff" -ne 1 ] ||
   [ "$rc_ex_c19" -ne 0 ] || [ "$rc_ex_mut" -ne 0 ] || [ "$rc_ex_pin" -ne 0 ] ||
   [ "$rc_cc_c19" -ne 0 ] || [ "$rc_cc_mut" -ne 0 ] || [ "$rc_cc_pin" -ne 0 ] || [ "$rc_cc_faults" -ne 0 ] ||
   [ "$rc_run_c19" -ne 0 ] || [ "$rc_run_mut" -ne 1 ] || [ "$mut_mismatch" -ne 45 ] ||
   [ "$rc_run_pin" -ne 0 ] || [ "$rc_run_faults" -ne 0 ] ||
   [ "$rc_ex_go" -ne 0 ] || [ "$rc_ex_gc" -ne 0 ] || [ "$rc_ex_gm" -ne 0 ] ||
   [ "$rc_cc_so" -ne 0 ] || [ "$rc_cc_sc" -ne 0 ] || [ "$rc_cc_sm" -ne 0 ] ||
   [ "$rc_sc_o" -ne 2 ] || [ "$rc_sc_c" -ne 0 ] || [ "$rc_sc_m" -ne 2 ] ||
   [ "$ms_o" != "45" ] || [ "$ms_c" != "0" ] || [ "$ms_m" != "45" ] ||
   [ "$bind_orig" -ne 0 ] || [ "$bind_cand" -ne 1 ] || [ "$bind_mut" -ne 0 ]; then
  echo "D203 RESULT FAIL"
  exit 1
fi
echo "D203 RESULT PASS"
