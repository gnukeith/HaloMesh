#!/usr/bin/env bash
# d194 reproducible runner (delta from mf7). One job, assigned core 1, one lock
# at a time.
#
#   bash tests/run_all.sh
#
# 1. rebuilds d140's producer host (pinned/f15 + mf2 producer patch) privately
# 2. runs the paired repro: d140's 8 modes and 65 controls through the base
#    reader (mf3 validate_frames_v2.py) and the repaired reader (v4)
# 3. runs mf3's own 37-case suite, unmodified, against the repaired reader on the
#    unpatched pinned producer
# 4. runs mf3's own 37-case suite against the MF2-patched (current) producer
# 5. runs the compact split-summary delivery control
# 6. proves the repaired reader depends on no invented producer field
#    (field_inventory.py, then no_invented_fields.py)
# 7. measures the repaired reader's validation cost against the base reader
# 8. decides whether refusing an unknown key is new or inherited
# 9. runs the strict clean-vs-eligibility vs task-success regression, including
#    invalid-success, unknown-as-zero and MF8 v2-key rejection controls
# 10. re-proves the patches reproduce v3 and v4 byte for byte
# 11. wrapper invalid-success control: a failing mf3 suite must make the wrapper
#     exit nonzero (the original mf7 wrapper returned 0)
#
# Inputs are read-only. Nothing is written outside $W.
set -u
W="$(cd "$(dirname -- "$0")/.." && pwd)"
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
V="$C/compare-v1"
export TMPDIR="$W/out" PYTHONDONTWRITEBYTECODE=1
umask 077
ulimit -c 0 -f 16384
mkdir -p "$W/out"
LOCK="$C/limits/1"
CORE=1
rc=0

echo "== 1/11 build the patched producer host"
flock -x "$LOCK" taskset -c "$CORE" bash "$W/tests/build_host.sh" || exit 2

echo "== 2/11 paired repro (d140 modes + 65 controls, base vs repaired reader)"
flock -x "$LOCK" taskset -c "$CORE" python3 "$W/tests/pair_repro.py" "$W/out/build" "$C" \
    > "$W/out/paired_repro.txt" 2>&1
pair_rc=$?
tail -22 "$W/out/paired_repro.txt"
[ "$pair_rc" -eq 0 ] || { echo "PAIRED REPRO FAILED rc=$pair_rc"; rc=1; }

for variant in mf3suite mf3suite_patched; do
  S="$W/$variant"
  rm -rf "$S"
  mkdir -p "$S"/{consumer,gen,tests,frames/neg,tmp,build}
  cp "$V/mf3/gen/gen_frames.cpp" "$S/gen/"
  cp "$V/mf3/tests/make_negatives.py" "$S/tests/"
  cp "$V/mf3/tests/check.py" "$S/tests/"
  cp "$W/consumer/validate_frames_v4.py" "$S/consumer/validate_frames_v2.py"
  cp "$W/tests/mf3suite_run.sh" "$S/run.sh"
done

echo "== 3/11 mf3 suite against the unpatched pinned producer"
bash "$W/mf3suite/run.sh" "$C/pinned/f15/candidate/runtime/src" > "$W/out/mf3_suite_base.txt" 2>&1
base_rc=$?
tail -8 "$W/out/mf3_suite_base.txt"
[ "$base_rc" -eq 0 ] || { echo "MF3 SUITE (PINNED PRODUCER) FAILED rc=$base_rc"; rc=1; }

echo "== 4/11 mf3 suite against the MF2-patched producer (current schema)"
bash "$W/mf3suite_patched/run.sh" "$W/out/build/runtime/src" > "$W/out/mf3_suite_patched.txt" 2>&1
patched_rc=$?
tail -8 "$W/out/mf3_suite_patched.txt"
[ "$patched_rc" -eq 0 ] || { echo "MF3 SUITE (MF2-PATCHED PRODUCER) FAILED rc=$patched_rc"; rc=1; }

echo "== 5/11 compact split-summary delivery control"
flock -x "$LOCK" taskset -c "$CORE" python3 "$W/tests/compact_alias_control.py" \
    "$W/out/build" "$C" > "$W/out/compact_alias_control.txt" 2>&1
compact_rc=$?
tail -6 "$W/out/compact_alias_control.txt"
[ "$compact_rc" -eq 0 ] || { echo "COMPACT CONTROL FAILED rc=$compact_rc"; rc=1; }

echo "== 6/11 no invented producer fields (inventory, then per-site injection)"
flock -x "$LOCK" taskset -c "$CORE" python3 "$W/tests/field_inventory.py" "$C" \
    > "$W/out/field_inventory.txt" 2>&1
inv_rc=$?
tail -6 "$W/out/field_inventory.txt"
[ "$inv_rc" -eq 0 ] || { echo "FIELD INVENTORY FAILED rc=$inv_rc"; rc=1; }
flock -x "$LOCK" taskset -c "$CORE" python3 "$W/tests/no_invented_fields.py" "$C" \
    > "$W/out/no_invented_fields.txt" 2>&1
nif_rc=$?
tail -14 "$W/out/no_invented_fields.txt"
[ "$nif_rc" -eq 0 ] || { echo "NO-INVENTED-FIELDS CONTROL FAILED rc=$nif_rc"; rc=1; }

echo "== 7/11 validation cost of the repaired reader (not an inference-speed claim)"
flock -x "$LOCK" taskset -c "$CORE" python3 "$W/tests/overhead.py" "$C" \
    > "$W/out/overhead.txt" 2>&1
ovh_rc=$?
cat "$W/out/overhead.txt"
[ "$ovh_rc" -eq 0 ] || { echo "OVERHEAD MEASUREMENT FAILED rc=$ovh_rc"; rc=1; }

echo "== 8/11 is refusing an unknown key new or inherited?"
flock -x "$LOCK" taskset -c "$CORE" python3 "$W/tests/unknown_key_control.py" "$C" \
    > "$W/out/unknown_key_control.txt" 2>&1
ukc_rc=$?
cat "$W/out/unknown_key_control.txt"
[ "$ukc_rc" -eq 0 ] || { echo "UNKNOWN-KEY CONTROL FAILED rc=$ukc_rc"; rc=1; }

echo "== 9/11 strict regression: clean telemetry vs task success vs eligibility, invalid success"
flock -x "$LOCK" taskset -c "$CORE" python3 "$W/tests/strict_regression.py" \
    "$W/out/build" "$C" > "$W/out/strict_regression.txt" 2>&1
strict_rc=$?
tail -30 "$W/out/strict_regression.txt"
[ "$strict_rc" -eq 0 ] || { echo "STRICT REGRESSION FAILED rc=$strict_rc"; rc=1; }

echo "== 10/11 patch verification (original v3 patch and v4 delta reproduce byte for byte)"
bash "$W/tests/verify_patch.sh" > "$W/out/patch_verify.txt" 2>&1
patch_rc=$?
tail -14 "$W/out/patch_verify.txt"
[ "$patch_rc" -eq 0 ] || { echo "PATCH VERIFICATION FAILED rc=$patch_rc"; rc=1; }

echo "== 11/11 wrapper invalid-success control (a failing mf3 suite must exit nonzero)"
bash "$W/tests/wrapper_exit_control.sh" > "$W/out/wrapper_exit_control.txt" 2>&1
wrap_rc=$?
cat "$W/out/wrapper_exit_control.txt"
[ "$wrap_rc" -eq 0 ] || { echo "WRAPPER EXIT CONTROL FAILED rc=$wrap_rc"; rc=1; }

echo
echo "paired_repro_rc=$pair_rc mf3_suite_base_rc=$base_rc mf3_suite_patched_rc=$patched_rc compact_rc=$compact_rc field_inventory_rc=$inv_rc no_invented_fields_rc=$nif_rc overhead_rc=$ovh_rc unknown_key_control_rc=$ukc_rc strict_regression_rc=$strict_rc patch_rc=$patch_rc wrapper_control_rc=$wrap_rc"
echo "overall_rc=$rc"
exit "$rc"
