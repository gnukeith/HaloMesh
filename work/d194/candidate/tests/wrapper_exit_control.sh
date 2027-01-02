#!/usr/bin/env bash
# d194 invalid-success control: the wrapper must exit nonzero when a 37-case
# mf3 suite fails. Copies the candidate harness (sources only) to
# out/wrapper_control, replaces ONLY tests/mf3suite_run.sh with a stub returning
# 1 (so both suites fail fast) and stubs the nested wrapper control to exit 0
# (no recursion). Every other step runs for real.
set -u
W="$(cd "$(dirname -- "$0")/.." && pwd)"
SRC="$W/out/wrapper_control"
export TMPDIR="$W/out" PYTHONDONTWRITEBYTECODE=1
umask 077
ulimit -c 0 -f 16384
rm -rf -- "$SRC"
mkdir -p "$SRC/tests" "$SRC/consumer" "$SRC/patch" "$SRC/out"
cp "$W"/tests/account.py "$W"/tests/build_host.sh "$W"/tests/compact_alias_control.py \
   "$W"/tests/field_inventory.py "$W"/tests/host.cpp "$W"/tests/mf3suite_run.sh \
   "$W"/tests/no_invented_fields.py "$W"/tests/overhead.py "$W"/tests/pair_repro.py \
   "$W"/tests/run_all.sh "$W"/tests/strict_regression.py "$W"/tests/unknown_key_control.py \
   "$W"/tests/verify_patch.sh "$SRC/tests/"
cp "$W"/consumer/validate_frames_v2.py "$W"/consumer/validate_frames_v3.py \
   "$W"/consumer/validate_frames_v4.py "$SRC/consumer/"
cp "$W"/patch/consumer_v3.patch "$W"/patch/consumer_v4_delta.patch "$SRC/patch/"
# Keep the real suite flow so its frames/captures exist for the later checks,
# but force the final exit status to 1 (the original mf7 failure: two cases).
sed 's#^run python3 tests/check.py$#run python3 tests/check.py\necho "SIMULATED FAILING 37-CASE SUITE: cancelled_failed and combined unknown vs expect clean"\nexit 1#' \
    "$W/tests/mf3suite_run.sh" > "$SRC/tests/mf3suite_run.sh"
grep -q "SIMULATED FAILING 37-CASE SUITE" "$SRC/tests/mf3suite_run.sh" || {
  echo "FAIL: could not build the forced-failing suite runner"; exit 2; }
chmod +x "$SRC/tests/mf3suite_run.sh"
cat > "$SRC/tests/wrapper_exit_control.sh" <<'STUB'
#!/usr/bin/env bash
# nested control stub: avoid recursion in the negative-control harness
echo "nested wrapper control skipped"
exit 0
STUB
chmod +x "$SRC/tests/wrapper_exit_control.sh"

bash "$SRC/tests/run_all.sh" > "$SRC/run_all.txt" 2>&1
wrapped_rc=$?
log="$SRC/run_all.txt"
failures=0
[ "$wrapped_rc" -ne 0 ] || { echo "FAIL: wrapper returned 0 while both mf3 suites returned 1"; failures=1; }
grep -q "mf3_suite_base_rc=1" "$log" || { echo "FAIL: wrapper summary lacks mf3_suite_base_rc=1"; failures=1; }
grep -q "mf3_suite_patched_rc=1" "$log" || { echo "FAIL: wrapper summary lacks mf3_suite_patched_rc=1"; failures=1; }
grep -q "paired_repro_rc=0" "$log" || { echo "FAIL: paired repro did not pass in control"; failures=1; }
grep -q "compact_rc=0" "$log" || { echo "FAIL: compact control did not pass in control"; failures=1; }
grep -q "field_inventory_rc=0" "$log" || { echo "FAIL: field inventory did not pass in control"; failures=1; }
grep -q "no_invented_fields_rc=0" "$log" || { echo "FAIL: no-invented-fields did not pass in control"; failures=1; }
grep -q "overhead_rc=0" "$log" || { echo "FAIL: overhead did not pass in control"; failures=1; }
grep -q "unknown_key_control_rc=0" "$log" || { echo "FAIL: unknown-key control did not pass in control"; failures=1; }
grep -q "strict_regression_rc=0" "$log" || { echo "FAIL: strict regression did not pass in control"; failures=1; }
grep -q "patch_rc=0" "$log" || { echo "FAIL: patch verification did not pass in control"; failures=1; }
{
  echo "wrapper_rc=$wrapped_rc"
  grep -E "^(paired_repro_rc=|.*FAILED rc=)" "$log" | tail -20
  echo "failures=$failures"
} | tee "$W/out/wrapper_control_result.txt"
exit "$failures"
