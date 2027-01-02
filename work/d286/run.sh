#!/usr/bin/env bash
# D286 one-command study: inputs, D271 red, MD7 zero-offset suites, D261, D280,
# joined identity harness, patch apply. Lock/core 0, no service/network/commits.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CYCLE=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
Q="$CYCLE/compare-v1"
export HERE CYCLE Q
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
mkdir -p "$HERE/out" "$HERE/tmp"
ulimit -c 0 -f 16384

{
  for d in "$Q/d271" "$Q/md7" "$Q/d239" "$Q/d261" "$Q/md6" "$Q/d280" "$CYCLE/pinned/md5d"; do
    echo "== $d =="
    (cd "$d" && sha256sum -c --quiet manifest.sha256 && echo OK) || { echo FAILED; exit 1; }
  done
  echo "== inputs.sha256 =="
  (cd "$CYCLE" && sha256sum -c --quiet "$HERE/inputs.sha256" && echo OK)
} | tee "$HERE/out/input_check.txt"

exec flock -x "$CYCLE/limits/0" taskset -c 0 bash -c '
set -euo pipefail
export TMPDIR="$HERE/tmp"

# ---- 1. D271 itself, unchanged copy, reproduce red ------------------------
rm -rf "$HERE/out/d271_repro"
mkdir -p "$HERE/out/d271_repro"
cp "$Q/d271/d271_exercise.py" "$HERE/out/d271_repro/d271_exercise.py"
(cd "$HERE/out/d271_repro" && sha256sum d271_exercise.py > script.sha256)
python3 -B "$HERE/out/d271_repro/d271_exercise.py" --observer-only \
  "$HERE/out/d271_repro/out/observer_only" > "$HERE/out/d271_repro/observer.log" 2>&1
set +e
python3 -B "$HERE/out/d271_repro/d271_exercise.py" > "$HERE/out/d271_repro/main.log" 2>&1
rc=$?
set -e
echo "$rc" > "$HERE/out/d271_repro/rc.txt"
test "$rc" = 1

# ---- 2. MD7 15-case suite: original vs D286 patched (same lock/core) ------
rm -rf "$HERE/out/suite_orig" "$HERE/out/suite_patch"
mkdir -p "$HERE/out/suite_orig" "$HERE/out/suite_patch"
HM_MD7_CYCLE="$CYCLE" HM_MD7_OUT="$HERE/out/suite_orig" \
  python3 -B "$Q/md7/md7_compare.py" > "$HERE/out/suite_orig/run.log" 2>&1
HM_MD7_CYCLE="$CYCLE" HM_MD7_OUT="$HERE/out/suite_patch" \
  python3 -B "$HERE/md7_compare.py" > "$HERE/out/suite_patch/run.log" 2>&1

# ---- 3. D261 exact-boundary check against D286 patched copy ---------------
rm -rf "$HERE/out/d261_check"
mkdir -p "$HERE/out/d261_check/out_orig" "$HERE/out/d261_check/out_patch"
cp "$Q/d261/d261_check.py" "$HERE/out/d261_check/d261_check.py"
cp "$HERE/md7_compare.py" "$HERE/out/d261_check/md7_compare.py"
cp "$HERE/out/suite_orig/cases.json" "$HERE/out/d261_check/out_orig/cases.json"
cp "$HERE/out/suite_patch/cases.json" "$HERE/out/d261_check/out_patch/cases.json"
(cd "$HERE/out/d261_check" && python3 -B d261_check.py > run.log 2>&1)

# ---- 4. D280 unchanged 51-check test --------------------------------------
rm -rf "$HERE/out/d280"
mkdir -p "$HERE/out/d280"
TMPDIR="$HERE/out/d280" HM_D280_CYCLE="$CYCLE" \
  python3 -B "$Q/d280/test_d280.py" > "$HERE/out/d280/run.log" 2>&1
grep -q "CHECKS 51/51 passed" "$HERE/out/d280/summary.txt"

# ---- 5. D286 additive joined-identity harness -----------------------------
python3 -B "$HERE/d286_harness.py" > "$HERE/out/harness_run.log" 2>&1

# ---- 6. Patch applies fuzz=0 to D261 base and reproduces tested hash ------
rm -rf "$HERE/out/patch_check"
mkdir -p "$HERE/out/patch_check"
cp "$Q/d261/md7_compare.py" "$HERE/out/patch_check/md7_compare.py"
(
  cd "$HERE/out/patch_check"
  patch -p1 --batch --fuzz=0 < "$HERE/md7_joined_identity_delta.patch" \
    > patch_apply.log 2>&1
  echo PATCH_APPLY_OK
  got=$(sha256sum md7_compare.py | awk "{print \$1}")
  want=$(sha256sum "$HERE/md7_compare.py" | awk "{print \$1}")
  if [ "$got" = "$want" ]; then echo "HASH_MATCH $got"; else
    echo "HASH_MISMATCH got=$got want=$want"; exit 1; fi
) > "$HERE/out/patch_check/patch_check.txt"

# ---- 7. Aggregate assertions ----------------------------------------------
python3 -B "$HERE/check_results.py"
'
