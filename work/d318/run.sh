#!/usr/bin/env bash
# D318 one-command study: inputs, trial-identity harness, original/patched MD7 suites,
# D286 compatibility, fuzz=0 patch check. Lock/core 11, no service/network/commits.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CYCLE=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
Q="$CYCLE/compare-v1"
export HERE CYCLE Q
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
mkdir -p "$HERE/out" "$HERE/tmp"
ulimit -c 0
ulimit -f 16384 2>/dev/null || ulimit -f "$(ulimit -Hf)"

{
  for d in "$Q/d286" "$Q/d280" "$Q/md7" "$Q/md9" "$Q/d290" "$Q/d261" \
           "$Q/d271" "$Q/d239" "$Q/md6" "$CYCLE/pinned/md5d"; do
    echo "== $d =="
    (cd "$d" && sha256sum -c --quiet manifest.sha256 && echo OK) || { echo FAILED; exit 1; }
  done
  echo "== inputs.sha256 =="
  (cd "$CYCLE" && sha256sum -c --quiet "$HERE/inputs.sha256" && echo OK)
} | tee "$HERE/out/input_check.txt"

exec flock -x "$CYCLE/limits/11" taskset -c 11 bash -c '
set -euo pipefail
export TMPDIR="$HERE/tmp"

# ---- 1. D318 independent trial-identity harness ---------------------------
/usr/bin/time -v -o "$HERE/out/time_harness.txt" \
  python3 -B "$HERE/d318_harness.py" > "$HERE/out/harness_run.log" 2>&1

# ---- 2. Original MD7 15-case suite (unchanged pinned input) ---------------
rm -rf "$HERE/out/suite_orig"
mkdir -p "$HERE/out/suite_orig"
 HM_MD7_CYCLE="$CYCLE" HM_MD7_OUT="$HERE/out/suite_orig" \
  /usr/bin/time -v -o "$HERE/out/time_suite_orig.txt" \
  python3 -B "$Q/md7/md7_compare.py" > "$HERE/out/suite_orig/run.log" 2>&1

# ---- 3. D318 patched MD7 15-case suite (no trial supplied) ----------------
rm -rf "$HERE/out/suite_patch"
mkdir -p "$HERE/out/suite_patch"
 HM_MD7_CYCLE="$CYCLE" HM_MD7_OUT="$HERE/out/suite_patch" \
  /usr/bin/time -v -o "$HERE/out/time_suite_patch.txt" \
  python3 -B "$HERE/md7_compare.py" > "$HERE/out/suite_patch/run.log" 2>&1

# ---- 4. D286 joined-identity harness against the D318 patched copy --------
rm -rf "$HERE/out/d286_compat"
mkdir -p "$HERE/out/d286_compat"
 cp "$Q/d286/d286_harness.py" "$HERE/out/d286_compat/d286_harness.py"
 cp "$HERE/md7_compare.py" "$HERE/out/d286_compat/md7_compare.py"
 /usr/bin/time -v -o "$HERE/out/time_d286_compat.txt" \
  python3 -B "$HERE/out/d286_compat/d286_harness.py" \
  > "$HERE/out/d286_compat/run.log" 2>&1

# ---- 5. Delta applies fuzz=0 to D286 base and reproduces tested hash ------
rm -rf "$HERE/out/patch_check"
mkdir -p "$HERE/out/patch_check"
cp "$Q/d286/md7_compare.py" "$HERE/out/patch_check/md7_compare.py"
(
  cd "$HERE/out/patch_check"
  patch -p1 --batch --fuzz=0 < "$HERE/md7_trial_identity_delta.patch" \
    > patch_apply.log 2>&1
  echo PATCH_APPLY_OK
  got=$(sha256sum md7_compare.py | awk "{print \$1}")
  want=$(sha256sum "$HERE/md7_compare.py" | awk "{print \$1}")
  if [ "$got" = "$want" ]; then echo "HASH_MATCH $got"; else
    echo "HASH_MISMATCH got=$got want=$want"; exit 1; fi
) > "$HERE/out/patch_check/patch_check.txt"

# ---- 6. Aggregate assertions ----------------------------------------------
/usr/bin/time -v -o "$HERE/out/time_check.txt" \
  python3 -B "$HERE/check_results.py"

# ---- 7. Inputs still untouched --------------------------------------------
{
  echo "== post-run inputs.sha256 =="
  (cd "$CYCLE" && sha256sum -c --quiet "$HERE/inputs.sha256" && echo OK)
} | tee "$HERE/out/post_input_check.txt"
'
