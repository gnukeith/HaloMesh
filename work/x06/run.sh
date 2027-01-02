#!/usr/bin/env bash
# Independent host check for the A81 reject-lane shadow.
# CPU only. No HIP, no v8 tree, no model, no network. One job on core 12.
set -u
cd "$(dirname "$0")"
ulimit -f 16384
ulimit -v 460800

CXX=g++
FLAGS="-std=c++20 -O2 -Wall -Wextra"
fail=0

build_run() {   # $1 = mutant bitmask, $2 = expected failing control ("" = must pass)
  m=$1
  want=$2
  bin=./host_check_m$1
  if ! $CXX $FLAGS -DHM_A81_MUTANT=$m -o "$bin" host_check.cpp 2>build_m$m.log; then
    echo "BUILD FAIL mutant=$m"; cat build_m$m.log; fail=1; return
  fi
  out=$(taskset -c 12 "$bin"); rc=$?
  echo "--- mutant=$m expected='${want:-none}'"
  echo "$out" | grep -E '^(MUTANT|CONTROL|RESULT)' || true
  if [ -z "$want" ]; then
    [ $rc -eq 0 ] || { echo "  EXPECTED PASS, got rc=$rc"; fail=1; }
  else
    echo "$out" | grep -q "^CONTROL $want .*FAIL" || { echo "  EXPECTED $want TO FAIL"; fail=1; }
  fi
  rm -f "$bin" build_m$m.log
}

build_run 0 ""
build_run 1 s5_stale_and_recycling
build_run 2 s4_occluded_outputs
build_run 4 s5_stale_and_recycling

echo
echo "--- v8 patch applies cleanly to pristine v8 sources"
rm -rf v8patch/chk && mkdir -p v8patch/chk && cp -r v8patch/a/. v8patch/chk/
( cd v8patch/chk && patch -p1 --dry-run < ../../reject_lane_v8.patch ) || fail=1
rm -rf v8patch/chk

echo
echo "--- the inserted forward.cpp block type-checks against the real header"
python3 gen_patch_syntax_check.py || fail=1
$CXX $FLAGS -DHM_A81_SHADOW=1 -fsyntax-only patch_syntax_check.cpp || fail=1
$CXX $FLAGS -fsyntax-only patch_syntax_check.cpp || fail=1
echo "patch_syntax_check: OK (shadow on and off)"

echo
if [ $fail -eq 0 ]; then
  echo "DISCRIMINATION: PASS (baseline passes, every guard removal fails its control)"
else
  echo "DISCRIMINATION: FAIL"
fi
exit $fail