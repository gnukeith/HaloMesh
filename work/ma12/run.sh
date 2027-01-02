#!/usr/bin/env bash
# Reproduce the ma12 host proof on one core, one job, no HIP, no device, no service.
# Usage: ./run.sh /tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y16 [core]
set -uo pipefail
PIN="${1:?pinned y16 directory}"
CORE="${2:-7}"
HERE="$(cd "$(dirname "$0")" && pwd)"
LOCK="/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/$CORE"
cd "$HERE"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$HERE"
ulimit -c 0 -f 16384

python3 make_patch.py "$PIN" new_test.inc .
python3 gen.py "$PIN" patched_test_runtime.cpp .
python3 gen_variants.py .

CXXFLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"
flock -x "$LOCK" taskset -c "$CORE" g++ $CXXFLAGS -o harness harness.cpp
flock -x "$LOCK" taskset -c "$CORE" g++ $CXXFLAGS -o probe probe_consumer.cpp

{
  echo "== unit digests =="
  cat units.sha256
  echo
  echo "== new permanent test, one line per implementation =="
  for v in base cand rev nz nomask; do
    out="$(flock -x "$LOCK" taskset -c "$CORE" ./harness "$v" new 2>&1)"; rc=$?
    printf '%-7s new rc=%d %s\n' "$v" "$rc" "$(echo "$out" | head -1)"
  done
  echo
  echo "== existing pinned unordered checks, same implementations =="
  for v in base cand rev nz nomask; do
    out="$(flock -x "$LOCK" taskset -c "$CORE" ./harness "$v" old 2>&1)"; rc=$?
    printf '%-7s old rc=%d %s\n' "$v" "$rc" "$(echo "$out" | head -1)"
  done
  echo
  echo "== consumer sensitivity probe =="
  flock -x "$LOCK" taskset -c "$CORE" ./probe
  echo
  echo "== patch application =="
  ./verify_patch.sh "$PIN"
} 2>&1 | tee results.txt
