#!/bin/sh
# Source-bound host controls for D107. Development CPU only, core 3, one job,
# 800 MiB address-space cap (KiB), bounded files. No HIP build or hardware.
set -eu
HERE=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
WORK=$(dirname "$HERE")
CYCLE=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
BASE="$CYCLE/pinned/d05/base"
CAND="$CYCLE/pinned/d05/candidate"
OUT="$WORK/out"
rm -rf "$OUT"
mkdir -p "$OUT/patched/hip" "$OUT/patched/runtime/src" "$OUT/patched/runtime/tests"
for f in hip/engram_operand.hpp hip/linear.hip \
         runtime/src/runtime_ops.hip runtime/src/forward.cpp \
         runtime/src/runtime_internal.hpp runtime/src/prefix.cpp \
         runtime/src/workspace.cpp runtime/tests/test_runtime.cpp; do
    cp "$CAND/$f" "$OUT/patched/$f"
done
(cd "$OUT/patched" && patch -p1 -s --batch --forward --no-backup-if-mismatch < "$WORK/delta.patch")

taskset -c 3 python3 -I -B "$HERE/extract.py"
taskset -c 3 python3 -I -B "$HERE/check.py"
taskset -c 3 clang++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math \
  -Wall -Wextra -Wno-unknown-pragmas -Wno-unused-parameter \
  -I "$HERE" -I "$OUT" -I "$OUT/patched/hip" -I "$BASE/hip" -I "$BASE/include" \
  -o "$OUT/diff" "$HERE/diff.cpp"

set +e
( ulimit -f 16384; ulimit -v 819200; exec taskset -c 3 "$OUT/diff" "${1:-4}" ) > "$OUT/diff.log" 2>&1
status=$?
set -e
cat "$OUT/diff.log"
exit $status
