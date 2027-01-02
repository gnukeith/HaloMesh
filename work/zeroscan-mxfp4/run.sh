#!/usr/bin/env bash
# Zero-scan MXFP4 CPU replay: CPU 4, nice 19, hard 512 MiB AS, 90 s CPU, core=0.
# Zero GPU/HIP builds, zero model bytes, zero network. Usage:
#   STUDY_ROOT=<study-root> CPU_ID=4 bash run.sh
set -euo pipefail
umask 077

: "${STUDY_ROOT:?set STUDY_ROOT to the study root containing lab/ and research128/}"
CPU_ID="${CPU_ID:-4}"
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/zeroscan-mxfp4.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

WARN=(-Wall -Wextra -Wpedantic -Wshadow -Werror)
CXXFLAGS=(-std=c++20 -O2 -ffp-contract=off -fno-fast-math -I. -I"$STUDY_ROOT/lab/group-310")
OBSINC=(-I"$STUDY_ROOT/research128/obl/full-a" -I"$STUDY_ROOT/lab/gdp-252" -I"$STUDY_ROOT/lab/dsa-272")
B() { taskset -c "$CPU_ID" nice -n 19 "$@"; }
R() { prlimit --as=536870912 --core=0 --cpu=90 -- taskset -c "$CPU_ID" nice -n 19 "$@"; }

echo "== zero-scan MXFP4 CPU_ID=$CPU_ID"
echo "== no-FP64 source check"
if grep -En '\b(double|float64)\b|(^|[^A-Za-z0-9_])f64([^A-Za-z0-9_]|$)' \
    zeroscan_mxfp4_spec.hpp zeroscan_mxfp4_gfx1151.hip; then
    echo "ZSCAN_FP64_FOUND FAIL"
    exit 1
fi
echo "ZSCAN_FP64_CHECK PASS"

echo "== build test (g++)"
B g++ "${CXXFLAGS[@]}" "${WARN[@]}" test_zeroscan_mxfp4.cpp -o "$WORK/test_gcc"
echo "== run test (g++)"
R "$WORK/test_gcc" > "$WORK/test_gcc.out"
cat "$WORK/test_gcc.out"

echo "== build test (clang++, direct observed.hpp)"
B clang++ "${CXXFLAGS[@]}" "${OBSINC[@]}" -DZEROSCAN_OBSERVED_DIRECT "${WARN[@]}" \
    test_zeroscan_mxfp4.cpp -o "$WORK/test_clang"
echo "== run test (clang++)"
R "$WORK/test_clang" > "$WORK/test_clang.out"
if diff -u "$WORK/test_gcc.out" "$WORK/test_clang.out" > "$WORK/test_diff.out"; then
    echo "ZSCAN_COMPILER_PARITY PASS"
else
    tail -n 80 "$WORK/test_diff.out"
    echo "ZSCAN_COMPILER_PARITY FAIL"
    exit 1
fi

echo "== mock HIP host-syntax (no hipcc/GPU)"
B clang++ -x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -Imock_hip -I. "${WARN[@]}" \
    zeroscan_mxfp4_gfx1151.hip
B clang++ -x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -DZEROSCAN_BUILD_PROBE -Imock_hip -I. \
    "${WARN[@]}" zeroscan_mxfp4_gfx1151.hip
echo "ZSCAN_MOCK_HIP_SYNTAX PASS"

echo "== ZSCAN_RUN PASS"
