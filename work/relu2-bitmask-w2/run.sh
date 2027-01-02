#!/usr/bin/env bash
# Bounded host verification replay for work/relu2-bitmask-w2.
# CPU 4, nice 19, hard 512 MiB AS, core=0. Zero GPU / hipcc invocation.
set -euo pipefail
umask 077

CPU_ID="${CPU_ID:-4}"
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/relu2-bitmask-w2.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

WARN=(-Wall -Wextra -Werror)
CXXFLAGS=(-std=c++20 -O2 -ffp-contract=off -fno-fast-math)
R() { prlimit --as=536870912 --core=0 --cpu=90 -- taskset -c "$CPU_ID" nice -n 19 "$@"; }

echo "== relu2-bitmask-w2 host verification CPU_ID=$CPU_ID"
echo "== no-FP64 device source check"
if grep -En '\b(double|float64)\b|(^|[^A-Za-z0-9_])f64([^A-Za-z0-9_]|$)' \
    relu2_bitmask_w2_spec.hpp relu2_bitmask_w2_gfx1151.hip; then
    echo "RELU2W2_FP64_CHECK FAIL"
    exit 1
fi
echo "RELU2W2_FP64_CHECK PASS"

echo "== build test (g++)"
R g++ "${CXXFLAGS[@]}" "${WARN[@]}" test_relu2_bitmask_w2.cpp -o "$WORK/test_gcc"
echo "== run test (g++)"
R "$WORK/test_gcc" > "$WORK/test_gcc.out"
tail -n 30 "$WORK/test_gcc.out"

echo "== build test (clang++)"
R clang++ "${CXXFLAGS[@]}" "${WARN[@]}" test_relu2_bitmask_w2.cpp -o "$WORK/test_clang"
echo "== run test (clang++)"
R "$WORK/test_clang" > "$WORK/test_clang.out"
if diff -u "$WORK/test_gcc.out" "$WORK/test_clang.out" > "$WORK/test_diff.out"; then
    echo "RELU2W2_COMPILER_PARITY PASS"
else
    tail -n 80 "$WORK/test_diff.out"
    echo "RELU2W2_COMPILER_PARITY FAIL"
    exit 1
fi

echo "== mock HIP host-syntax (no hipcc/GPU)"
MOCK_WARN=(-Wall -Wextra -Wpedantic -Wshadow -Werror)
R clang++ -x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -Imock_hip -I. \
    "${MOCK_WARN[@]}" relu2_bitmask_w2_gfx1151.hip
R clang++ -x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -Imock_hip -I. \
    "${MOCK_WARN[@]}" relu2_bitmask_w2_bench.hip
echo "RELU2W2_MOCK_HIP_SYNTAX PASS"

echo "== RELU2W2_RUN PASS"
