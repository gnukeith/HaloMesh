#!/usr/bin/env bash
# d181 run: serialized on locked core 8, bounded scratch inside own dir.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/tmp"
ulimit -c 0 -f 16384
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/8
mkdir -p tmp
flock -x "$LOCK" taskset -c 8 ./verify.sh > verify.log 2>&1
flock -x "$LOCK" taskset -c 8 g++ -O2 -std=c++20 -fno-fast-math -ffp-contract=off -w \
  -o probe probe.cpp
flock -x "$LOCK" taskset -c 8 ./probe > results.txt 2>&1
# independent compiler sanity (clang, same flags) for host float rounding identity
flock -x "$LOCK" taskset -c 8 clang++ -O2 -std=c++20 -fno-fast-math -ffp-contract=off -w \
  -o probe_clang probe.cpp
flock -x "$LOCK" taskset -c 8 ./probe_clang > results_clang.txt 2>&1
diff -u results.txt results_clang.txt > clang_diff.txt || true
echo "RUN_OK"
