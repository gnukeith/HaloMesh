#!/bin/bash
# A2 / MA2 reproducible build + run. Single core, one job, bounded output.
# Usage: bash work/ma2/run.sh [compiler]
set -euo pipefail
cd "$(dirname "$0")"
umask 077
ulimit -c 0
ulimit -f 16384
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/out"
mkdir -p out
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/3
CORE=3
compiler="${1:-g++}"
flock -x "$LOCK" taskset -c "$CORE" "$compiler" -std=c++20 -O2 -Wall -Wextra -Werror \
    -fno-fast-math -ffp-contract=off denominators.cpp -o out/ma2-denominators
flock -x "$LOCK" taskset -c "$CORE" ./out/ma2-denominators out > out/report.txt
tail -n 4 out/report.txt
sha256sum denominators.cpp run.sh out/report.txt out/summary.json > out/SHA256SUMS
cat out/SHA256SUMS