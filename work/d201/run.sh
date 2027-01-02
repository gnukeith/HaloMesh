#!/bin/bash
# D201 reproducible build/run for W2 shared-plan host prototype.
# Dev CPU only; no HIP/target build. Uses assigned core 1 and exclusive lock.
set -euo pipefail
cd "$(dirname "$0")"
Q="${Q:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1/e224}"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/1
export TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384
flock -x "$LOCK" taskset -c 1 g++ -std=c++20 -O3 -march=native \
  -ffp-contract=off -fno-fast-math -DNDEBUG -Wall -Wextra \
  -I "$Q" prototype.cpp -o prototype
flock -x "$LOCK" taskset -c 1 timeout 300 ./prototype > full.log 2>&1
python3 analyze.py full.log > analysis.txt
head -8 full.log
tail -2 full.log
