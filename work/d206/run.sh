#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
QROOT="${QROOT:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1}"
C="${C:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}"
LOCK="$C/limits/6"

ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TMPDIR="$PWD"

for q in d184 d186 e224 me10 d167; do
  (cd "$QROOT/$q" && sha256sum -c --quiet manifest.sha256)
done
(cd "$QROOT" && sha256sum -c --quiet "$OLDPWD/inputs.sha256")

flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
flock -x "$LOCK" taskset -c 6 g++ "${flags[@]}" d206.cpp -o d206
flock -x "$LOCK" taskset -c 6 /usr/bin/time -v -o time.txt ./d206 > observed.txt
flock -x "$LOCK" taskset -c 6 python3 oracle_check.py "$QROOT"
rm -f d206
grep -E '^(CODEC|FMA_INV|SUBNORMAL_SWEEP|PAIR_CHAIN|TERM_GRID|KERNEL_SEARCH|D184_RAW|D184_PRODUCER|MAPPED|MUT_FOLD|RESULT)' observed.txt
