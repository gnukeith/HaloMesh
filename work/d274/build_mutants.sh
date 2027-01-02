#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/6
cd "$HERE"
ulimit -c 0
if [ "$(ulimit -Hf)" = unlimited ] || [ "$(ulimit -Hf)" -ge 16384 ]; then
  ulimit -Sf 16384
fi
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$HERE"
mkdir -p build
python3 make_mutants.py
FLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"
for m in mut_stage mut_row; do
  flock -x "$LOCK" taskset -c 6 clang++ $FLAGS -DHM_HAS_NEW_VECS -DHM_HAS_RETIRE \
    -DHM_ARM_SOURCE="\"$HERE/$m/engram_io.cpp\"" -DHM_ARM_NAME="\"$m\"" \
    -I "$HERE/$m" -o "build/h_$m" harness/harness.cpp
  flock -x "$LOCK" taskset -c 6 ./build/h_$m suite --qd 64 > "logs/suite_${m}_qd64_final.txt" 2>&1 || true
  python3 harness/compare.py logs/suite_d274_qd64_final.txt "logs/suite_${m}_qd64_final.txt" d274 "$m" > "logs/cmp_${m}_vs_d274_qd64.txt" || true
  echo "$m: $(tail -1 "logs/cmp_${m}_vs_d274_qd64.txt")"
done
