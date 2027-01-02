#!/bin/bash
# D274 paired measurement: interleaved arms, synthetic io_uring only, lock 6/core 6.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/6
cd "$HERE"
ulimit -c 0
if [ "$(ulimit -Hf)" = unlimited ] || [ "$(ulimit -Hf)" -ge 16384 ]; then
  ulimit -Sf 16384
fi
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$HERE"
ROUNDS="${1:-9}"
REPS="${2:-2}"
mkdir -p meas
for L in 0 100000; do
  for r in $(seq 1 "$ROUNDS"); do
    if [ $((r % 2)) -eq 1 ]; then
      order="orig upfront d216 d274 mc13"
    else
      order="mc13 d274 d216 upfront orig"
    fi
    for arm in $order; do
      flock -x "$LOCK" taskset -c 6 ./build/h_$arm measure \
        --latency-ns "$L" --reps "$REPS" > "meas/${arm}_L${L}_r${r}.txt" 2>&1
    done
  done
done
echo "measurement done"
