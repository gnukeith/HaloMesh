#!/usr/bin/env bash
# D259 paired measurement: 7 rounds x 2 reps per arm/case/latency,
# interleaved arm order, one core 1 under lock 1, synthetic io_uring only.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/1
cd "$HERE"
ulimit -c 0
ulimit -f 16384
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$HERE"
ROUNDS="${1:-7}"
REPS="${2:-2}"
mkdir -p meas
for L in 0 100000; do
  for r in $(seq 1 "$ROUNDS"); do
    if [ $((r % 2)) -eq 1 ]; then
      order="orig upfront d216 combined"
    else
      order="combined d216 upfront orig"
    fi
    for arm in $order; do
      flock -x "$LOCK" taskset -c 1 ./build/h216_$arm measure \
        --latency-ns "$L" --reps "$REPS" > "meas/${arm}_L${L}_r${r}.txt" 2>&1
    done
  done
done
echo "measurement done"
