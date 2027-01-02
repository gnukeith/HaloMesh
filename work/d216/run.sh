#!/bin/bash
# D216 replay: build orig/mc13/d216 strict C++20, run 69-case suites at
# qd=1/64/128, run negative mutants, then paired 9x2 measurement if enabled.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/5
cd "$HERE"
ulimit -c 0
if [ "$(ulimit -Hf)" -ge 16384 ]; then
  ulimit -Sf 16384
fi
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$HERE"
RUN_MEASURE="${RUN_MEASURE:-1}"

python3 make_mutants.py
bash build.sh
bash build_mutants.sh

for a in orig mc13 d216; do
  for qd in 1 64 128; do
    flock -x "$LOCK" taskset -c 5 ./build/h_$a suite --qd "$qd" \
      > "logs/suite_${a}_qd${qd}_final.txt" 2>&1
  done
done
for qd in 1 64 128; do
  for b in orig mc13; do
    python3 harness/compare.py "logs/suite_${b}_qd${qd}_final.txt" \
      "logs/suite_d216_qd${qd}_final.txt" "$b" d216 \
      > "logs/d216_vs_${b}_qd${qd}_final.txt" || true
    echo "qd=$qd d216 vs $b: $(tail -1 "logs/d216_vs_${b}_qd${qd}_final.txt")"
  done
done
for spec in "stale_stage 64" "stale_stage 1" "evict_stale 64" "evict_stale 128"; do
  set -- $spec
  m=$1
  qd=$2
  flock -x "$LOCK" taskset -c 5 ./build/h_mut_$m suite --qd "$qd" \
    > "logs/suite_mut_${m}_qd${qd}_final.txt" 2>&1 || true
  python3 harness/compare.py "logs/suite_d216_qd${qd}_final.txt" \
    "logs/suite_mut_${m}_qd${qd}_final.txt" d216 "mut_$m" \
    > "logs/mut_${m}_qd${qd}_final.txt" || true
  echo "mut_$m qd=$qd: $(tail -1 "logs/mut_${m}_qd${qd}_final.txt")"
done

if [ "$RUN_MEASURE" = "1" ]; then
  rm -rf meas
  bash measure.sh 9 2
  python3 aggregate_measure.py > logs/measurement_final.txt
  python3 paired.py > logs/paired_final.txt
fi
echo "replay done"
