#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/6
cd "$HERE"
ulimit -c 0
ulimit -f 16384
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$HERE"
./build_d217.sh
# Existing mc13 suite/assertions unchanged as regression control.
for arm in base cand; do
  flock -x "$LOCK" taskset -c 6 "./build/mc13_$arm" suite > "mc13_suite_$arm.txt"
done
python3 mc13_compare.py mc13_suite_base.txt mc13_suite_cand.txt base cand > mc13_compare.txt || true
# d217 failure matrix and minimal counterexample set.
for arm in base cand upfront mutant; do
  flock -x "$LOCK" taskset -c 6 "./build/h_$arm" matrix > "matrix_$arm.txt"
done
for arm in base cand upfront; do
  flock -x "$LOCK" taskset -c 6 "./build/h_$arm" minimal > "minimal_$arm.txt"
done
# Reentrancy contract probe (separate process per arm).
for arm in base cand upfront; do
  flock -x "$LOCK" taskset -c 6 "./build/h_$arm" reentry > "reentry_$arm.txt"
done
# Paired interleaved first-submit measurement, both orders.
rm -f measure_raw.txt measure_raw_rev.txt
for round in 1 2 3 4 5; do
  for arm in base cand upfront; do
    flock -x "$LOCK" taskset -c 6 "./build/h_$arm" measure --reps 7 >> measure_raw.txt
  done
done
for round in 1 2 3 4 5; do
  for arm in upfront cand base; do
    flock -x "$LOCK" taskset -c 6 "./build/h_$arm" measure --reps 7 >> measure_raw_rev.txt
  done
done
cat measure_raw.txt measure_raw_rev.txt > measure_all_raw.txt
python3 aggregate_all_d217.py > measurement_summary_all.txt
python3 compare_d217.py matrix_base.txt matrix_cand.txt base cand > diff_base_cand.txt || true
python3 compare_d217.py matrix_base.txt matrix_upfront.txt base upfront > diff_base_upfront.txt || true
echo "d217 reproduction complete"
