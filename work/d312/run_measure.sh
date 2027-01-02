#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4
mkdir -p meas/main meas/depth logs
for L in 0 100000; do for r in 1 2 3; do
  if [ $((r%2)) -eq 1 ]; then order="orig combined d274 futuse"; else order="futuse d274 combined orig"; fi
  for a in $order; do flock -x "$LOCK" taskset -c 4 ./build/h_$a measure --latency-ns $L --reps 2 --qd 64 > meas/main/${a}_L${L}_r${r}.txt; done
done; done
for qd in 1 128; do for r in 1 2; do
  if [ $((r%2)) -eq 1 ]; then order="combined d274 futuse"; else order="futuse d274 combined"; fi
  for a in $order; do flock -x "$LOCK" taskset -c 4 ./build/h_$a measure --latency-ns 20000 --reps 1 --qd $qd > meas/depth/${a}_qd${qd}_r${r}.txt; done
done; done
for a in orig combined d274 futuse; do flock -x "$LOCK" taskset -c 4 ./build/h_$a scan --reps 5 --qd 64 > logs/scan_${a}.txt; done
