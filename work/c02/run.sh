#!/bin/bash
# C02 evidence driver. One job at a time, pinned to the assigned core 8.
set -u
cd "$(dirname "$0")"
BIN=./c02_engram_sched
LOG=c02_results.log
: > "$LOG"
run() { echo "### $*" >> "$LOG"; taskset -c 8 "$BIN" "$@" >> "$LOG" 2>&1; echo >> "$LOG"; }

run golden
run fault
run isolation
run all --steps 50 --bw 1.0 --step-ns 5676400000
for step in 5676400000 2838200000 1892133333; do
  for bw in 0.25 0.5 1.0 2.0; do
    run all --steps 50 --bw "$bw" --step-ns "$step"
  done
done
# tier1 capacity sensitivity: shorter prompt so a 1M-row cache can hold it
run all --steps 12 --bw 1.0 --step-ns 5676400000
# coarser chunk cost sensitivity at the 3x-prefill step time
run all --steps 50 --bw 1.0 --step-ns 1892133333 --tau-ns 500000
run all --steps 50 --bw 1.0 --step-ns 1892133333 --tau-ns 3000000
echo "driver done" >> "$LOG"
