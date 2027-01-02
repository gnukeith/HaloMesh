#!/usr/bin/env bash
# MA16 reproducible command. Lock 4, core 4, one job.
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384
L=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4
flock -x "$L" taskset -c 4 g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror \
    -fno-fast-math -ffp-contract=off -o ma16 ma16.cpp
: > results.txt
for g in 0.00 0.20 0.40 0.60; do
  echo "===== g_oracle=$g =====" >> results.txt
  flock -x "$L" taskset -c 4 ./ma16 3200 greedy 0.02 "$g" >> results.txt 2>&1
done
for rho in 0.005 0.100; do
  echo "===== rho=$rho g=0.20 =====" >> results.txt
  flock -x "$L" taskset -c 4 ./ma16 3200 greedy "$rho" 0.20 >> results.txt 2>&1
done
echo "===== sampled g=0.20 =====" >> results.txt
flock -x "$L" taskset -c 4 ./ma16 3200 sampled 0.02 0.20 >> results.txt 2>&1
sha256sum ma16.cpp run.sh results.txt PLAN.md REPORT.md > manifest.sha256
