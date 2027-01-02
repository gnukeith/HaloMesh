#!/bin/bash
# Y04 reproducible run: one job, assigned core, bounded file size, no network.
set -euo pipefail
cd "$(dirname "$0")"
ulimit -f 16384
g++ -O2 -std=c++20 -Wall -o y04_tail_plan y04_tail_plan.cpp
taskset -c 10 ./y04_tail_plan "$@"
