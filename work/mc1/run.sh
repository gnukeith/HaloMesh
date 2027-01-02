#!/usr/bin/env bash
# mc1 reproducible command. One core, one job, exclusive lock 5.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/5
cd "$HERE"
ulimit -c 0
ulimit -f 16384
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$HERE"

flock -x "$LOCK" taskset -c 5 g++ -O2 -std=c++17 -Wall -Wextra -o dep_test dep_test.cpp
flock -x "$LOCK" taskset -c 5 ./dep_test > results.txt
echo "exit=$?" >> results.txt
cat results.txt