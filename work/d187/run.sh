#!/usr/bin/env bash
# Repro: compile + selftest + 64-batch cost matrix on assigned core 0.
set -euo pipefail
export TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384 -v 665600
CXX=${CXX:-g++}
LOCK=${LOCK:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/0}
CORE=${CORE:-0}
flock -x "$LOCK" taskset -c "$CORE" bash -c "
  set -e
  $CXX -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror \
    -o d187_test d187_test.cpp
  ./d187_test --all
"
