#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$here"
lock=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/8
flock -x "$lock" taskset -c 8 g++ -O2 -std=c++17 -Wall -Wextra -Werror \
  -o witness witness.cpp
flock -x "$lock" taskset -c 8 ./witness | tee observed.txt
