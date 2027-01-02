#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD"
D=$(ls -d /tmp/hm-delivery-study.*)
flock -x "$D/review/cycle/limits/3" \
  taskset -c 3 python3 -B run_d329.py | tee results.txt
