#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD"
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/3 \
  taskset -c 3 python3 -B run_d311.py | tee results.txt
