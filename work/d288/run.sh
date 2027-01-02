#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD"
ulimit -c 0 -f 16384
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2 taskset -c 2 \
  python3 -B repro.py | tee repro.out
