#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD"
ulimit -c 0 -f 16384
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/1 \
  taskset -c 1 python3 d287_state_calendar.py | tee calendar.out
