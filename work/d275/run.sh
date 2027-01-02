#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD"
ulimit -c 0 -f 16384
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/7 taskset -c 7 \
  python3 -B calendar.py | tee calendar.out
