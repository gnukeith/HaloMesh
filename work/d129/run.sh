#!/bin/bash
set -euo pipefail
ulimit -c 0 -f 16384 -v 450560
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$(cd "$(dirname "$0")" && pwd -P)"
cycle=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
cd "$cycle"
sha256sum -c "$TMPDIR/INPUTS.sha256" --quiet
cd "$TMPDIR"
exec flock -x "$cycle/limits/5" taskset -c 5 bash -c '
  python3 -I -B tape.py &&
  echo "--- minimal.py ---" &&
  python3 -I -B minimal.py
'
