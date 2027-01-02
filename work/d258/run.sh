#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
CYCLE=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD"
ulimit -c 0
ulimit -f 16384
exec flock -x "$CYCLE/limits/0" taskset -c 0 python3 state_machine.py "$@"
