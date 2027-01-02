#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CYCLE=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
export HM_D280_CYCLE="$CYCLE"
export PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384
mkdir -p "$HERE/out"
export TMPDIR="$HERE/out"
(cd "$CYCLE/compare-v1" && sha256sum -c --quiet "$HERE/inputs.sha256")
exec flock -x "$CYCLE/limits/4" taskset -c 4 python3 -B "$HERE/test_d280.py"
