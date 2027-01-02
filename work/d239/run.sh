#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LOCK="/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/8"
mkdir -p "$HERE/artifacts"
ulimit -c 0
ulimit -f 16384
ulimit -v 450000
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$HERE/artifacts"
cd "$HERE"
exec flock -x "$LOCK" taskset -c 8 python3 "$HERE/test_d239.py" "$@"
