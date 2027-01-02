#!/usr/bin/env bash
# mc2 run: one job, assigned core, exclusive lock, bounded files.
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/6
exec flock -x "$LOCK" taskset -c 6 ./mc2 "$@"
