#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1
d=$(mktemp -d "$PWD/.run.XXXXXX")
trap 'rm -rf -- "$d"' EXIT
export TMPDIR="$d"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2
flock -x "$LOCK" bash -c '
  set -euo pipefail
  taskset -c 2 rustc --edition 2024 --test -O window_debt.rs -o "$TMPDIR/window_debt_tests"
  taskset -c 2 "$TMPDIR/window_debt_tests" --test-threads=1
'
