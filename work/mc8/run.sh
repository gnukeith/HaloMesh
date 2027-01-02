#!/usr/bin/env bash
# mc8 reproducible command. One core, one job, exclusive lock 7.
# No network, no drives, no targets, no model data, no background work.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/7
cd "$HERE"
ulimit -c 0
ulimit -f 16384
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$HERE"

if [ "${1:-}" = "--compile-only" ]; then
  flock -x "$LOCK" taskset -c 7 g++ -O2 -std=c++17 -Wall -Wextra -o engram_replay engram_replay.cpp
  exit 0
fi

flock -x "$LOCK" taskset -c 7 g++ -O2 -std=c++17 -Wall -Wextra -o engram_replay engram_replay.cpp
flock -x "$LOCK" taskset -c 7 ./engram_replay "$@" > results.txt 2>&1
echo "exit=$?"
