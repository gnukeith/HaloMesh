#!/bin/bash
# me11 -- build and run the independent W2-skip comparator.
# One core, one job, serialized on the assigned EXCLUSIVE lock, no network,
# no hardware, no writes outside this directory.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$HERE/tmp"
mkdir -p "$TMPDIR"
ulimit -c 0 -f 16384

STUDY_ROOT="${STUDY_ROOT:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/neurons}"
LOCK="${LOCK:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/1}"
CORE="${CORE:-1}"
CXX="${CXX:-g++}"

flock -x "$LOCK" taskset -c "$CORE" \
  "$CXX" -O2 -std=c++20 -ffp-contract=off -fno-fast-math -mfma \
  -Wall -Wextra -o "$HERE/me11_probe" "$HERE/me11_probe.cpp"

flock -x "$LOCK" taskset -c "$CORE" \
  "$HERE/me11_probe" "$STUDY_ROOT/runs" > "$HERE/me11_probe.out"
echo "wrote $HERE/me11_probe.out"
