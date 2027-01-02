#!/bin/bash
# ME6 replay: verify the pinned inputs, build one harness, run the oracle.
set -euo pipefail
umask 077
ulimit -c 0 -f 16384 -v 665600
cd "$(dirname "$0")"
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
cycle=${CYCLE:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}
[ -d "$cycle" ] || { echo "set CYCLE to the review/cycle directory" >&2; exit 2; }
loader=$cycle/e09/kernels/runtime/src/hm_ml5
me2=$cycle/compare-v1/me2
a120=$cycle/compare-v1/a120
lock=$cycle/limits/7

tmp=$(mktemp -d "$TMPDIR/check.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT

{
  flock -x "$lock" taskset -c 7 bash -c 'cd "$1" && sha256sum -c --quiet "$2"' \
      _ "$cycle" "$PWD/inputs.sha256"
  echo "inputs verified"
  flock -x "$lock" taskset -c 7 "${CXX:-g++}" -std=c++17 -O2 -ffp-contract=off -fno-fast-math \
      -Wall -Wextra -I"$loader" -I"$me2" -I"$a120" me6_main.cpp "$loader/hm_ml5_loader.cpp" \
      -o "$tmp/probe"
  echo "built $tmp/probe"
  flock -x "$lock" taskset -c 7 python3 -IB me6_oracle.py "$tmp" "$cycle/public" "$tmp/probe"
} 2>&1 | tee replay.log
