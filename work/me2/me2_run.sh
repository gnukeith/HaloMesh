#!/bin/bash
# E2 replay: verify the pinned inputs, build one harness, run the oracle.
set -euo pipefail
umask 077
ulimit -c 0 -f 16384 -v 665600
cd "$(dirname "$0")"
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
cycle=${CYCLE:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}
[ -d "$cycle" ] || { echo "set CYCLE to the review/cycle directory" >&2; exit 2; }
loader=$cycle/e09/kernels/runtime/src/hm_ml5
e1=$cycle/compare-v1/a115
lock=$cycle/limits/7

tmp=$(mktemp -d "$TMPDIR/check.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT

{
  flock -x "$lock" taskset -c 7 bash -c 'cd "$1" && sha256sum -c --quiet "$2"' \
      _ "$cycle" "$PWD/inputs.sha256"
  echo "inputs verified"
  flock -x "$lock" taskset -c 7 g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math \
      -Wall -Wextra -I"$loader" -I"$e1" me2_main.cpp "$loader/hm_ml5_loader.cpp" \
      -o "$tmp/probe"
  echo "built $tmp/probe"
  flock -x "$lock" taskset -c 7 python3 -IB me2_oracle.py "$tmp" "$cycle/public" "$tmp/probe"
  flock -x "$lock" taskset -c 7 python3 -IB me2_shapes.py "$cycle/public" 409600 3
} 2>&1 | tee replay.log
