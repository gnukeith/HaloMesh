#!/usr/bin/env bash
# D90 bounded CPU regression runner. CPU 4, one job, bounded files/RAM.
# Usage: run_regression.sh [src_dir] [out_dir]
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
SRC="${1:-$DIR/../scratch/kernels/runtime/src}"
OUT="${2:-$DIR/..}"
mkdir -p "$OUT"
BIN="$OUT/review_regression"
FRAMES="$OUT/regression_frames.jsonl"

(
  ulimit -f 32768
  ulimit -v 614400
  g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
      -pthread -I "$SRC" "$DIR/review_regression.cpp" -o "$BIN" || exit 2
  taskset -c 4 timeout 120 "$BIN" "$FRAMES" > "$OUT/review_regression.out" 2>&1
  rc=$?
  cat "$OUT/review_regression.out"
  if [ -s "$FRAMES" ]; then
    python3 "$DIR/validate_frames.py" "$FRAMES" || rc=1
  fi
  exit "$rc"
)
