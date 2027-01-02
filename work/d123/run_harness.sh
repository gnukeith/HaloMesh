#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PIN="/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y10"
mkdir -p "$ROOT/build"
(
  cd "$PIN"
  sha256sum -c manifest.sha256 >/dev/null
)
grep -q '1u << 5' "$PIN/candidate/runtime/src/engine.cpp"
grep -q '1u << 6' "$ROOT/scratch/runtime/src/engine.cpp"
grep -q 'dspine2_shape.hpp' "$ROOT/scratch/runtime/src/spec.cpp"
grep -q 'shape_agreed' "$ROOT/scratch/runtime/src/dspine2.cpp"
awk '/^void dspine2_merge_topk\(/ {p=1} p {print} p && /^}$/ {exit}' \
  "$PIN/candidate/runtime/src/dspine2.cpp" > "$ROOT/build/merge_extracted.inc"
grep -q '^void dspine2_merge_topk(' "$ROOT/build/merge_extracted.inc"
tail -n 1 "$ROOT/build/merge_extracted.inc" | grep -q '^}$'
taskset -c 10 g++ -std=c++20 -O2 -Wall -Wextra \
  -I "$ROOT/scratch/runtime/src" -I "$ROOT/build" \
  "$ROOT/harness/shape_harness.cpp" -o "$ROOT/build/shape_harness"
(
  ulimit -v 819200
  ulimit -f 16384
  taskset -c 10 "$ROOT/build/shape_harness" "$PIN/candidate"
)
