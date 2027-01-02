#!/usr/bin/env bash
# D259 build: orig/upfront/d216/combined for D216 and D217 harnesses.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
Q=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/1
cd "$HERE"
ulimit -c 0
ulimit -f 16384
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$HERE"
mkdir -p build
FLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"

arm_dir() {
  case "$1" in
    orig) echo "$Q/d217/orig" ;;
    upfront) echo "$Q/d217/upfront" ;;
    d216) echo "$Q/d216-ready/d216/src" ;;
    combined) echo "$HERE/combined/src" ;;
  esac
}
arm_def() {
  case "$1" in
    orig) echo "" ;;
    upfront) echo "-DHM_HAS_NEW_VECS" ;;
    d216|combined) echo "-DHM_HAS_NEW_VECS -DHM_HAS_RETAIN" ;;
  esac
}

for arm in orig upfront d216 combined; do
  src="$(arm_dir "$arm")"
  def="$(arm_def "$arm")"
  flock -x "$LOCK" taskset -c 1 python3 harness/make_combined.py \
    harness/d216_harness.cpp "$src/engram_io.cpp" "build/d216_${arm}.cpp"
  flock -x "$LOCK" taskset -c 1 clang++ $FLAGS $def \
    -DHM_ARM_NAME="\"$arm\"" -I "$src" -o "build/h216_$arm" \
    "build/d216_${arm}.cpp"
  flock -x "$LOCK" taskset -c 1 python3 harness/make_combined.py \
    harness/d217_harness.cpp "$src/engram_io.cpp" "build/d217_${arm}.cpp"
  flock -x "$LOCK" taskset -c 1 clang++ $FLAGS $def \
    -DHM_ARM_NAME="\"$arm\"" -I "$src" -o "build/h217_$arm" \
    "build/d217_${arm}.cpp"
done
echo "built: orig upfront d216 combined (d216 and d217 harnesses)"
