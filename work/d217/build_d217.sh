#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/6
cd "$HERE"
ulimit -c 0
ulimit -f 16384
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$HERE"
mkdir -p build
FLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"
build_one() { # arm source dir define extra
  local arm="$1" src="$2" def="$3"
  flock -x "$LOCK" taskset -c 6 python3 make_combined.py d217_harness.cpp "$src/engram_io.cpp" "build/combined_${arm}.cpp"
  flock -x "$LOCK" taskset -c 6 g++ $FLAGS $def -DHM_ARM_NAME="\"$arm\"" -I "$src" -o "build/h_$arm" "build/combined_${arm}.cpp"
}
build_one base orig ""
build_one cand patched "-DHM_HAS_NEW_VECS"
build_one upfront upfront "-DHM_HAS_NEW_VECS"
build_one mutant mutant "-DHM_HAS_NEW_VECS"

# Unchanged mc13 harness as a regression control (strict flags, combined TU).
for arm in base cand; do
  src=orig; [ "$arm" = cand ] && src=patched
  flock -x "$LOCK" taskset -c 6 python3 make_combined.py mc13_harness.cpp "$src/engram_io.cpp" "build/mc13_${arm}.cpp"
  def=""; [ "$arm" = cand ] && def="-DHM_HAS_NEW_VECS"
  flock -x "$LOCK" taskset -c 6 g++ $FLAGS $def -DHM_ARM_NAME="\"$arm\"" -I "$src" -o "build/mc13_$arm" "build/mc13_${arm}.cpp"
done
echo "built: base cand upfront mutant + mc13 base/cand"
