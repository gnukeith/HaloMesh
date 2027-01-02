#!/bin/bash
# D216 negative controls: stale-stage pointer and missing eviction invalidation.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/5
cd "$HERE"
ulimit -c 0
if [ "$(ulimit -Hf)" -ge 16384 ]; then
  ulimit -Sf 16384
fi
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$HERE"
mkdir -p build
FLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"
for name in stale_stage evict_stale; do
  flock -x "$LOCK" taskset -c 5 clang++ $FLAGS \
    -DHM_HAS_NEW_VECS -DHM_HAS_RETAIN \
    -DHM_ARM_SOURCE="\"$HERE/mutants/$name/src/engram_io.cpp\"" \
    -DHM_ARM_NAME="\"mut_$name\"" \
    -I "$HERE/mutants/$name/src" -o "build/h_mut_$name" harness/harness.cpp
done
echo "built: mut_stale_stage mut_evict_stale"
