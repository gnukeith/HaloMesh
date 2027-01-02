#!/bin/bash
# Build d217-style failure matrix harness for orig/mc13/upfront/d216/d274.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/6
cd "$HERE"
ulimit -c 0
if [ "$(ulimit -Hf)" = unlimited ] || [ "$(ulimit -Hf)" -ge 16384 ]; then
  ulimit -Sf 16384
fi
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$HERE"
mkdir -p build
FLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"
build_faults() {  # $1 arm $2 source dir $3 defines
  flock -x "$LOCK" taskset -c 6 clang++ $FLAGS ${3:-} \
    -DHM_ARM_SOURCE="\"$HERE/$2/engram_io.cpp\"" -DHM_ARM_NAME="\"$1\"" \
    -I "$HERE/$2" -o "build/f_$1" harness/faults_harness.cpp
}
build_faults orig orig ""
build_faults mc13 mc13 "-DHM_HAS_NEW_VECS"
build_faults upfront upfront "-DHM_HAS_NEW_VECS"
build_faults d216 d216 "-DHM_HAS_NEW_VECS"
build_faults d274 d274 "-DHM_HAS_NEW_VECS"
echo "built faults: orig mc13 upfront d216 d274"
