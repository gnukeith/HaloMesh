#!/bin/bash
# D274 build: orig, mc13, upfront, d216, d274; strict C++20; lock 6/core 6.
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
build() {  # $1 arm  $2 source dir  $3 defines
  flock -x "$LOCK" taskset -c 6 clang++ $FLAGS ${3:-} \
    -DHM_ARM_SOURCE="\"$HERE/$2/engram_io.cpp\"" -DHM_ARM_NAME="\"$1\"" \
    -I "$HERE/$2" -o "build/h_$1" harness/harness.cpp
}
build orig orig ""
build mc13 mc13 "-DHM_HAS_NEW_VECS"
build upfront upfront "-DHM_HAS_NEW_VECS"
build d216 d216 "-DHM_HAS_NEW_VECS -DHM_HAS_RETAIN"
build d274 d274 "-DHM_HAS_NEW_VECS -DHM_HAS_RETIRE"
echo "built: orig mc13 upfront d216 d274"
