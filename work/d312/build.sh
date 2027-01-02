#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4
cd "$HERE"
ulimit -c 0; ulimit -Sf 16384
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$HERE"
mkdir -p build logs meas
FLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"
build_h() {
  flock -x "$LOCK" taskset -c 4 clang++ $FLAGS ${2:-} \
    -DHM_ARM_SOURCE="\"$HERE/src/$1/engram_io.cpp\"" -DHM_ARM_NAME="\"$1\"" \
    -I "$HERE/src/$1" -o "build/h_$1" harness/harness.cpp
}
build_f() {
  flock -x "$LOCK" taskset -c 4 clang++ $FLAGS ${2:-} \
    -DHM_ARM_SOURCE="\"$HERE/src/$1/engram_io.cpp\"" -DHM_ARM_NAME="\"$1\"" \
    -I "$HERE/src/$1" -o "build/f_$1" harness/faults_harness.cpp
}
build_h orig ""
build_h upfront "-DHM_HAS_NEW_VECS"
build_h combined "-DHM_HAS_NEW_VECS -DHM_HAS_RETAIN"
build_h d274 "-DHM_HAS_NEW_VECS -DHM_HAS_RETIRE"
build_h futuse "-DHM_HAS_NEW_VECS -DHM_HAS_RETIRE -DHM_HAS_FUTURE"
for a in orig upfront combined d274 futuse; do build_f $a ""; done
echo built
