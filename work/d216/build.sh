#!/bin/bash
# D216 build: original V, MC13 control, D216 candidate; strict C++20.
# One job, core 5, lock 5, synthetic io_uring boundary only.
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
build() {  # $1 arm name  $2 source dir  $3 extra define
  # GCC 16 emits pre-existing -Wsubobject-linkage on V's anonymous-namespace
  # cache types; clang++ checks the exact strict flags without suppressing it.
  flock -x "$LOCK" taskset -c 5 clang++ $FLAGS ${3:-} \
    -DHM_ARM_SOURCE="\"$HERE/$2/engram_io.cpp\"" -DHM_ARM_NAME="\"$1\"" \
    -I "$HERE/$2" -o "build/h_$1" harness/harness.cpp
}
build orig  orig     ""
build mc13  mc13/src "-DHM_HAS_NEW_VECS"
build d216  d216/src "-DHM_HAS_NEW_VECS -DHM_HAS_RETAIN"
echo "built: orig mc13 d216"
