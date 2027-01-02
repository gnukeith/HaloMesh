#!/bin/bash
set -euo pipefail
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/tmp"
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c16/candidate
rm -rf cmake-rt-tests
cmake -S "$C/runtime/tests" -B cmake-rt-tests -DCMAKE_CXX_COMPILER=g++ >/dev/null
ctest --test-dir cmake-rt-tests --output-on-failure
