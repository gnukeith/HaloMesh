#!/bin/bash
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/mc6/candidate
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2
ulimit -c 0 -f 16384
export TMPDIR="$HERE" PYTHONDONTWRITEBYTECODE=1
CXXFLAGS="-std=c++20 -O2 -DNDEBUG -D__HIP_PLATFORM_AMD__ -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -I$C/runtime/include -I$C/runtime/src -I$C/include -I$C/transport/include -I$C/hip"
rm -f "$HERE/review_test"
flock -x "$LOCK" taskset -c 2 g++ $CXXFLAGS "$HERE/review_test.cpp" -o "$HERE/review_test"
echo "compile_rc=$?"
[ -x "$HERE/review_test" ] || exit 1
flock -x "$LOCK" taskset -c 2 "$HERE/review_test"
echo "run_rc=$?"
